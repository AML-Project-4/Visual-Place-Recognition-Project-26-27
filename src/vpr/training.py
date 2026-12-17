"""GSV-XS training loop.

`train` is the entry point; it chains the steps below:
data split -> loader -> model/optimizer -> (NetVLAD initialization or resume)
-> epoch loop.
Checkpoint persistence and resume checks live in `vpr.utils.checkpointing`.
"""

import hashlib
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from vpr.utils.checkpointing import resume_training, save_checkpoint
from vpr.datasets.train_dataset import PlaceDataset, group_gsv_images
from vpr.datasets.transforms import make_transform
from vpr.evaluation import validation_recall
from vpr.models import build_model
from vpr.models.loss import contrastive_loss
from vpr.utils import tracking
from vpr.utils.misc import write_json_atomic


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #

def split_places(args):
    """Group GSV-XS images by place and make a seeded train/validation split.

    Also stores a hash of the split in `args.training_split_hash` so that a
    resumed run can verify it uses the same places.
    """
    places = group_gsv_images(args.train_dir, args.min_images_per_place)
    all_ids = sorted(places)
    if len(all_ids) < 2:
        raise ValueError("GSV-XS must contain at least two eligible places.")

    rng = np.random.default_rng(args.seed)
    shuffled_ids = rng.permutation(all_ids)
    val_count = max(1, round(len(all_ids) * args.val_fraction))
    if val_count >= len(all_ids):
        raise ValueError("The validation split leaves no training places.")
    validation_ids = sorted(shuffled_ids[:val_count].tolist())
    eligible_training_ids = shuffled_ids[val_count:]
    # shuffled_ids is already a seeded permutation, so its first places are a random subset.
    train_count = max(1, round(len(eligible_training_ids) * args.train_fraction))
    training_ids = sorted(eligible_training_ids[:train_count].tolist())

    split_payload = json.dumps(
        {"train": training_ids, "validation": validation_ids},
        separators=(",", ":"),
    )
    args.training_split_hash = hashlib.sha256(split_payload.encode()).hexdigest()

    _check_split(places, training_ids, validation_ids, args)
    print(
        f"GSV-XS split: {len(training_ids)} train places, "
        f"{len(validation_ids)} validation places; split seed={args.seed}"
    )
    return places, training_ids, validation_ids


def _check_split(places, training_ids, validation_ids, args):
    """Ensure every place has enough images and there are enough places per batch."""
    too_small_train = [
        place_id
        for place_id in training_ids
        if len(places[place_id]) < args.images_per_place
    ]
    too_small_validation = [
        place_id for place_id in validation_ids if len(places[place_id]) < 2
    ]
    if too_small_train or too_small_validation:
        raise ValueError(
            "Not enough images per place for the requested training/validation "
            "sampling; lower the minimum-image threshold or adjust "
            "--images-per-place."
        )
    if len(training_ids) < args.batch_size:
        raise ValueError(
            f"Only {len(training_ids)} training places are available, fewer than "
            f"--batch-size={args.batch_size}."
        )


def build_train_loader(places, training_ids, args, device):
    """DataLoader yielding `batch_size` places x `images_per_place` images."""
    training_dataset = PlaceDataset(
        {place_id: places[place_id] for place_id in training_ids},
        make_transform(training=True),
        args.images_per_place,
    )
    return DataLoader(
        training_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=False,
        drop_last=True,
    )


# --------------------------------------------------------------------------- #
# Model and optimisation
# --------------------------------------------------------------------------- #

def build_training_components(args, device):
    """Return (model, optimizer, grad scaler) for a training run."""
    model = build_model(
        args.backbone,
        args.aggregator,
        # ImageNet weights only for a fresh run; a resume loads its own weights.
        pretrained=args.resume is None,
        backbone_training=args.backbone_training,
    ).to(device)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            parameters, lr=args.learning_rate, weight_decay=args.weight_decay
        )
    elif args.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            parameters,
            lr=args.learning_rate,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.Adam(
            parameters, lr=args.learning_rate, weight_decay=args.weight_decay
        )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    return model, optimizer, scaler


def train_one_epoch(model, loader, optimizer, scaler, device, args, run=None, epoch=1):
    """Run up to `steps_per_epoch` mixed-precision steps; return the mean loss.

    If a W&B `run` is given, the per-step loss is logged against a global step.
    """
    model.train()  # VPRModel.train keeps BatchNorm layers in eval mode.
    loss_total, steps = 0.0, 0
    for images, labels in loader:
        # [places, images_per_place, ...] -> [places * images_per_place, ...]
        images = images.flatten(0, 1).to(device, non_blocking=True)
        labels = labels.flatten().to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            descriptors = model(images)
        loss = contrastive_loss(descriptors, labels, args.similarity_margin)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        loss_value = loss.item()
        loss_total += loss_value
        steps += 1
        tracking.log(
            run,
            {
                "global_step": (epoch - 1) * args.steps_per_epoch + steps,
                "train/loss": loss_value,
                "train/lr": optimizer.param_groups[0]["lr"],
            },
        )
        if steps >= args.steps_per_epoch:
            break

    if steps == 0:
        raise RuntimeError("The training data loader produced no batches.")
    return loss_total / steps


# --------------------------------------------------------------------------- #
# Per-epoch outputs (checkpoints and history)
# --------------------------------------------------------------------------- #

def load_history(args, start_epoch):
    """Return (history, best_epoch), continuing the previous file when resuming."""
    history_path = args.output_dir / "training_history.json"
    previous_history = (
        json.loads(history_path.read_text())
        if args.resume and history_path.is_file()
        else {}
    )
    history = previous_history.get("history", [])
    best_epoch = previous_history.get("best_epoch", start_epoch - 1)
    return history, best_epoch


def _history_payload(args, history, best_epoch, best_recall):
    return {
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregator": args.aggregator,
        "similarity_margin": args.similarity_margin,
        "training_args": {
            "epochs": args.epochs,
            "steps_per_epoch": args.steps_per_epoch,
            "batch_size_places": args.batch_size,
            "images_per_place": args.images_per_place,
            "optimizer": args.optimizer,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_R@1": best_recall,
    }


def _save_epoch_checkpoints(model, optimizer, scaler, epoch, best_recall, improved, args):
    """Always write last.pt; also write best.pt when validation R@1 improved."""
    names = ["last.pt", "best.pt"] if improved else ["last.pt"]
    for name in names:
        save_checkpoint(
            args.output_dir / name, model, optimizer, scaler, epoch, best_recall, args
        )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #

@torch.no_grad()
def initialize_netvlad(model, loader, device, args):
    """Fit NetVLAD's initial clusters on local training descriptors only."""
    was_training = model.training
    model.eval()
    descriptors = []
    images_seen = 0
    max_images = 500
    descriptors_per_image = 20

    try:
        for images, _ in loader:
            images = images.flatten(0, 1)
            images = images[:max_images - images_seen]

            # Extract features in smaller batches to limit GPU memory.
            for batch in images.split(16):
                features = model.backbone(batch.to(device))

                # Use the same input normalization as NetVLAD.forward().
                if model.aggregator.normalize_input:
                    features = torch.nn.functional.normalize(
                        features, p=2, dim=1
                    )

                B, C, H, W = features.shape
                # [B, C, H, W] -> [B, H*W, C]
                features = features.flatten(2).transpose(1, 2)

                indices = torch.randperm(
                    H * W, device=features.device
                )[:descriptors_per_image]
                sampled = features[:, indices, :]
                descriptors.append(sampled.reshape(-1, C).float().cpu())

            images_seen += len(images)
            if images_seen >= max_images:
                break

        if not descriptors:
            raise RuntimeError("No training descriptors collected for NetVLAD.")

        traindescs = torch.cat(descriptors).numpy()
        if len(traindescs) < model.aggregator.num_clusters:
            raise ValueError("Too few training descriptors for NetVLAD K-means.")

        print("Initializing NetVLAD with", traindescs.shape)
        model.aggregator.init_params(traindescs, seed=args.seed)
        print("NetVLAD alpha:", model.aggregator.alpha)
    finally:
        model.train(was_training)


def train(args, device):
    places, training_ids, validation_ids = split_places(args)
    loader = build_train_loader(places, training_ids, args, device)
    model, optimizer, scaler = build_training_components(args, device)

    # Initialize NetVLAD only for fresh runs; resumes load learned parameters.
    if args.aggregator == "netvlad" and args.resume is None:
        initialize_netvlad(model, loader, device, args)

    start_epoch, best_recall = 1, -1.0
    if args.resume:
        start_epoch, best_recall = resume_training(
            args, model, optimizer, scaler, device
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "training_history.json"
    history, best_epoch = load_history(args, start_epoch)

    # Started after resuming so a restored W&B run id continues the same run.
    run = tracking.init_run(args, job_type="train")
    try:
        for epoch in range(start_epoch, args.epochs + 1):
            mean_loss = train_one_epoch(
                model, loader, optimizer, scaler, device, args, run=run, epoch=epoch
            )
            val_recalls = validation_recall(model, places, validation_ids, device, args)

            improved = val_recalls[0] >= best_recall
            if improved:
                best_recall = val_recalls[0]
                best_epoch = epoch
            history.append(
                {
                    "epoch": epoch,
                    "mean_train_loss": mean_loss,
                    "validation_R@1": val_recalls[0],
                    "validation_R@5": val_recalls[1],
                    "validation_R@10": val_recalls[2],
                    "validation_R@20": val_recalls[3],
                }
            )
            print(
                f"Epoch {epoch}/{args.epochs}: loss={mean_loss:.4f}, "
                f"validation R@1/R@5/R@10/R@20={val_recalls}"
            )
            tracking.log(
                run,
                {
                    "epoch": epoch,
                    "train_epoch/loss": mean_loss,
                    **{
                        f"val/R@{n}": recall
                        for n, recall in zip((1, 5, 10, 20), val_recalls)
                    },
                    "val/best_R@1": best_recall,
                },
            )
            if run is not None:
                run.summary["best_epoch"] = best_epoch
                run.summary["best_validation_R@1"] = best_recall

            _save_epoch_checkpoints(
                model, optimizer, scaler, epoch, best_recall, improved, args
            )
            tracking.log_checkpoint(
                run, args.output_dir / "last.pt", epoch, val_recalls,
                best_recall, improved, args,
            )
            write_json_atomic(
                history_path, _history_payload(args, history, best_epoch, best_recall)
            )
    finally:
        tracking.finish(run)
