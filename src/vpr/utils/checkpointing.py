"""Saving, validating and restoring resumable training checkpoints."""

import random

import numpy as np
import torch


def training_config(args):
    """Settings that must match between a checkpoint and the run resuming it."""
    return {
        "batch_size": args.batch_size,
        "images_per_place": args.images_per_place,
        "min_images_per_place": args.min_images_per_place,
        "val_fraction": args.val_fraction,
        "steps_per_epoch": args.steps_per_epoch,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        # Checkpoints saved before --optimizer existed have no key here (always SGD).
        "optimizer": getattr(args, "optimizer", "sgd"),
    }


def save_checkpoint(path, model, optimizer, scaler, epoch, best_recall, args):
    """Atomically save model/optimizer state, run metadata and all RNG states."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "best_validation_recall_at_1": best_recall,
        "seed": args.seed,
        "backbone_training": args.backbone_training,
        "backbone": args.backbone,
        "aggregator": args.aggregator,
        "similarity_margin": args.similarity_margin,
        "training_split_hash": getattr(args, "training_split_hash", None),
        "wandb_run_id": getattr(args, "wandb_run_id", None),
        "training_config": training_config(args),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        checkpoint["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)


def check_resume_compatibility(checkpoint, args):
    """Raise ValueError if the checkpoint was produced with different settings."""
    # Model architecture and loss.
    if checkpoint.get("backbone_training") != args.backbone_training:
        raise ValueError("Resume checkpoint backbone mode does not match --backbone-training.")
    if checkpoint.get("backbone", "resnet50") != args.backbone:
        raise ValueError("Resume checkpoint architecture does not match --backbone.")
    # Checkpoints saved before --aggregator existed were always GeM.
    if checkpoint.get("aggregator", "gem") != args.aggregator:
        raise ValueError("Resume checkpoint aggregator does not match --aggregator.")
    if checkpoint.get("similarity_margin") != args.similarity_margin:
        raise ValueError("Resume checkpoint similarity margin does not match --similarity-margin.")

    # Optimisation / sampling hyper-parameters.
    saved_config = checkpoint.get("training_config")
    if saved_config is not None:
        current_config = training_config(args)
        mismatched = [
            key
            for key, value in saved_config.items()
            if current_config.get(key) != value
        ]
        if mismatched:
            raise ValueError(
                "Resume checkpoint training settings do not match: "
                + ", ".join(mismatched)
            )

    # Train/validation place split (computed by training.split_places).
    saved_split_hash = checkpoint.get("training_split_hash")
    if saved_split_hash and saved_split_hash != args.training_split_hash:
        raise ValueError(
            "Resume checkpoint was created with a different GSV-XS place split."
        )


def restore_rng_state(checkpoint):
    """Restore Python, NumPy, torch and CUDA RNG states saved in a checkpoint."""
    if "python_rng_state" in checkpoint:
        random.setstate(checkpoint["python_rng_state"])
    if "numpy_rng_state" in checkpoint:
        np.random.set_state(checkpoint["numpy_rng_state"])
    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state" in checkpoint:
        torch.cuda.set_rng_state_all(
            [state.cpu() for state in checkpoint["cuda_rng_state"]]
        )


def resume_training(args, model, optimizer, scaler, device):
    """Load `args.resume` into the given objects; return (start_epoch, best_recall)."""
    checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
    check_resume_compatibility(checkpoint, args)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    restore_rng_state(checkpoint)
    # Continue the same W&B run (if the checkpoint was tracked and --wandb is on).
    args.wandb_run_id = checkpoint.get("wandb_run_id")
    start_epoch = checkpoint["epoch"] + 1
    print(f"Resuming at epoch {start_epoch} from {args.resume}")
    return start_epoch, checkpoint["best_validation_recall_at_1"]
