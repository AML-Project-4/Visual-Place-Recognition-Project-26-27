"""Main command-line entry point for the VPR project experiments."""

import torch

from vpr.evaluation import evaluate_benchmarks
from vpr.models import build_model
from vpr.utils.parser import parse_args
from vpr.training import train
from vpr.utils import tracking
from vpr.utils.misc import seed_everything, write_json_atomic


def _validate_args(args):
    if args.num_workers < 0 or args.eval_batch_size < 1:
        raise ValueError("Worker count must be non-negative and evaluation batch size positive.")
    if args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1:
        raise ValueError("Epochs, steps per epoch, and batch size must be positive.")
    if args.images_per_place < 2 or args.min_images_per_place < 1:
        raise ValueError("--images-per-place must be at least two and minimum images positive.")
    if not -1.0 <= args.similarity_margin <= 1.0:
        raise ValueError("--similarity-margin must be between -1 and 1.")
    if args.positive_dist_threshold < 0:
        raise ValueError("--positive-dist-threshold must be non-negative.")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        raise ValueError("Learning rate must be positive and weight decay non-negative.")
    if args.mode == "train" and not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between zero and one.")
    if args.mode == "train" and args.checkpoint is not None:
        raise ValueError("--checkpoint is for evaluation; use --resume when training.")
    if args.mode == "evaluate" and args.resume is not None:
        raise ValueError("--resume is only valid with --mode train.")
    if args.mode == "train" and not 0 < args.train_fraction <= 1:
        raise ValueError("--train-fraction must be between zero and one.")


def main(argv=None):
    args = parse_args(argv)
    _validate_args(args)
    # wandb: references are downloaded into the output directory first.
    args.resume = tracking.resolve_checkpoint(args.resume, args, "resume")
    args.checkpoint = tracking.resolve_checkpoint(args.checkpoint, args, "evaluate")
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; input resolution: 224x224")

    if args.mode == "train":
        train(args, device)
        return

    checkpoint = (
        torch.load(args.checkpoint, map_location=device, weights_only=False)
        if args.checkpoint
        else None
    )
    # Architecture comes from the checkpoint metadata when one is given, so the
    # baseline uses the same backbone and the trained model is rebuilt exactly.
    backbone_name = checkpoint.get("backbone", args.backbone) if checkpoint else args.backbone
    baseline_name = f"ImageNet {backbone_name} + GAP"
    models_to_evaluate = []
    # The baseline depends only on the backbone, so it is evaluated once on its
    # own (no --checkpoint) or alongside a checkpoint with --with-baseline.
    if checkpoint is None or args.with_baseline:
        models_to_evaluate.append(
            (
                baseline_name,
                build_model(
                    backbone_name,
                    "avg",
                    pretrained=True,
                    backbone_training="frozen",
                ).to(device),
            )
        )
    if checkpoint is None:
        # Baseline-only run: describe it accurately in the W&B config and name.
        args.aggregator = "avg"
        args.backbone_training = "frozen"
        if args.wandb_run_name is None:
            args.wandb_run_name = f"baseline-{backbone_name}"
    else:
        if "backbone_training" not in checkpoint or "model_state_dict" not in checkpoint:
            raise ValueError("The checkpoint is missing model or backbone metadata.")
        # Checkpoints saved before --aggregator existed were always GeM.
        aggregator_name = checkpoint.get("aggregator", "gem")
        tuned = build_model(
            backbone_name,
            aggregator_name,
            backbone_training=checkpoint["backbone_training"],
        ).to(device)
        tuned.load_state_dict(checkpoint["model_state_dict"])
        models_to_evaluate.append(
            (
                f"GSV-XS {backbone_name} + {aggregator_name} "
                f"({checkpoint['backbone_training']} backbone)",
                tuned,
            )
        )

    if checkpoint is not None:
        # Record what was actually evaluated, not the CLI defaults, and point
        # W&B at the run that trained this checkpoint.
        args.backbone = backbone_name
        args.aggregator = aggregator_name
        args.backbone_training = checkpoint["backbone_training"]
        if args.wandb_run_name is None:
            args.wandb_run_id = checkpoint.get("wandb_run_id")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    run = tracking.init_run(args, job_type="evaluate", resume_existing=True)
    if run is not None and checkpoint is not None and "epoch" in checkpoint:
        run.summary["test/checkpoint_epoch"] = checkpoint["epoch"]
    try:
        all_results = {}
        for model_name, model in models_to_evaluate:
            print(f"\nEvaluating {model_name}")
            all_results[model_name] = evaluate_benchmarks(
                model, args.data_root, device, args
            )
        result_path = args.output_dir / "results.json"
        write_json_atomic(result_path, all_results)
        print(f"Saved metrics to {result_path}")
        prefixes = {name: "test" for name in all_results}
        prefixes[baseline_name] = "baseline"
        tracking.log_benchmark_results(run, all_results, prefixes)
    finally:
        tracking.finish(run)


if __name__ == "__main__":
    main()
