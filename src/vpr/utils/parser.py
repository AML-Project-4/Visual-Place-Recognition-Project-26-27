"""Command-line arguments for training and evaluating VPR models."""

import argparse
from pathlib import Path

from vpr.models.vpr_model_factory import AGGREGATORS, BACKBONES


def _checkpoint_location(value):
    """Keep `wandb:` artifact references as strings; turn anything else into a Path."""
    return value if value.startswith("wandb:") else Path(value)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Train or evaluate visual place recognition models.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", choices=("evaluate", "train"), required=True)
    parser.add_argument("--backbone", choices=sorted(BACKBONES), default="resnet50")
    parser.add_argument(
        "--aggregator",
        choices=sorted(AGGREGATORS),
        default="gem",
        help="pooling/aggregation layer of the trained model",
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--train-dir", type=Path, default=Path("data/gsv_xs/train"))
    parser.add_argument(
        "--checkpoint",
        type=_checkpoint_location,
        help="trained checkpoint to evaluate: a path or wandb:ckpt-<run id>:<alias>",
    )
    parser.add_argument(
        "--with-baseline",
        action="store_true",
        help="with --checkpoint, also evaluate the ImageNet <backbone> + avg baseline "
        "(without --checkpoint, only the baseline is evaluated)",
    )
    parser.add_argument(
        "--resume",
        type=_checkpoint_location,
        help="checkpoint to resume training from: a path or wandb:ckpt-<run id>:latest",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/resnet50_gem"),
    )
    parser.add_argument("--positive-dist-threshold", type=float, default=25.0)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--steps-per-epoch", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32, help="places per training batch")
    parser.add_argument("--images-per-place", type=int, default=4)
    parser.add_argument("--min-images-per-place", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--backbone-training",
        choices=("frozen", "full"),
        default="full",
        help="freeze the backbone or fine-tune all its parameters",
    )
    parser.add_argument(
        "--similarity-margin",
        type=float,
        default=0.5,
        help="negative-pair cosine-similarity margin",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--optimizer",
        choices=("sgd", "adamw", "adam"),
        default="sgd",
        help="sgd: SGD with momentum 0.9; adamw: AdamW, as in the SALAD paper,  adam: Adam, as in the GeM paper",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="fraction of the training dataset to use for grid search for hyperparameters",
    )

    wandb_group = parser.add_argument_group(
        "Weights & Biases",
        "optional experiment tracking; the API key is read from WANDB_API_KEY",
    )
    wandb_group.add_argument("--wandb", action="store_true", help="log the run to W&B")
    wandb_group.add_argument("--wandb-project", default="vpr")
    wandb_group.add_argument(
        "--wandb-entity",
        default="VPR-AML2026",
        help="W&B team (shared project org) or user",
    )
    wandb_group.add_argument("--wandb-run-name", help="run name; omit for a random W&B name")
    wandb_group.add_argument("--wandb-group", help="group related runs, e.g. one per backbone")
    wandb_group.add_argument(
        "--wandb-tags",
        nargs="*",
        default=[],
        help="run tags for filtering in W&B, e.g. hparam-search",
    )
    wandb_group.add_argument(
        "--no-wandb-checkpoints",
        dest="wandb_checkpoints",
        action="store_false",
        help="do not upload each epoch's checkpoint as a W&B artifact",
    )
    return parser.parse_args(argv)
