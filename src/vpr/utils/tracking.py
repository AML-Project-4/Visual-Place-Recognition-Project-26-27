"""Optional Weights & Biases experiment tracking.

Enabled with `--wandb`. Authentication comes from the `WANDB_API_KEY`
environment variable; set `WANDB_MODE=offline` to log locally without a key
(sync later with `wandb sync`). When `--wandb` is off, `wandb` is never imported
and every helper here is a no-op.

Checkpoints: with `--wandb`, each epoch's `last.pt` is also uploaded as a model
artifact named `ckpt-<run id>` (aliases `latest`, `epoch-N`, and `best` when
validation R@1 improved). `--resume` / `--checkpoint` accept references such as
`wandb:ckpt-<run id>:latest`, downloaded by `resolve_checkpoint`.
"""

import os
from pathlib import Path

WANDB_PREFIX = "wandb:"
CHECKPOINT_FILE = "checkpoint.pt"


def init_run(args, job_type, resume_existing=False):
    """Start (or resume) a W&B run and return it, or None when tracking is off.

    For training, `args.wandb_run_id` (restored from a resume checkpoint) makes
    the run continue the same W&B run instead of creating a new one.

    With `resume_existing` (evaluate mode), `args.wandb_run_id` names the run that
    trained the checkpoint: it is reopened without touching its config, name,
    group or job type, and only the evaluation settings are added to its config.
    """
    if not args.wandb:
        return None

    mode = os.environ.get("WANDB_MODE", "online")
    if mode not in {"offline", "disabled"} and not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError(
            "--wandb requires the WANDB_API_KEY environment variable "
            "(or WANDB_MODE=offline to log locally)."
        )

    import wandb

    run_id = getattr(args, "wandb_run_id", None)
    if resume_existing and run_id:
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            id=run_id,
            resume="allow",
            tags=args.wandb_tags or None,
            dir=str(args.output_dir),
        )
        run.config.update(
            {
                "eval_checkpoint": str(args.checkpoint),
                "eval_positive_dist_threshold": args.positive_dist_threshold,
            },
            allow_val_change=True,
        )
    else:
        config = {
            key: str(value) if hasattr(value, "__fspath__") else value
            for key, value in vars(args).items()
        }
        run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name,
            group=args.wandb_group,
            job_type=job_type,
            config=config,
            id=run_id,
            resume="allow" if run_id else None,
            tags=args.wandb_tags or None,
            dir=str(args.output_dir),
        )
    args.wandb_run_id = run.id

    artifact_reference = getattr(args, "checkpoint_artifact", None)
    if job_type == "evaluate" and artifact_reference:
        run.use_artifact(artifact_reference)  # lineage: checkpoint -> evaluation

    # Step metrics: per-step training curves vs. global_step, validation vs. epoch.
    # Using explicit x-axes keeps curves correct across resumed runs.
    run.define_metric("global_step")
    run.define_metric("train/*", step_metric="global_step")
    run.define_metric("epoch")
    run.define_metric("val/*", step_metric="epoch")
    run.define_metric("train_epoch/*", step_metric="epoch")
    return run


def log_benchmark_results(run, all_results, prefixes):
    """Log evaluate-mode results as a table plus flat summary values.

    `prefixes` maps each model name in `all_results` to its summary namespace
    (`"test"` for the trained model, `"baseline"` for the ImageNet baseline), so
    keys such as `test/sf_xs/test/R@1` line up as columns across runs.
    """
    if run is None:
        return
    import wandb

    columns = ["model", "dataset", "subset", "R@1", "R@5", "R@10", "R@20", "queries"]
    table = wandb.Table(columns=columns)
    for model_name, datasets in all_results.items():
        prefix = prefixes[model_name]
        for dataset_name, subsets in datasets.items():
            for subset_name, metrics in subsets.items():
                table.add_data(
                    model_name,
                    dataset_name,
                    subset_name,
                    *(metrics[column] for column in columns[3:]),
                )
                for recall in ("R@1", "R@5", "R@10", "R@20"):
                    key = f"{prefix}/{dataset_name}/{subset_name}/{recall}"
                    run.summary[key] = metrics[recall]
    run.log({"test/results": table})


def _require_api_key(purpose):
    if not os.environ.get("WANDB_API_KEY"):
        raise RuntimeError(f"{purpose} requires the WANDB_API_KEY environment variable.")


def log(run, metrics):
    if run is not None:
        run.log(metrics)


def checkpoint_artifact_name(run):
    return f"ckpt-{run.id}"


def log_checkpoint(run, path, epoch, val_recalls, best_recall, improved, args):
    """Upload a checkpoint as a new version of this run's model artifact.

    The file is copied to W&B's staging area right away, so overwriting it at the
    next epoch is safe while the upload continues in the background.
    """
    if run is None or not args.wandb_checkpoints:
        return
    import wandb

    artifact = wandb.Artifact(
        checkpoint_artifact_name(run),
        type="model",
        metadata={
            "epoch": epoch,
            "validation_R@1": val_recalls[0],
            "best_validation_R@1": best_recall,
            "backbone": args.backbone,
            "aggregator": args.aggregator,
            "backbone_training": args.backbone_training,
        },
    )
    artifact.add_file(str(path), name=CHECKPOINT_FILE)
    aliases = ["latest", f"epoch-{epoch}"] + (["best"] if improved else [])
    run.log_artifact(artifact, aliases=aliases)
    if epoch == 1 or improved:
        print(
            f"Checkpoint uploaded to W&B: {WANDB_PREFIX}{checkpoint_artifact_name(run)}"
            f":{'best' if improved else 'latest'}"
        )


def is_wandb_reference(value):
    return isinstance(value, str) and value.startswith(WANDB_PREFIX)


def resolve_checkpoint(value, args, purpose):
    """Return a local checkpoint path, downloading `wandb:` references first.

    Accepted forms: `wandb:ckpt-<id>:<alias>` (uses --wandb-entity/--wandb-project)
    or `wandb:<entity>/<project>/ckpt-<id>:<alias>`. Plain paths pass through.
    """
    if value is None:
        return None
    if not is_wandb_reference(value):
        return Path(value)
    _require_api_key(f"Downloading {value}")
    import wandb

    reference = value[len(WANDB_PREFIX):]
    if "/" not in reference:
        reference = f"{args.wandb_entity}/{args.wandb_project}/{reference}"
    if ":" not in reference.rsplit("/", 1)[-1]:
        reference += ":latest"
    artifact = wandb.Api().artifact(reference, type="model")
    if purpose == "evaluate":
        args.checkpoint_artifact = reference  # used by init_run for lineage
    target = Path(args.output_dir) / "wandb_checkpoints" / purpose / artifact.name.replace(":", "_")
    artifact.download(root=str(target))
    path = target / CHECKPOINT_FILE
    print(f"Downloaded {reference} -> {path}")
    return path


def finish(run):
    if run is not None:
        run.finish()
