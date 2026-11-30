"""Optional Weights & Biases experiment tracking.

Enabled with `--wandb`. Authentication comes from the `WANDB_API_KEY`
environment variable; set `WANDB_MODE=offline` to log locally without a key
(sync later with `wandb sync`). When `--wandb` is off, `wandb` is never imported
and every helper here is a no-op.
"""

import os


def init_run(args, job_type):
    """Start (or resume) a W&B run and return it, or None when tracking is off.

    For training, `args.wandb_run_id` (restored from a resume checkpoint) makes
    the run continue the same W&B run instead of creating a new one.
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

    config = {
        key: str(value) if hasattr(value, "__fspath__") else value
        for key, value in vars(args).items()
    }
    run_id = getattr(args, "wandb_run_id", None)
    run = wandb.init(
        project=args.wandb_project,
        entity=args.wandb_entity,
        name=args.wandb_run_name,
        group=args.wandb_group,
        job_type=job_type,
        config=config,
        id=run_id,
        resume="allow" if run_id else None,
        dir=str(args.output_dir),
    )
    args.wandb_run_id = run.id

    # Step metrics: per-step training curves vs. global_step, validation vs. epoch.
    # Using explicit x-axes keeps curves correct across resumed runs.
    run.define_metric("global_step")
    run.define_metric("train/*", step_metric="global_step")
    run.define_metric("epoch")
    run.define_metric("val/*", step_metric="epoch")
    run.define_metric("train_epoch/*", step_metric="epoch")
    return run


def log(run, metrics):
    if run is not None:
        run.log(metrics)


def log_benchmark_results(run, all_results):
    """Log evaluate-mode results as a table plus flat summary values."""
    if run is None:
        return
    import wandb

    columns = ["model", "dataset", "subset", "R@1", "R@5", "R@10", "R@20", "queries"]
    table = wandb.Table(columns=columns)
    for model_name, datasets in all_results.items():
        for dataset_name, subsets in datasets.items():
            for subset_name, metrics in subsets.items():
                table.add_data(
                    model_name,
                    dataset_name,
                    subset_name,
                    *(metrics[column] for column in columns[3:]),
                )
                for recall in ("R@1", "R@5", "R@10", "R@20"):
                    key = f"eval/{model_name}/{dataset_name}/{subset_name}/{recall}"
                    run.summary[key] = metrics[recall]
    run.log({"eval/results": table})


def finish(run):
    if run is not None:
        run.finish()
