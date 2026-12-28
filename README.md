# Visual Place Recognition Project (a.y. 2026-27)

> [!WARNING]
> **Student starter repository:** some parts are intentionally incomplete and
> must be implemented. The repository may also contain bugs; inspect, test, and
> debug it rather than assuming every component is correct.

## Setup

```bash
conda create -n vpr-project python=3.11
conda activate vpr-project
python -m pip install --upgrade pip
python -m pip install -e .
```

The dependencies are declared in [`pyproject.toml`](./pyproject.toml). In
Google Colab, select a GPU runtime and follow
[`notebooks/Colab_examples.ipynb`](./notebooks/Colab_examples.ipynb).

Run all commands below from the repository root, so that `data/` and
`artifacts/` are created there.

## Project layout

```text
.
├── data/                 # datasets (created by the downloader, gitignored)
├── artifacts/            # checkpoints and results (gitignored)
├── notebooks/            # Colab / exploration notebooks
└── src/vpr/
    ├── main.py           # CLI entry point (python -m vpr)
    ├── training.py       # training loop
    ├── evaluation.py     # recall@N benchmarks
    ├── datasets/         # training and test datasets, transforms
    ├── models/
    │   ├── backbones/    # feature extractors (ResNet, ...)
    │   ├── aggregators/  # GeM, average pooling, NetVLAD, ...
    │   ├── loss.py
    │   ├── vpr_model.py  # backbone -> aggregator -> L2-normalised descriptor
    │   └── vpr_model_factory.py  # build_model(backbone, aggregator, ...)
    └── utils/            # CLI parser, checkpointing, dataset download, misc
```

## Data

Run `python -m vpr.utils.download` (or `vpr-download`) to download and extract the datasets under
`data/`. The default training directory is `data/gsv_xs/train`. Evaluation
expects SF-XS and Tokyo-XS test sets, and the SVOX gallery plus its five
condition-specific query folders, under `data/`.

The expected layout is:

```text
data/
├── gsv_xs/
│   └── train/
├── sf_xs/
│   └── test/
│       ├── database/
│       └── queries/
├── tokyo_xs/
│   └── test/
│       ├── database/
│       └── queries/
└── svox/
    └── images/
        └── test/
            ├── gallery/
            ├── queries_snow/
            ├── queries_rain/
            ├── queries_sun/
            ├── queries_night/
            └── queries_overcast/
```

## Training

The training and evaluation entry point is
[`src/vpr/main.py`](./src/vpr/main.py) (run as `python -m vpr` or
`vpr-project`). A basic training command is:

```bash
python -m vpr --mode train \
  --backbone resnet50 --aggregator gem \
  --train-dir data/gsv_xs/train \
  --output-dir artifacts/my-run
```

The backbone and aggregator are stored in the checkpoint, so evaluation
rebuilds the right model automatically; `--resume` must use the same
`--backbone` and `--aggregator` as the original run.

Images are resized to 224 × 224 for both training and evaluation. During
training, a place-disjoint GSV-XS validation split is used to track recall and
select the best checkpoint. Validation samples one gallery reference and one
query image per validation place, so each query has one designated positive
gallery image by place ID. Validation R@1 selects the best checkpoint. Each
completed epoch saves `last.pt`; the best checkpoint is saved as `best.pt`.
The output directory also contains `training_history.json`.

### Resuming training

To continue a run, use the same output directory and training settings, point
`--resume` at `last.pt`, and set `--epochs` to the new total target epoch count.
For example, continue the run above to six total epochs:

```bash
python -m vpr --mode train \
  --train-dir data/gsv_xs/train \
  --output-dir artifacts/my-run \
  --epochs 6 \
  --resume artifacts/my-run/last.pt
```

Checkpoints contain the model, optimizer, mixed-precision scaler, and random
number generator states. Keep the output directory on persistent storage (such
as Google Drive in Colab) if you need to resume after a runtime interruption.

## Contrastive loss

The objective is implemented in
[`contrastive_loss`](./src/vpr/models/loss.py) and trains the descriptors so
that images of the same place are similar and images of different places are
not.

**Batch composition.** Each training batch holds `--batch-size` distinct places
with `--images-per-place` images each (by default 32 × 4 = 128 images). Every
image carries its place index as label, so the pairs in a batch are:

- *positive pairs*: two different images of the same place;
- *negative pairs*: two images of different places.

**Similarity matrix.** Descriptors are L2-normalised by the model, so cosine
similarity is a single matrix product, computed in float32 to stay stable under
mixed precision:

```python
similarity = descriptors @ descriptors.T          # [N, N], s_ij = cos(d_i, d_j)
same_place = labels[:, None] == labels[None, :]   # [N, N] pair masks
```

Since the matrix is symmetric and `s_ii = 1`, only the unique pairs `i < j` are
used (one triangle of the matrix, without the diagonal).

**Objective.** With `P` the positive pairs, `N` the negative pairs and `m` the
margin (`--similarity-margin`, default 0.5):

```text
L = − mean_{(i,j) ∈ P} s_ij  +  mean_{(i,j) ∈ N} max(0, s_ij − m)
```

- The positive term pulls images of the same place together (higher
  similarity lowers the loss).
- The negative term pushes different places apart, but only while their
  similarity is above the margin; negatives already below `m` contribute
  nothing, so training focuses on the confusing pairs.
- Each term is averaged over its own pairs rather than summed. A batch has far
  more negative than positive pairs (≈ 7,900 vs. ≈ 190 for 128 images), so
  summing would let negatives dominate and makes the gradient scale with the
  batch size; in practice it blew up the weights and produced NaN losses under
  fp16.

Because of the `−s` positive term the loss lies in `[−1, 2 − m]` and is
usually negative once training progresses; lower is better (−1 means every
positive pair is identical and every negative pair is below the margin).

## Experiment tracking (Weights & Biases, optional)

Install the extra with `python -m pip install -e ".[wandb]"`, export your API
key, and add `--wandb` to a train or evaluate command:

```bash
export WANDB_API_KEY=...            # from https://wandb.ai/authorize
python -m vpr --mode train \
  --train-dir data/gsv_xs/train \
  --output-dir artifacts/my-run \
  --wandb --wandb-entity VPR-AML2026 --wandb-project vpr \
  --wandb-run-name resnet50-gem-full
```

The key is only read from `WANDB_API_KEY`; set `WANDB_MODE=offline` to log
locally without a key and upload later with `wandb sync`. Training logs the
per-step loss and per-epoch validation recall; the run id is stored in the
checkpoint, so `--resume` continues the same W&B run. Evaluation reopens the
run that trained the checkpoint and adds the results there: `test/<dataset>/<subset>/R@N`
for the trained model, `baseline/...` for the ImageNet baseline (with
`--with-baseline`), the
`test/checkpoint_epoch` that was evaluated, and a results table. So each trained
model is one row with both validation and test recall. That run must be in the
current `--wandb-entity`/`--wandb-project`; checkpoints without a run id, or an
explicit `--wandb-run-name`, get a new evaluate run instead. Runs go to the shared `VPR-AML2026` team by default (change it with
`--wandb-entity`); `--wandb-group` groups related runs and `--wandb-tags`
labels them (the notebook's grid search uses `hparam-search`). Without
`--wandb`, nothing is sent and `wandb` is not imported.

### Checkpoints on W&B

With `--wandb`, every epoch's `last.pt` is also uploaded as a model artifact
named `ckpt-<run id>` (the id is the last part of the run URL). Each version is
tagged `latest` and `epoch-N`, and `best` when validation R@1 improved, and
records the epoch, recall, backbone and aggregator. Disable uploads with
`--no-wandb-checkpoints`.

`--resume` and `--checkpoint` accept these artifacts as well as local paths; the
file is downloaded into `<output-dir>/wandb_checkpoints/` first (this needs
`WANDB_API_KEY`, even without `--wandb`):

```bash
# continue a run from its newest checkpoint (also continues the same W&B run)
python -m vpr --mode train --output-dir artifacts/my-run --epochs 6 \
  --resume wandb:ckpt-kcz5sfh9:latest --wandb

# evaluate a teammate's best model
python -m vpr --mode evaluate --checkpoint wandb:ckpt-kcz5sfh9:best \
  --output-dir artifacts/eval-kcz5sfh9
```

Short references use `--wandb-entity`/`--wandb-project`; the full form
`wandb:<entity>/<project>/ckpt-<id>:<alias>` also works. Local checkpoints are
still written as before, so W&B is a shared, persistent copy rather than a
requirement.

## Evaluation

Evaluate a trained checkpoint:

```bash
python -m vpr --mode evaluate \
  --data-root data \
  --checkpoint artifacts/my-run/best.pt \
  --output-dir artifacts/my-run
```

The ImageNet-pretrained baseline (same backbone, average pooling) depends only
on the backbone, so evaluate it once per backbone by leaving out `--checkpoint`;
with `--wandb` it gets its own run, `baseline-<backbone>`:

```bash
python -m vpr --mode evaluate --backbone resnet18 --output-dir artifacts/baseline-resnet18
```

Add `--with-baseline` to a checkpoint evaluation to evaluate both in one go.

Evaluation reports R@1, R@5, R@10, and R@20 using cosine similarity. A database
image counts as a positive when its filename-encoded UTM coordinates are
within 25 m of the query by default; adjust the radius with
`--positive-dist-threshold`. SF-XS and Tokyo-XS use their test database and
query folders. SVOX uses the gallery with only the five condition-specific
query folders listed above. Metrics are printed and saved to `results.json`.
