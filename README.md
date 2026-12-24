# SSD-VLA

SSD-VLA is the stage-two VLA control project for learning continuous robot actions through native token distributions and soft distribution feedback. It is independent of the stage-one AffordScope pipeline. The later `dream_afford_b3_1224` integration work is outside this repository.

This is a **private release candidate**. It contains implementation and tests only. It does not contain checkpoints, datasets, generated videos, evaluation logs, internal reports, or third-party model/RoboTwin source trees.

## Method

The main recipe is [`configs/methods/ssd_vla.yaml`](configs/methods/ssd_vla.yaml). It predicts a 25-step dual-arm action chunk using per-field distributions over the backbone's existing tokens, then maps those distributions to continuous actions. The main training path uses two model calls: a fully masked first pass followed by a graph-heat-kernel-corrupted soft action distribution and a supervised second pass. Details and the experimental variants are in [`docs/ssd_vla_method.md`](docs/ssd_vla_method.md).

The source package keeps the compatibility import path `dream_robotwin`; the Python distribution and user-facing method name are SSD-VLA. Historical protocol strings remain in serialized method configs and checkpoint metadata so old checkpoints remain identifiable. New repository files and documentation use SSD-VLA names.

## Layout

| Path | Purpose |
| --- | --- |
| `src/dream_robotwin/data/` | Action contracts, transforms, and validation |
| `src/dream_robotwin/soft_feedback/` | Native-token distribution representation and runtime |
| `src/dream_robotwin/soft_mask/` | Training, sampling, losses, and graph/simplex research variants |
| `scripts/` | SSD-VLA training entry points |
| `configs/` | Portable backbone and method templates |
| `tests/unit/` | Deterministic algorithm and action-contract tests |

## Setup

Use Python 3.10 or newer. Install PyTorch using the build appropriate for your CUDA version, then install the package:

```bash
python -m pip install -e '.[dev]'
```

For training, install the optional dependencies:

```bash
python -m pip install -e '.[train]'
```

The official Dream-VLX training backend, the pinned soft-masking trainer interface, and Dream-VL weights are external dependencies and are not vendored. Set these variables before using the example configuration:

```bash
export DREAM_VLX_ROOT=/path/to/Dream-VLX
export DREAM_VL_CHECKPOINT=/path/to/Dream-VL-7B
export SSD_VLA_SOFTMASK_ROOT=/path/to/soft-masked-diffusion-language-models
export SSD_VLA_DATA_ROOT=/path/to/your/rlds_dataset
export SSD_VLA_DATASET_NAME=your_registered_rlds_dataset
export SSD_VLA_OUTPUT_ROOT=/path/to/your/output_directory
```

Review and adapt [`examples/ssd_vla_training.yaml`](examples/ssd_vla_training.yaml) to your dataset, machine, and approved training budget. The template values are examples, not a report of an included run.

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  scripts/train_ssd_vla.py --config examples/ssd_vla_training.yaml
```

The dataset must already be registered with the Dream-VLX RLDS loader and provide train-only action statistics and a split manifest at the paths configured in `configs/methods/ssd_vla.yaml`.

## Tests

```bash
python -m pytest tests/unit -q
```

The unit tests do not need a GPU, pretrained weights, or project datasets. Tests that exercise the external Dream-VLX trainer are skipped unless the compatible backend is available.

## External components

See [`docs/dependencies.md`](docs/dependencies.md) for upstream repositories and the boundary between SSD-VLA code and external components. Model weights and benchmark datasets must be obtained separately under their own terms.

## License

No license has been selected for this private repository. Do not redistribute its contents unless the project owners approve a license.
