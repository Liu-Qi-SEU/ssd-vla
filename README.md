# SSD-VLA

**双 Piper X 真机实验** · [工作站部署、录制回放与现场操作](real_robot/README.md) · 在仓库根目录运行 `./deploy.sh real list` 查看 T1–T4。已有仿真策略环境可以复用；真机权重、录制数据和设备配置需单独交接。

**单卡工作站** · [中文操作手册](deployment/WORKSTATION.md) · [输入自己的指令](deployment/WORKSTATION.md#自定义指令) · [批量测试 ID](deployment/WORKSTATION.md#批量测试-id) · [OOD 场景表](deployment/WORKSTATION.md#ood-场景表) · [首次安装](deployment/README.md)

SSD-VLA learns continuous dual-arm robot control using distributions over a vision-language model's native tokens. This repository contains the algorithm, training configurations and the simulation task implementations for Comb01–Comb10.

| Resource | Contents |
| --- | --- |
| [SSD-VLA-Comb](https://www.modelscope.cn/models/Shuqiliu/SSD-VLA-Comb) | One step-10000 adapter, vision weights, proprioception projector and statistics per combination; additional step-5000 policies for Comb08 and Comb10 |
| [SSD-VLA-RoboTwin](https://www.modelscope.cn/datasets/Shuqiliu/SSD-VLA-RoboTwin) | 22 ID and 20 OOD conditions, 3,675 scene records, asset overlay, upstream sources and checksums |
| [SSD-VLA-Trajectories](https://www.modelscope.cn/datasets/Shuqiliu/SSD-VLA-Trajectories) | Expert HDF5 archives and ready-to-use RLDS shards. 1,230 training entries; Comb09 repeats 60 underlying demonstrations with weighting. |
| [Dream-VL-7B](https://www.modelscope.cn/models/Dream-org/Dream-VL-7B) | Original base model, pinned to d7f77982f5511ff8abffd90e436b2813a4feb414 |

The model and trajectory repositories are populated incrementally. The main packages each have a SHA256SUMS file; the supplemental policies have a separate supplement_index.json and SHA256SUMS.5000. The [download helper](scripts/download.py) checks every selected file against the [local manifests](configs/distribution), so a missing or mismatched file is an error. Re-run after an interrupted upload or download. The model packages are inference checkpoints, not optimizer snapshots.

See [the evaluation scope](docs/evaluation_scope.md) for the 17 OOD reporting groups and metric definitions, and [the simulation guide](simulation/README.md) for task definitions, the final Comb10 prompts and paired evaluation, and the current integration limits.

## Run one or all ten policies on a workstation

After [installing the policy and shared simulator](deployment/README.md), stop any manually started policy and use one terminal in the repository root. The launcher checks local files, loads one policy at a time and releases the GPU when it finishes that policy's episodes.

~~~bash
./deploy.sh list                       # List demos, ID conditions and OOD conditions
./deploy.sh run                        # Choose interactively
./deploy.sh run --task comb05          # Run a single policy
./deploy.sh run --all                  # Run all ten sequentially
./deploy.sh run --help                 # Show all rollout options
~~~

### Try your own instruction

Select a checkpoint with `--model` (also `-t` or `--task`), choose one of its existing scenes with `--ood` and supply the task instruction with `-p` or `--prompt`. This works for all ten models. Use `-p` alone to type a line when prompted.

~~~bash
./deploy.sh run --model 10 --ood open -p
./deploy.sh run -t 10 --ood open -p 'Open the cabinet.' -n 5 --seed 42
~~~

Custom prompts default to **observation only**. The simulator records the entire episode up to the control limit and writes `success: null`. Changing the instruction leaves the physical scene intact. Add `--score-scene` only when the intended goal matches the selected condition. For example, `open` always scores cabinet opening, even if your text asks for cup stacking.

Compare wording on matched initial states by repeating `-p` or passing a UTF-8 file with one prompt per nonblank line. Preview the [three example prompts](examples/comb10_open_prompts.txt) below. Remove `--dry-run` to run all 15 episodes and score each prompt separately.

~~~bash
./deploy.sh run -t 10 --ood open --prompt-file examples/comb10_open_prompts.txt -n 5 --seed 42 --score-scene --dry-run
~~~

The launcher samples existing cases without replacement for custom prompts. Use `--seed` to repeat the draw or `--index 0` to replay one case. A bare `--ood` applies every prompt to every condition of the selected model. Each run writes a report and videos under `outputs/workstation/<timestamp>/`. Prompts are stored in plain text in the local report, plan and action logs. See the [paired comparison guide](deployment/WORKSTATION.md#对比多条指令).

### Control the rollout

For example, run Comb05 with 10 refinement passes per prediction, execute the first 8 actions, then observe again. Stop after 150 controls. These two commands are equivalent.

~~~bash
./deploy.sh run --task comb05 --inference-steps 10 --exec-steps 8 --max-steps 150
./deploy.sh run -t 5 -c 10 -e 8 -m 150
~~~

| Option | Meaning | Default |
| --- | --- | --- |
| `-c`, `--calls`, `--inference-steps` | Model forward passes per prediction (1–250) | 2 |
| `-e`, `--exec-steps` | Controls to execute from each 25-step prediction (1–25) | 25 |
| `-m`, `--max-steps` | Maximum controls per episode (positive integer) | 1,000 for Comb01, 02 and 04, 800 for Comb03 OOD, otherwise 600 |
| `--step` | Checkpoint training step | 10000, also 5000 for Comb08 and Comb10 |
| `--port` | Local policy port | 8988 |

The same options work with the menu and `--all`. Scored episodes stop on success even partway through a prediction. Otherwise they run until the control limit. Open `outputs/workstation/<timestamp>/README.md` for each outcome and video. By default each model runs one fixed ID scene.

### ID evaluation for all ten models

Use `--id` for the 22 released ID conditions. Each condition uses its original instruction and success criterion. `-n` counts episodes **per condition**. Choose one command below. Add `--dry-run` to check the selected cases and display their prompts without starting a policy.

~~~bash
./deploy.sh run --all --id -n 25 -c 2             # 22 conditions × 25 episodes = 550
./deploy.sh run -t 3 --id -n 25                   # All three Comb03 ID conditions = 75
./deploy.sh run -t 3 --id knife_to_bowl --index 2 # Replay one case
~~~

`./deploy.sh run --all` retains the ten fixed demos. For batch runs, choose either `--id` or `--ood`. Both support `--index` and `--seed`. Custom prompts require `--ood`. The [ID condition table](deployment/WORKSTATION.md#批量测试-id) lists the available targets. Each batch records its split in `plan.json` and reports results separately for each condition.

### OOD evaluation for all ten models

The [Comb03 knife meshes](simulation/workstation/comb03-knife/NOTICE.md) now ship with Git. On an existing workstation, run `git pull --ff-only` once. To verify all nine files against the installed scene dataset without loading a model, run `./deploy.sh run -t 3 --ood exclude_blue --dry-run`. See the [full condition table](deployment/WORKSTATION.md#ood-场景表).

~~~bash
./deploy.sh run --all --ood -n 25 -c 2       # 20 conditions × 25 episodes = 500
./deploy.sh run -t 6 --ood -n 25             # All seven Comb06 conditions = 175
./deploy.sh run -t 6 --ood left_shelf -n 25  # Only the left shelf = 25
./deploy.sh run -t 10 --ood stack -n 25       # 25 cup-stacking episodes
./deploy.sh run -t 10 --ood open -n 25        # 25 cabinet-opening episodes
./deploy.sh run -t 10 --ood both -n 25 -c 2   # 25 pairs, 50 episodes
~~~

Choose one command. `--ood` and `--ood all` select every released OOD condition for the selected models. `-n` / `--episodes` sets the number of cases **per condition and prompt** (default 1, up to 25 for Comb01–09 or 100 for Comb10 alone). Preset evaluations start at index 0 unless you select a seed or index. Each invocation uses a fresh directory. The launcher loads each policy once, runs its cases sequentially and lists the videos and receipts in the report. Each scored condition has its own success rate based on completed episodes. Comb05 reports right-side selection and strict stacking separately. The workstation uses local inverse kinematics for Comb01–09. See [evaluation scope](docs/evaluation_scope.md) before comparing these results with native benchmarks.

## Install the Comb10 policy

From the repository root on Linux x86-64 with NVIDIA drivers and Python 3.10–3.12:

~~~bash
bash install.sh
~~~

This creates a dedicated `.venv-ssd`, installs CUDA PyTorch and the policy dependencies, reuses local files, and verifies the Comb10 step-10000 policy and scenes. No preinstalled torch, simulator, Conda channel, or manual patch step is required. To also start the local policy, use `bash install.sh --serve`. See the [Chinese workstation guide](deployment/README.md) for offline wheels, supported hardware, and the difference between a preflight check and a rollout.

Once the first terminal prints READY, run **bash sim.sh** in a second terminal in this checkout for one Comb10 Stack cup episode. If Git works but GitHub Release downloads are blocked, use **bash sim.sh --git** instead. The simulator bundle targets Linux x86-64, Python 3.10 and NVIDIA Vulkan ray tracing. See the [offline instructions](deployment/README.md) to download separately.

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
| [`real_robot/`](real_robot/README.md) | Dual Piper X data collection, T1–T4 policy service, offline replay and supervised MOVE_J client |
| `configs/` | Portable backbone and method templates |
| `tests/unit/` | Deterministic algorithm and action-contract tests |

## Manual development and training setup

Skip this section for the standalone policy. Use Python 3.10 or newer. Install PyTorch using the build appropriate for your CUDA version, then install the package:

```bash
python -m pip install -e '.[dev]'
```

For training, install the optional dependencies:

```bash
python -m pip install -e '.[train]'
```

## Get the data and models

Install the download client in a Python environment. From the repository root, for example:

~~~bash
python -m pip install modelscope==1.37.1
python scripts/download.py --simulation --task comb10
python simulation/comb10.py --condition paraphrase --target stack --pair 0 --inspect
~~~

The scene overlay complements the upstream RoboTwin installation. The downloaded `sources.json` lists the base assets and the expected hashes of the Comb03 knife meshes included in this repository. The scripts use data/ by default. Use --root and set SSD_VLA_ROOT to the same absolute directory to relocate it.

Use clean external checkouts for the following commands. The patch adds the SSD-VLA training, recorded-EEF data and checkpoint interfaces to the pinned Dream-VLX source. Apply it once. Install the dependencies of both upstream projects in the policy environment.

~~~bash
git clone https://github.com/DreamLM/Dream-VLX.git ../Dream-VLX-SSD
export DREAM_VLX_ROOT="$(realpath ../Dream-VLX-SSD)"
git -C "$DREAM_VLX_ROOT" checkout a72fa4106eae97a923b531342fb692742809782f
git -C "$DREAM_VLX_ROOT" apply --check "$PWD/integrations/dream-vlx.patch"
git -C "$DREAM_VLX_ROOT" apply "$PWD/integrations/dream-vlx.patch"
git clone https://github.com/IBM/soft-masked-diffusion-language-models.git ../ssd-softmask
export SSD_VLA_SOFTMASK_ROOT="$(realpath ../ssd-softmask)"
git -C "$SSD_VLA_SOFTMASK_ROOT" checkout 8c3ec65872f6943ad366ffac877a0d6d8cffe29e
export USE_TF=0 MKL_THREADING_LAYER=GNU
export SSD_VLA_ROOT="$PWD/data"
export DREAM_VL_CHECKPOINT="$SSD_VLA_ROOT/Dream-VL-7B"
python scripts/download.py --models --task comb10
python scripts/download.py --training --task comb10
~~~

--models downloads the pinned base and selected policies and copies only verified tokenizer/processor dependencies into the checkpoints. To reuse an existing base, pass --base and set DREAM_VL_CHECKPOINT accordingly. --training fetches RLDS, --raw also includes HDF5 archives, --all fetches all components. Omit --task to select all ten. --offline checks locally available files. Only load model code from sources you trust.

Use the following commands to refresh an older scene dataset or get an earlier checkpoint. Refresh replaces mismatched indexed files after verifying their replacements. Unindexed files are ignored. Step 5000 is available only for comb08 and comb10; the default is 10000.

~~~bash
python scripts/download.py --simulation --refresh-scenes
python scripts/download.py --models --task comb10 --step 5000
~~~

## Train SSD-VLA

The [ten run configurations](configs/training) use 10,000 optimizer steps and global batch 32. Each has a matching method YAML. The launch below uses two processes for Comb10. Use runtime.world_size from each YAML; preserve global batch when changing the number of processes. The command with --dry-run validates data and arguments without starting training.

~~~bash
export SSD_VLA_DATA_ROOT="$SSD_VLA_ROOT/SSD-VLA-Trajectories/comb10/rlds"
export SSD_VLA_OUTPUT_ROOT="$PWD/outputs"
python scripts/train_ssd_vla.py --config configs/training/comb10.yaml --dry-run
torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_ssd_vla.py --config configs/training/comb10.yaml
~~~

For another dataset, start from [the example](examples/ssd_vla_training.yaml). Provide SSD_VLA_DATASET_NAME, registered RLDS features, a train-only statistics file and a split manifest. The main recipes use 25-step chunks, three views and a 14-dimensional adjacent end-effector action with absolute grippers.

## Tests

```bash
python -m pytest tests/unit -q
```

The unit tests do not need a GPU, pretrained weights, or project datasets. Tests that exercise the external Dream-VLX trainer are skipped unless the compatible backend is available.

## External components

See [`docs/dependencies.md`](docs/dependencies.md) for upstream repositories and the boundary between SSD-VLA code and external components. Model weights and benchmark datasets must be obtained separately under their own terms.

## License

No project-wide redistribution license has been granted. Upstream components retain their own terms; see [dependencies](docs/dependencies.md) and the notices in the simulation overlay.
