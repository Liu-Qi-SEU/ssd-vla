# Workstation scene sources

The launcher uses [catalog.py](../catalog.py) to select a fixed demo, a batch of 22 ID conditions or a batch of 20 OOD conditions. Each batch can also select a single model or condition. The split determines the task definition, prompt, success check and output path. Comb01–09 support the first 25 cases per condition. Comb10 uses up to 100 paired layouts.

[initial.json](initial.json) stores shared dimensions and the original demo poses. [id_initials.json](id_initials.json) stores the measured ID handoffs for Comb03, 05 and 06 and the single-bottle transforms for Comb04. [handoffs.json](handoffs.json) contains the held-object states for 12 OOD conditions. Comb01 shares the physical state across the paired ID and OOD targets. None of these files contains expert actions or model predictions.

Comb01, 05 and 06 use ALOHA inverse kinematics to recover joint positions from the measured end-effector poses. The two spatial shelf instructions share the same 25 physical states. [fixtures.json](fixtures.json) stores the original box layouts and colors of the three Comb06 fixtures. Each held scene undergoes 125 unconstrained physics ticks with contact and drift checks before scoring. The optional `finger_start_m` sets the starting finger positions during compression only. Three cup/plate scenes (8, 14 and 18) use a narrower gap to avoid catching the cup wall. Comb06 plate index 5 uses a collision-free joint solution for the same measured wrist pose in four conditions.

Comb03 uses the recorded joint positions. ID cutlery and the OOD fork use recorded drive targets. For ID `spoon_to_bowl` case 2, the simulator restores finger compression for 130 ticks at the recorded spoon pose before the same 125 free physics ticks. The wide-holder knife scene uses its measured handoff and closed active gripper. Comb02 reads the measured transforms. Comb04 ID adds a plate only when the case specifies one. Comb04 OOD constructs both bottles using the recorded yaws and verifies support, framing and visibility. Comb07–09 use the released drawer, bin and mug/bottle layouts. The index in a receipt is the position in the released case list. Source dataset indices may differ.

## Comb03 knife asset

ID `knife_to_bowl` and OOD `exclude_blue` use the [RoboCasa knife](comb03-knife/NOTICE.md). Git includes `knife.glb` and eight collision meshes in [comb03-knife](comb03-knife/). The launcher checks all nine SHA256 hashes against `knife_external.processed_files` in the installed `SSD-VLA-RoboTwin/sources.json` before loading the first model. To verify the files and preview a scene without a GPU, run this from the repository root.

~~~bash
./deploy.sh run -t 3 --ood exclude_blue --dry-run
~~~

For older offline installations, the launcher can also use a complete verified set in `SSD-VLA-RoboTwin/assets/custom_tasks/task3_held_cutlery_bowl_holder/assets/` or `third_party/comb03-knife/`. It still accepts a legacy `comb03-knife.tar.gz` at the repository root when no verified directory is available. Other conditions, including `fork`, skip the knife check.

## Shared workstation assets

The [object subset](objects) contains 13 unmodified visual or collision meshes from [RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186), from objects.zip. The bowl, plate, tray, holder, display stand and board are used alongside the SSD-VLA overlay. See [the upstream notice](objects/LICENSE) and [file digests](objects/SHA256SUMS). The shared offline kit provides the ALOHA robot, cup and simulation wheels.

The demos retain the corresponding camera sizes and model action representation. The lightweight controller uses local IK at 25 Hz and 250 Hz physics. It skips an arm pose if the IK result is invalid or the motion jumps too far. Results can differ from the native planner-based benchmark. See the [workstation instructions](../../deployment/WORKSTATION.md) for output fields.
