# Workstation scene sources

The launcher selects ID index 0 or the requested OOD prefix from [catalog.py](../catalog.py). [initial.json](initial.json) stores ID handoffs and shared dimensions. [handoffs.json](handoffs.json) contains the first 25 handoffs for each of the 12 OOD conditions that need additional held-object state. These snapshots contain no predicted or expert action sequences.

Comb01, 05 and 06 use ALOHA inverse kinematics to recover joint positions from the measured end-effector poses. The two spatial shelf instructions share the same 25 physical states. [fixtures.json](fixtures.json) stores the original box layouts and colors of the three Comb06 fixtures. Each held scene undergoes 125 unconstrained physics ticks with contact and drift checks before scoring. The optional `finger_start_m` sets the starting finger positions during compression only. Three cup/plate scenes (8, 14 and 18) use a narrower gap to avoid catching the cup wall. Comb06 plate index 5 uses a collision-free joint solution for the same measured wrist pose in four conditions.

Comb03 uses the recorded joint positions. The fork uses recorded drive targets. The wide-holder knife scene uses its measured handoff and closed active gripper. Comb02 reads the measured transforms and Comb04 constructs both bottles using the two recorded yaws and verifies support, framing and visibility. Comb07–09 use the released drawer, bin and mug/bottle layouts. The index in a receipt is the position in the released case list. Source dataset indices may differ.

## Separate Comb03 knife asset

The `exclude_blue` condition uses the original RoboCasa/Objaverse `knife_4` asset. The scene release lists its provenance in `SSD-VLA-RoboTwin/sources.json` under `knife_external`. The processed meshes are distributed separately from this repository. Supply `knife.glb` and `knife_collision_0.ply` through `knife_collision_7.ply` in `SSD-VLA-RoboTwin/assets/custom_tasks/task3_held_cutlery_bowl_holder/assets/`. Alternatively, place `comb03-knife.tar.gz` at the repository root. The launcher verifies each member against `processed_files` and stores the verified copies in `third_party/comb03-knife/` before loading a model. An existing set of processed files can be packed for an offline workstation by running this command in the directory containing the meshes.

~~~bash
tar -czf comb03-knife.tar.gz knife.glb knife_collision_{0..7}.ply
~~~

Other conditions, including `./deploy.sh run -t 3 --ood fork -n 25`, work without this asset.

The [object subset](objects) contains 13 unmodified visual or collision meshes from [RoboTwin2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186), from objects.zip. The bowl, plate, tray, holder, display stand and board are used alongside the SSD-VLA overlay. See [the upstream notice](objects/LICENSE) and [file digests](objects/SHA256SUMS). The shared offline kit provides the ALOHA robot, cup and simulation wheels.

The demos retain the corresponding camera sizes and model action representation. The lightweight controller uses local IK at 25 Hz and 250 Hz physics. It skips an arm pose if the IK result is invalid or the motion jumps too far. Results can differ from the native planner-based benchmark. See the [workstation instructions](../../deployment/WORKSTATION.md) for output fields.
