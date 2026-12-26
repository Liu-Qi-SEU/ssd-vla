# SSD-VLA simulation

The [scene dataset](https://www.modelscope.cn/datasets/Shuqiliu/SSD-VLA-RoboTwin) and this source tree belong together. The dataset has 42 named conditions (22 ID, 20 OOD) and 3,675 input records. A condition's case count is a test input budget, not a success-rate denominator. Use each record once per checkpoint and feedback count. Never mix ID and OOD outcomes or count simulator errors as failures.

| Combination | Training / ID setup | Released OOD conditions |
| --- | --- | --- |
| 01 | Held cup/bowl/plate pairs, rack placement | Choose the lower-frequency target in each pair |
| 02 | Pick a named cola bottle or plate | Identify the drinking object by purpose |
| 03 | Held spoon to bowl/holder, knife to bowl | Exclude the blue bowl or insert a fork |
| 04 | Single bottle on plate or table | Pick the bottle on a plate among two bottles |
| 05 | Held bowl left/right, held plate left | Stack plate on the right; [selection and stacking are distinct](../docs/evaluation_scope.md) |
| 06 | Cup to shelf/tray and bowl to shelf | Bowl or plate to food tray, cup/bowl to rack, plate to left/right shelf, ivory rack vs. black shelf |
| 07 | Drawer by color, clear tabletop | Drawer by side |
| 08 | Bin or drawer, original steel/graphite/amber layout | Disposal rather than storage |
| 09 | Single mug/bottle | Select the handled drinking vessel in an opposite-side two-object scene |
| 10 | Held cup, stack or open a sliding cabinet | Two paraphrases: one per goal |

## Single-GPU demonstrations

Use [the workstation menu](../deployment/WORKSTATION.md) for one fixed physical ID rollout per checkpoint. For 25 cases per condition use `./deploy.sh run --all --id -n 25` for the [22 ID conditions](../deployment/WORKSTATION.md#批量测试-id) or `./deploy.sh run --all --ood -n 25` for all 20 OOD conditions. The [workstation assets](workstation/README.md) include handoff data for the first 25 cases and the [Comb03 knife meshes](workstation/comb03-knife/NOTICE.md). Comb01–09 use the lightweight SAPIEN controller with measured initial poses, local inverse kinematics and the three original camera sizes. The [workstation checks](workstation/success.py) track the selected scene's success criteria at each physics step after initialization. In scored runs, success stops control and discards the unused part of the prediction. Comb10 uses the existing paired evaluator. The remaining integration notes refer to full benchmark evaluation.

### Custom workstation instructions

Use `./deploy.sh run -t 10 --ood open -p 'Open the cabinet.' --index 0` to test a new instruction in a released scene. The launcher checks the original scene, records the supplied instruction separately and passes it to the policy on every prediction. Both simulation paths support the same [prompt and sampling options](../deployment/WORKSTATION.md#自定义指令). Observation-only runs continue to the control limit with `scored: false` and `success: null`. Add `--score-scene` to check the original physical goal. Keep custom prompt results separate from the released benchmark. The standalone two-terminal Comb10 commands below still use the preset instructions.

## Comb10: paired language evaluation

The final setup uses the direct handle push (v5). Training has 50 paired layouts and 100 demonstrations. Evaluation has 100 different seed pairs, 1040000 through 1040099. Per pair the scene and arm assignment are fixed across all four cases. The held arm stacks; the free arm opens the cabinet while the held cup stays still. These 400 records comprise 200 ID and 200 OOD inputs.

| Condition | Stack | Open |
| --- | --- | --- |
| ID | Stack cup. | Open cabinet. |
| Paraphrase | Put one cup inside the other. | Slide the cabinet door aside. |

Inspect a downloaded case without running a simulator, from the repository root:

~~~bash
python scripts/download.py --simulation --task comb10
python simulation/comb10.py --condition paraphrase --target open --pair 0 --inspect
~~~

For the standalone Comb10 rollout on Linux x86-64 and CPython 3.10, start the policy as shown below, then run **bash sim.sh** in another terminal for ID stack, pair 0. The [workstation guide](../deployment/README.md) covers offline bundles. XPolicyLab is not needed for this HTTP client. Alternatively, set ROBOTWIN_ROOT to a RoboTwin tree with the ALOHA AgileX embodiment, cup 021 and camera configuration. Use a separate simulation environment with SAPIEN 3.0.0b1, Vulkan ray tracing, six, transforms3d, NumPy 1.26.4, PyYAML, Pillow and FFmpeg or OpenCV. Run the following commands in their respective terminals with the same SSD_VLA_ROOT and SSD_VLA_RUNS (defaults: data and outputs in this repository):

~~~bash
# Policy terminal, after downloading and verifying the checkpoint
bash deploy.sh --policy-only --offline --serve --port 8988
# Simulation terminal, once the policy prints READY
python simulation/comb10.py --condition paraphrase --target stack --pair 0 --calls 2 --port 8988
~~~

Use --step 5000 in both terminals for the earlier checkpoint; both default to 10000. The step is included in output paths and checked by the server. The simulator compares physical state to the distributed reference before inference. It also checks paired first frames locally. Use a new output root after changing render hardware. It writes head.mp4, a trace, model actions and receipt.json for each completed episode. A receipt is required for scoring. The default is 2 inference passes per 25-step prediction, with a new observation after 25 controls and at most 600 controls. Pass `-c 10 -e 8 -m 150` to the simulation command to use 10 inference passes, replan after 8 controls and stop at 150 controls or on success. The sampler supports 1–250 passes and the simulator executes 1–25 actions at a time. Runs outside the standard 1, 2 or 10 passes, 25 controls per prediction and 600-control limit use the `comb10_workstation_custom_v1` protocol. Keep them separate from benchmark results.

The standalone package has been tested on one RTX PRO 5000 Blackwell with the step-10000 policy, ID stack pair 0, two calls. Other GPUs and drivers require local verification.

## Integration scope

- configs/ contains scene settings. Expand ROBOTWIN_ROOT and SSD_VLA_ROOT in the YAML before passing it to a runtime. The six Comb01 templates retain layout-specific placement clearances.
- custom_tasks/ contains task logic and success criteria. robotwin_overlay/envs/ contains extra task implementations for a separate RoboTwin checkout. The full upstream simulator and asset library remain external. For native Comb03 integration, see [comb03-knife](workstation/comb03-knife/) for the meshes and use the destination paths and hashes listed under `knife_external.processed_files` in the scene dataset’s `sources.json`. The workstation launcher resolves these files automatically.
- scripts/evaluation/ contains native episode and scoring modules, not a cluster scheduler. Full multi-scene benchmarking for Comb01–09 still requires local integration for simulator paths, task-specific initialization (including held-object planning), camera setup and policy transport. The scenario JSON files are not the internal worker YAML; do not pass them directly to the worker scripts. No executable pickle caches are distributed.
- policy/model.py provides the SSD-VLA XPolicyLab adapter. Use the unnorm_key matching the selected checkpoint. Legacy serialized names are retained for compatibility.
