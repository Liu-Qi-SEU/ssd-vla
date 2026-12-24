# SSD-VLA simulation

The [scene dataset](https://www.modelscope.cn/datasets/Shuqiliu/SSD-VLA-RoboTwin) and this source tree belong together. The dataset has 46 named conditions and 4,075 scene records. A condition's case count is a test input budget, not a success-rate denominator. Use each record once per checkpoint and feedback count. Never mix ID and OOD outcomes or count simulator errors as failures.

| Combination | Training / ID setup | Released OOD conditions |
| --- | --- | --- |
| 01 | Held cup/bowl/plate pairs, shelf placement | Choose the lower-frequency target in each pair |
| 02 | Pick a named cola bottle or plate | Identify the drinking object by purpose |
| 03 | Held spoon to bowl/holder, knife to bowl | Exclude the blue bowl or insert a fork |
| 04 | Single bottle on plate or table | Pick the bottle on a plate among two bottles |
| 05 | Held bowl left/right, held plate left | Stack plate on the right |
| 06 | Cup to shelf/tray and bowl to shelf | Bowl or plate to food tray, cup/bowl to rack, plate to left/right shelf, ivory rack vs. black shelf |
| 07 | Drawer by color, clear tabletop | Drawer by side |
| 08 | Bin or drawer, original steel/graphite/amber layout | Disposal rather than storage |
| 09 | Single mug/bottle | Select the handled drinking vessel in an opposite-side two-object scene |
| 10 | Held cup, stack or open a sliding cabinet | Purpose, paraphrase and negation, each tested on both goals |

## Comb10: paired language evaluation

The final setup uses the direct handle push (v5). Training has 50 paired layouts and 100 demonstrations. Evaluation has 100 different seed pairs, 1040000 through 1040099. Per pair the scene and arm assignment are fixed across all eight cases. The held arm stacks; the free arm opens the cabinet while the held cup stays still. Negation alternates clause order, 50 pairs each.

| Condition | Stack | Open |
| --- | --- | --- |
| ID | Stack cup. | Open cabinet. |
| Purpose | Stack the two items used for drinking. | Open the unit used to store dishes. |
| Paraphrase | Put one cup inside the other. | Slide the cabinet door aside. |
| Negation, stack first | Stack the cups. Do not open the cabinet. | Do not stack the cups. Open the cabinet. |
| Negation, open first | Do not open the cabinet. Stack the cups. | Open the cabinet. Do not stack the cups. |

Inspect a downloaded case without running a simulator, from the repository root:

~~~bash
python scripts/download.py --simulation --task comb10
python simulation/comb10.py --condition negation --target open --pair 0 --inspect
~~~

For closed-loop integration, install RoboTwin with its official assets and XPolicyLab, set ROBOTWIN_ROOT to the RoboTwin checkout containing the XPolicyLab directory, and follow the model setup in the main README. The reference XPolicyLab checkout is fd420490b78219982cd0f72273f83102f82bfffa. The policy and simulator are separate processes on the same host. Use a policy environment with the Dream-VLX backend, and a simulator environment with SAPIEN, Vulkan, transforms3d, NumPy, PyYAML, Pillow and ffmpeg. Run the following commands in their respective terminals with the same SSD_VLA_ROOT and SSD_VLA_RUNS (defaults: data and outputs in this repository):

~~~bash
# Policy terminal, after downloading and verifying the checkpoint
python simulation/serve_comb10.py --port 8988
# Simulation terminal, once the policy prints READY
python simulation/comb10.py --condition purpose --target stack --pair 0 --calls 2 --port 8988
~~~

The simulator compares physical state to the distributed reference before inference. It also checks paired first frames locally. Use a new output root after changing render hardware. It writes head.mp4, a trace, model actions and receipt.json for each completed episode. A receipt is required for scoring. The 25-step action chunk is re-observed after every 25 controls, up to 600 controls. Calls are 1, 2 or 10. The release checks cover the scenario data and source integration; full GPU rollouts on a clean workstation are not yet validated.

## Integration scope

- configs/ contains scene settings. Expand ROBOTWIN_ROOT and SSD_VLA_ROOT in the YAML before passing it to a runtime. The six Comb01 templates retain layout-specific placement clearances.
- custom_tasks/ contains task logic and success criteria. robotwin_overlay/envs/ contains extra task implementations for a separate RoboTwin checkout. The upstream software and assets remain external. For Comb03, see sources.json in the scene dataset for the separately required knife mesh and collision files.
- scripts/evaluation/ contains native episode and scoring modules, not a cluster scheduler. Comb01–09 still require local integration for simulator paths, task-specific initialization (including held-object planning), camera setup and policy transport. The scenario JSON files are not the internal worker YAML; do not pass them directly to the worker scripts. No executable pickle caches are distributed.
- policy/model.py provides the SSD-VLA XPolicyLab adapter. Use the unnorm_key matching the selected checkpoint. Legacy serialized names are retained for compatibility.
