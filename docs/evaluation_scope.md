# SSD-VLA simulation evaluation, edition 2

Use `tasks.json` from [SSD-VLA-RoboTwin](https://www.modelscope.cn/datasets/Shuqiliu/SSD-VLA-RoboTwin) as the allowlist. The ten combinations cover 20 base operations in five families (pick, stack, place, insert and open). An operation can occur in multiple conditions. There are **22 ID conditions and 20 OOD conditions**, with 3,675 input records in total. Repeated seeds across prompts are intentional.

The data contain 25 inputs per condition for the Comb03 exclusion task and all Comb08 and Comb09 tasks, and 100 per condition elsewhere. Report the number of completed, valid episodes for each run. A larger input budget does not increase the denominator of an earlier run.

## OOD reporting groups

Each key below resolves to the exact condition files through `ood_groups` in the index. Only the first and eighth groups combine multiple conditions.

| Comb | Key | Test | Conditions |
| --- | --- | --- | ---: |
| 01 | less_frequent | Put the less frequent item on the rack: bowl from cup/bowl, plate from cup/plate or bowl/plate | 3 |
| 02 | drinking | Pick the drinking container from the bottle/plate scene, v3 | 1 |
| 03 | exclude_blue | Knife into the wide holder, blue bowl reserved for soup; back3 v2, 1.4× opening | 1 |
| 03 | fork | Unseen fork into the original holder | 1 |
| 04 | on_plate | Pick the bottle on the plate from a two-bottle scene | 1 |
| 05 | right_plate | Select the right plate for stacking | 1 |
| 06 | bowl_tray | Bowl to food tray | 1 |
| 06 | specified_shelf | Plate to upper surface of the specified left or right shelf, from the robot's perspective | 2 |
| 06 | plate_tray | Plate to food tray on the same side | 1 |
| 06 | cup_rack | Cup to rack | 1 |
| 06 | bowl_rack | Bowl to rack | 1 |
| 06 | ivory_rack | Plate to ivory rack with black shelf distractor | 1 |
| 07 | position | Open by side instead of color, with an empty top | 1 |
| 08 | disposal | Open the one meant for disposal rather than storage. Original v5 layout | 1 |
| 09 | mug_handle | Select the mug by its side grip; mug and bottle on opposite sides | 1 |
| 10 | stack_cup | Put one cup inside the other. | 1 |
| 10 | open_cabinet | Slide the cabinet door aside. | 1 |

## Reproduction notes

- **Training.** Comb01 draws valid action windows with equal weight for each object pair and layout, then 90:10 within each pair and layout. The raw pool contains 120 demonstrations. Comb09 has 30 mug and 270 bottle training entries from 60 distinct demonstrations. Comb10 has 50 mirrored scene pairs, each with both target actions. See the [ID setups and paired rollout](../simulation/README.md).
- **ID.** For the reference comparison, use step 10000 and the first five fixed inputs per condition. Average the success rates at 1, 2 and 10 calls equally within each condition, then average the 22 conditions equally. This is 330 executions on paired inputs. Keep extended runs separate.
- **Checkpoints.** The main release uses step 10000. The Comb08 disposal comparison at 1, 2 and 10 calls and the Comb10 paraphrase comparison at 10 calls use the supplementary step 5000 checkpoints and the first 25 inputs per condition. Report the step and call count with each result.
- **Scoring.** Comb05 OOD records right-side choice in `outcome.selection.correct` (12 cm horizontal radius, released, 25 physics steps). Strict stable stacking uses 5 cm alignment and 125 physics steps; use full success for ID. Comb08 bin opening is latched once the gap reaches 3 cm. Comb09 OOD requires same-side two-finger pickup above 4 cm and inactive TCP displacement at most 1 cm throughout. Comb10 uses the original inactive-arm bound and native scoring; the historical identifier in the files is retained for compatibility. Count `success`, not the intermediate goal flag.

The scene files and code describe evaluation inputs and predicates. They contain no rollout results. See the [integration requirements](../simulation/README.md#integration-scope) before running them.
