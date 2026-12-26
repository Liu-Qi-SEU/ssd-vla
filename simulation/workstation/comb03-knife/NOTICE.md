# Comb03 knife meshes

Source credit goes to the RoboCasa Team for the [RoboCasa assets dataset](https://huggingface.co/datasets/robocasa/robocasa-assets/tree/1b92c3d02ca4354984fec961357db0bff7b32166). [RoboCasa](https://github.com/robocasa/robocasa) publishes its assets under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The model comes from `objaverse/knife/knife_4/` in `objaverse.zip`. The source XML names it `kitchen_knife_3` and the material is `small_kitchen_knife`. This source folder did not include a separate creator credit or Objaverse identifier.

For SSD-VLA, the model was scaled and reoriented for the gripper, exported as a textured GLB and divided lengthwise into eight convex collision meshes in PLY format. [SHA256SUMS](SHA256SUMS) records the processed files used by the released Comb03 scenes. The original source file hashes are in `SSD-VLA-RoboTwin/sources.json` under `knife_external`.
