# SSD-VLA method

SSD-VLA is the user-facing name for the stage-two VLA method. The implementation uses a fixed action tape with learned token distributions and continuous action decoding. The code retains historical protocol IDs in checkpoint metadata for compatibility; those IDs are not the method's public name.

## Action representation

For each observation and instruction, the policy predicts a horizon of 25 dual-arm actions. Each action has 14 continuous dimensions: 3D translation, 3D rotation-vector increment, and an absolute gripper command for each arm. Each arm has five fields per time step: translation direction and magnitude, rotation direction and magnitude, and gripper opening. The action tape has 25 × 2 × 5 = 250 physical fields. Direction, magnitude, and gripper fields use separate valid candidate sets; padded token IDs are excluded from probability normalization.

The model produces a probability distribution for each physical field rather than committing to an intermediate hard token. Expected action values are decoded from these distributions. The objective combines categorical field supervision with continuous action error and a locality penalty for magnitude distributions.

## Main training recipe

[`configs/methods/ssd_vla.yaml`](../configs/methods/ssd_vla.yaml) is the canonical two-forward recipe. Its compatibility protocol ID is `self_refinement_v7_2f_fullmask`.

1. The first model call receives the fully masked future action tape.
2. The resulting field distributions are corrupted with the configured physical graph heat kernel.
3. The second input mixes the MASK embedding with the corrupted expected token embedding according to the sampled noise level.
4. The second model call is supervised against the expert action chunk. The first call is detached from the loss.

The physical graph connects signed translation/rotation directions according to their axis geometry and connects neighboring magnitude bins. The still action is an isolated node and gripper candidates use the identity kernel. Graph corruption is performed in each field's valid candidate space before projection into the shared token embedding space.

At inference, the action tape starts fully masked and the runtime applies the configured soft-distribution refinement schedule. Call count and action execution horizon are runtime settings and must be reported with evaluation results.

## Included experimental variants

The ten released policies all use the main recipe above. The following recipes are included only as implementation references:

- `ssd_vla_iterative.yaml`: 10-call self-refinement with graph corruption.
- `ssd_vla_denoising.yaml`: one supervised denoising call during training, with the matching iterative inference path.
- `ssd_vla_graph_bridge_experimental.yaml`: mask-free graph heat/Bayes bridge.
- `ssd_vla_simplex_experimental.yaml`: a soft Simplex/Dirichlet bridge.
- `ssd_vla_2forward_expert_init.yaml`: two-forward expert-initialized variant.

These variants are code paths, not claims that each is the final method or has a validated performance advantage. Keep their settings and results separate.

## Scope and limitations

This repository provides the method implementation and integration entry points. It does not distribute task data, expert trajectories, normalization statistics, pretrained weights, or evaluation videos. Reproducing a run requires the exact dataset manifest, data statistics, base model revision, runtime dependencies, and task/environment version used by that experiment.
