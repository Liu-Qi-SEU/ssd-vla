"""Evaluation-only V1 codec, preserving its original prompt, tape and readout."""

import torch

from dream_robotwin.prompts import build_action_messages

from .config import method_identity
from .representation import ActionRepresentation
from .tokens import NativeTape

V1_CONVENTIONS = """Action conventions: predict 25 timesteps, each with left-arm then right-arm fields:
translation direction, translation magnitude, rotation direction, rotation magnitude, gripper.
World +x=right, -x=left, +y=forward, -y=backward, +z=up, -z=down.
Rotation is a local rotation vector: X/x=+/-x, Y/y=+/-y, Z/z=+/-z.
Nonzero direction weights are signed component magnitudes divided by their absolute sum; still denotes zero motion.
Magnitude digits j=0..9 denote j/9 of the physical radius. Their probability-weighted mean gives the magnitude.
closed=0 and open=1 denote absolute gripper openings. All fields remain revisable.
Decode direction b from opposite-axis weight differences, then motion=rho*||b||_1*b/max(||b||_2,1e-6).
Decode the final full distributions without selecting a final token. Translation radius={translation_radius:.9g} m;
rotation radius={rotation_radius:.9g} rad. Preserve the fixed field and timestep order."""


class V1NativeTape(NativeTape):
    def append(self, prompt_ids):
        ids = list(prompt_ids) + self.tokenizer.encode("\nActions:\n", add_special_tokens=False)
        space = self.tokenizer.encode(" ", add_special_tokens=False)
        newline = self.tokenizer.encode("\n", add_special_tokens=False)
        positions = []
        for slot in range(self.representation.slots):
            positions.append(len(ids))
            ids.append(self.mask_id)
            ids += newline if slot % 10 == 9 else space
        return torch.tensor(ids), torch.tensor(positions)

    def metadata(self):
        metadata = super().metadata()
        metadata.pop("format_version")
        metadata.pop("row_template")
        metadata["conventions"] = V1_CONVENTIONS
        return metadata


class V1SoftFeedbackTokenizer:
    """Load only the recorded V1 semantics; never inject V2 still gates or labels."""

    is_soft_feedback = True

    def __init__(self, tokenizer, config):
        if (config.get("decoder") != "net_l1_direction_mass_v1"
                or config.get("horizon") != 25 or config.get("epsilon") != 1e-6
                or "translation_still_threshold_m" in config or "rotation_still_threshold_rad" in config):
            raise ValueError("Unsupported V1 soft-feedback representation")
        self.tokenizer, self.config = tokenizer, config
        self.representation = ActionRepresentation(
            **config["radii"], translation_still_threshold_m=0., rotation_still_threshold_rad=0.,
        )
        self.tape = V1NativeTape(tokenizer, self.representation)

    def messages(self, instruction, image_count):
        return build_action_messages(instruction, image_count, {
            "action_prompt": V1_CONVENTIONS.format(**self.config["radii"]),
        })

    def metadata(self):
        return dict(format_version=1, identity=method_identity(self.config), method=self.config,
                    codec=self.tape.metadata())
