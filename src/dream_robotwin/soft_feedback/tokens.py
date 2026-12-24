"""Native token tape with fixed separators; future actions start entirely MASKed."""
import torch

from .representation import FIELD_TOKENS

SEMANTIC_CONVENTIONS = """Action conventions: predict 25 timesteps. Every row explicitly identifies both arms:
Step 00 | Left arm: translation direction, translation magnitude, rotation direction,
rotation magnitude, gripper | Right arm: same five fields.
World +x=right, -x=left, +y=forward, -y=backward, +z=up, -z=down.
Rotation is a local rotation vector: X/x=+/-x, Y/y=+/-y, Z/z=+/-z.
Nonzero direction weights are signed component magnitudes divided by their absolute sum; still denotes zero motion.
Magnitude digits j=0..9 denote j/9 of the physical radius. Their probability-weighted mean gives the magnitude.
closed=0 and open=1 denote absolute gripper openings. All fields remain revisable.
Decode direction b from opposite-axis weight differences, then motion=rho*||b||_1*b/max(||b||_2,1e-6).
Decode the final full distributions without selecting a final token. Translation radius={translation_radius:.9g} m;
rotation radius={rotation_radius:.9g} rad. Preserve the fixed field and timestep order."""

# The original threshold-bearing convention is the project default again.
# Keep the shortened variant explicit for historical ablation reproducibility.
# Physical deadzones remain in ActionRepresentation, independently of prompt text.
LEGACY_THRESHOLD_CONVENTIONS = SEMANTIC_CONVENTIONS.replace(
    "Magnitude digits",
    "Translation and rotation vectors with norm <= {translation_still_threshold_m:.3g} m and\n"
    "{rotation_still_threshold_rad:.3g} rad respectively are set to exactly zero and labeled still.\n"
    "Magnitude digits",
    1,
)
CONVENTIONS = LEGACY_THRESHOLD_CONVENTIONS


class NativeTape:
    def __init__(self, tokenizer, representation, *, conventions=CONVENTIONS):
        self.tokenizer, self.representation = tokenizer, representation
        self.conventions = conventions
        self.mask_id = tokenizer.mask_token_id
        if self.mask_id is None:
            raise ValueError("A native MASK token is required")
        self.field_ids = []
        for words in FIELD_TOKENS:
            ids = [tokenizer.encode(word, add_special_tokens=False) for word in words]
            if any(len(row) != 1 for row in ids):
                raise ValueError(f"Physical candidates must be single native tokens: {words}")
            ids = [row[0] for row in ids]
            if len(set(ids)) != len(ids) or self.mask_id in ids:
                raise ValueError("Physical candidates must be distinct and exclude MASK")
            self.field_ids.append(torch.tensor(ids, dtype=torch.long))
        self.union = torch.tensor(sorted({int(i) for ids in self.field_ids for i in ids}))
        self.union_indices = [torch.tensor([self.union.tolist().index(int(i)) for i in ids]) for ids in self.field_ids]

    def append(self, prompt_ids):
        ids = list(prompt_ids) + self.tokenizer.encode("\nActions:\n", add_special_tokens=False)
        space = self.tokenizer.encode(" ", add_special_tokens=False)
        newline = self.tokenizer.encode("\n", add_special_tokens=False)
        positions = []
        for slot in range(self.representation.slots):
            step, field = divmod(slot, 10)
            if field == 0:
                ids += self.tokenizer.encode(f"Step {step:02d} | Left arm: ", add_special_tokens=False)
            elif field == 5:
                ids += self.tokenizer.encode(" | Right arm: ", add_special_tokens=False)
            positions.append(len(ids))
            ids.append(self.mask_id)
            if field == 9:
                ids += newline
            elif field != 4:
                ids += space
        return torch.tensor(ids), torch.tensor(positions)

    def field_logits(self, union_logits):
        result = union_logits.new_full((*union_logits.shape[:-1], 10), -torch.inf, dtype=torch.float32)
        for field, size, slots in self.representation.groups(union_logits.device):
            result[:, slots, :size] = union_logits[:, slots].index_select(
                -1, self.union_indices[field].to(union_logits.device)
            ).float()
        return result

    def metadata(self):
        return dict(format_version=2, field_tokens=[list(words) for words in FIELD_TOKENS],
                    field_token_ids=[ids.tolist() for ids in self.field_ids],
                    mask_token_id=self.mask_id, vocab_size=len(self.tokenizer),
                    logits_alignment="action_position_minus_one", conventions=self.conventions,
                    tape_header="\nActions:\n",
                    row_template=("Step {step:02d} | Left arm: {5 fields} "
                                  "| Right arm: {5 fields}"),
                    field_separator=" ", step_separator="\n",
                    order="time_then_left_right_arm_then_five_fields")


class NoiseConditionedTape(NativeTape):
    """V7 has one explicit continuous-time embedding before the action tape.

    The existing digit embeddings are interpolated between adjacent anchors;
    no learned time module or new vocabulary entries are introduced.
    """
    noise_header = "\nNoise time (0=clean, 9=all MASK): "

    def __init__(self, tokenizer, representation, *, conventions=CONVENTIONS):
        super().__init__(tokenizer, representation, conventions=conventions)
        self.noise_header_ids = tokenizer.encode(self.noise_header, add_special_tokens=False)
        self.newline_ids = tokenizer.encode("\n", add_special_tokens=False)
        _, positions = self.append([])
        self.noise_offset = int(positions[0]) - len(self.noise_header_ids)

    def append(self, prompt_ids):
        prefix = list(prompt_ids) + self.noise_header_ids + [self.mask_id] + self.newline_ids
        return super().append(prefix)

    def metadata(self):
        result = super().metadata()
        result['noise_condition'] = dict(
            header=self.noise_header, encoding='linear_adjacent_native_digit_embeddings_9_times_noise_t',
            digit_token_ids=self.field_ids[1].tolist(), offset_before_first_action=self.noise_offset,
            time_convention='t=1_all_mask_t=0_clean')
        return result


class SimplexNoiseTape(NoiseConditionedTape):
    """Time header for a Dirichlet prior rather than the historical MASK state."""
    noise_header = "\nNoise time (0=clean, 9=prior): "

    def metadata(self):
        result = super().metadata()
        result['noise_condition']['time_convention'] = 't=1_dirichlet_prior_t=0_soft_clean'
        return result
