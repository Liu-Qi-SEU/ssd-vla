"""Prompt helpers for the opt-in V5 task-stage reasoning pilot."""

from __future__ import annotations

from copy import deepcopy


def build_stage_messages(instruction: str, has_previous_observation: bool,
                         previous_state: list[float] | None, current_state: list[float]) -> list[dict]:
    image_count = 6 if has_previous_observation else 3
    temporal_note = (
        "The first three images are the previous observation (head, left wrist, right wrist); "
        "the next three are the current observation in the same order."
        if has_previous_observation else
        "Only the current observation is available; do not infer motion across time."
    )
    state_note = f"Current 14D end-effector state [left xyz/rotvec/gripper, right xyz/rotvec/gripper]: {current_state}."
    if has_previous_observation:
        state_note = (
            f"Previous 14D end-effector state [left xyz/rotvec/gripper, right xyz/rotvec/gripper]: "
            f"{previous_state}.\n{state_note}"
        )

    prompt = (
        f"Task instruction: {instruction}\n{temporal_note}\n{state_note}\n\n"
        "Briefly describe the task progress you infer from the observations, the visual evidence for that assessment, "
        "and what remains uncertain. Use your own wording; no predefined phase names or labels are required. "
        "Do not assume the bottle was grasped merely because a gripper is closed. If the observations do not establish "
        "whether it is held, say that this is unconfirmed. Do not propose or output robot actions."
    )
    return [{
        "role": "user",
        "content": [{"type": "image"}] * image_count + [{"type": "text", "text": prompt}],
    }]


def add_stage_hypothesis(messages: list[dict], summary: str) -> list[dict]:
    conditioned = deepcopy(messages)
    for message in reversed(conditioned):
        if message.get("role") != "user":
            continue
        for item in reversed(message.get("content", [])):
            if item.get("type") == "text":
                item["text"] += (
                    "\n\nCurrent progress hypothesis from the preceding visual assessment:\n"
                    f"{summary}\n"
                    "Treat this assessment as a hypothesis, verify it against the current observation, "
                    "and prioritize the current visual evidence and task instruction if they disagree."
                )
                return conditioned
    raise ValueError("Action messages do not contain a user text prompt")
