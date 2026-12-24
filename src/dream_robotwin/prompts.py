"""Prompt construction shared by SSD-VLA training and inference."""

from __future__ import annotations


def build_action_prompt(instruction: str, action_prompt: str = "", task_prompt: str | None = None) -> str:
    """Build a checkpoint-compatible task prompt."""
    question = (
        task_prompt.format(instruction=instruction.strip())
        if task_prompt is not None
        else f"What action should the robot take to {instruction}?"
    )
    guidance = str(action_prompt or "").strip()
    return f"{question}\n\n{guidance}" if guidance else question


def build_action_messages(instruction: str, image_count: int, config: dict) -> list[dict]:
    """Create the multimodal message with checkpoint-owned prompt templates."""
    messages = []
    system = str(config.get("system_prompt", "")).strip()
    if system:
        messages.append({"role": "system", "content": system})
    prompt = build_action_prompt(instruction, config.get("action_prompt", ""), config.get("task_prompt"))
    messages.append(
        {
            "role": "user",
            "content": [{"type": "image"}] * image_count + [{"type": "text", "text": prompt}],
        }
    )
    return messages
