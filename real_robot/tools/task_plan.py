"""Load a fixed, reviewable task order before opening capture hardware."""

import json
from collections import Counter
from pathlib import Path


def load_task_plan(value, base):
    path = Path(value).resolve()
    if not path.is_relative_to(Path(base).resolve()):
        raise ValueError("task-plan must be under the experiment directory")
    return validate_task_plan(json.loads(path.read_text()))


def validate_task_plan(plan):
    """Apply the same checks to a new in-memory plan and a saved plan."""
    if not isinstance(plan, dict) or plan.get("format") != "piper_task_plan_v1":
        raise ValueError("Unknown task-plan format")
    episodes = plan.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("task-plan needs at least one episode")
    for number, item in enumerate(episodes, 1):
        if not isinstance(item, dict) or type(item.get("episode")) is not int or item["episode"] != number:
            raise ValueError(f"task-plan episode {number} is missing or out of order")
        if not isinstance(item.get("task"), str) or not item["task"].strip():
            raise ValueError(f"task-plan episode {number} needs a nonempty task")
    if plan.get("prompt_mode") in ("quota_shuffled", "quota_grouped", "quota_appended"):
        categories = plan.get("prompt_categories", [])
        expected = {}
        tasks = set()
        for item in categories:
            name, task, count = item.get("name"), item.get("task"), item.get("count")
            if not isinstance(name, str) or not name.strip() or name in expected:
                raise ValueError("Invalid or duplicate prompt category")
            if (
                not isinstance(task, str)
                or not task.strip()
                or task in tasks
                or type(count) is not int
                or count < 1
            ):
                raise ValueError("Invalid prompt content or quota")
            expected[name] = (task, count)
            tasks.add(task)
        counts = Counter()
        for item in episodes:
            name = item.get("prompt_category")
            if name not in expected or item["task"] != expected[name][0]:
                raise ValueError("Episode prompt does not match its category")
            counts[name] += 1
        if plan.get("prompt_mode") == "quota_grouped":
            ordered = [name for name, value in expected.items() for _ in range(value[1])]
            if [item.get("prompt_category") for item in episodes] != ordered:
                raise ValueError("Episodes must follow prompt category order")
        if counts != {name: value[1] for name, value in expected.items()}:
            raise ValueError("Episode counts do not match prompt quotas")
    return plan


def describe_task(item):
    if isinstance(item.get("display"), str) and item["display"].strip():
        return item["display"]
    parts = [
        f"{key}={item[key]}"
        for key in ("object", "source_tray", "target_tray", "active_arm")
        if key in item
    ]
    return "；".join(parts)


def print_task_prompt(message, task_prompt=None):
    """Repeat the current episode's task immediately above an input instruction."""
    if task_prompt:
        print(task_prompt, flush=True)
    print(message, flush=True)
