"""Read committed capture progress and preserve interrupted attempts without hardware."""

import json
import os
import tempfile
import re
from pathlib import Path

COMMITTED = re.compile(r"episode_(\d{6})")
PENDING = re.compile(r"\.episode_(\d{6})\.partial")
REJECTED = re.compile(r"episode_(\d{6})_attempt_(\d{3})\.partial")


def workspace(root):
    path = Path(root) / ".workbench.json"
    if path.is_symlink():
        raise ValueError("Invalid workbench metadata")
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        try:
            json.dump(obj, tmp, ensure_ascii=False, indent=2)
            if path.exists():
                os.fchmod(tmp.fileno(), path.stat().st_mode & 0o777)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def mark_refilled(root, number):
    state = workspace(root)
    if state.get("removed_episodes", {}).pop(str(number), None):
        write_json(Path(root) / ".workbench.json", state)


def config_mismatch(original, current, calibration):
    fields = ("fps", "width", "height", "cameras", "realsense", "teleop", "follower_gripper_range_raw")
    for field in fields:
        if original.get(field) != current.get(field):
            return field
    prior = original.get("leader_gripper_calibration")
    if (prior or {}).get("ports") != (calibration or {}).get("ports"):
        return "leader_gripper_calibration"
    return None


def inspect_progress(root, plan):
    root = Path(root)
    manifest = json.loads((root / "batch.json").read_text())
    if manifest.get("format") != "piper_episode_batch_v1":
        raise ValueError("Unknown capture batch format")
    if manifest.get("requested_episodes") != len(plan["episodes"]):
        raise ValueError("Saved batch episode count differs from its task plan")
    if manifest.get("experiment") != plan.get("experiment"):
        raise ValueError("Saved experiment name differs from its task plan")
    if manifest.get("plan_start", 1) != 1 or manifest.get("plan_count", len(plan["episodes"])) != len(
        plan["episodes"]
    ):
        raise ValueError("This batch was recorded from a plan subset; cannot resume it as a full plan")
    saved = json.loads((root / "task_plan.json").read_text())
    if saved != plan:
        raise ValueError("The saved task plan differs; keep the original plan unchanged")
    if (root / "episodes").is_symlink():
        raise ValueError("Invalid episode directory")
    entries = list((root / "episodes").iterdir())
    committed = {}
    pending = []
    for path in entries:
        if path.is_symlink() or (path / "episode.json").is_symlink():
            raise ValueError("Invalid episode path")
        match = COMMITTED.fullmatch(path.name)
        incomplete = PENDING.fullmatch(path.name)
        if match:
            if not path.is_dir():
                raise ValueError(f"Committed episode is not a directory: {path}")
            number = int(match.group(1))
            marker = json.loads((path / "episode.json").read_text())
            if number < 1 or number > len(plan["episodes"]):
                raise ValueError(f"Episode outside task plan: {path}")
            if (
                marker.get("format") != "piper_episode_v1"
                or marker.get("complete") is not True
                or marker.get("batch_episode") != number
                or marker.get("task") != plan["episodes"][number - 1]["task"]
            ):
                raise ValueError(f"Committed episode does not match its task plan: {path}")
            committed[number] = path
        elif incomplete:
            if not path.is_dir():
                raise ValueError(f"Interrupted attempt is not a directory: {path}")
            pending.append(int(incomplete.group(1)))
        else:
            raise ValueError(f"Unexpected file in episodes/; inspect before resuming: {path}")
    numbers = set(committed)
    remaining = [n for n in range(1, len(plan["episodes"]) + 1) if n not in numbers]
    if len(pending) > 1 or any(n not in remaining for n in pending):
        raise ValueError("Interrupted episode does not match the saved task plan")
    removed = workspace(root).get("removed_episodes", {})
    # Only explicit, recoverable workbench deletions may leave a gap.
    last = max([*numbers, *pending], default=0)
    for n in remaining:
        if n < last and not re.fullmatch("[0-9a-f]{24}", str(removed.get(str(n), ""))):
            raise ValueError("Committed episodes have gaps; inspect them before resuming")
    return numbers, remaining, pending[0] if pending else None


def inspect_batch(root, plan):
    numbers, _, pending = inspect_progress(root, plan)
    return len(numbers), bool(pending)


def next_attempt(root, number):
    highest = 0
    for path in (Path(root) / "rejected").glob(f"episode_{number:06d}_attempt_*.partial"):
        match = REJECTED.fullmatch(path.name)
        if match and int(match.group(1)) == number:
            highest = max(highest, int(match.group(2)))
    return highest + 1


def archive_pending(root, number):
    root = Path(root)
    pending = root / "episodes" / f".episode_{number:06d}.partial"
    if not pending.exists():
        return next_attempt(root, number)
    rejected = root / "rejected"
    rejected.mkdir(exist_ok=True)
    attempt = next_attempt(root, number)
    if attempt > 999:
        raise ValueError("Too many attempts for this episode")
    destination = rejected / f"episode_{number:06d}_attempt_{attempt:03d}.partial"
    pending.rename(destination)
    print(f"【续采】未提交的回合已保留在 {destination}；将重录该回合。", flush=True)
    return attempt + 1
