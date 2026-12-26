"""Local-only paths and the Piper data contract. No hardware imports."""

import sys
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

NAMES = [
    f"follower{arm}.{joint}.pos"
    for arm in (1, 2)
    for joint in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
]
