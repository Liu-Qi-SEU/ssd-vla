"""Per-run MOVE_J limits in normalized acquisition coordinates."""

import math
import sys

# Position/velocity teleop settings are informational. Do not use them as motion gates.
DEFAULTS = {"joint_speed": 10.0, "joint_accel": 40.0, "gripper_speed": 10.0}
REFERENCE = {"joint_speed": 20.0, "joint_accel": 80.0, "gripper_speed": 40.0}
LABELS = {"joint_speed": "关节速度", "joint_accel": "关节加速度", "gripper_speed": "夹爪速度"}


def checked(settings):
    values = {}
    for name, default in DEFAULTS.items():
        value = settings.get(name, default)
        if type(value) not in (int, float) or not 0 < value <= sys.float_info.max:
            raise ValueError(f"{LABELS[name]}须为有限正数")
        # The braking solver squares a*dt and divides joint gaps by a.
        if name == "joint_accel" and not sys.float_info.min * 512 <= value <= math.sqrt(sys.float_info.max):
            raise ValueError("关节加速度超出制动计算数值范围")
        values[name] = float(value)
    return values


def description(values):
    return "、".join(f"{LABELS[k]} {values[k]:g}" for k in DEFAULTS) + "（归一化单位，速度 /s，加速度 /s²）"
