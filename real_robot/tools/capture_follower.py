"""Capture-local adapter: remember the target actually passed to the motor bus.

Tracks startup parking as well as teleoperation after optional follower clipping.
Keeps effort and calibration; normal packets enable without clearing faults.
The bus starts in position-velocity mode; the capture session selects follow mode.
"""

import numpy as np
from piper_dual import PiperFollower

MOTORS = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")


def gripper_fault(code):
    names = ("低电压", "电机过温", "驱动器过流", "驱动器过温", "传感器异常", "驱动器错误")
    return ",".join(name for bit, name in enumerate(names) if int(code) & (1 << bit))


class CaptureFollower(PiperFollower):
    def __init__(self, config):
        super().__init__(config)
        self.last_command = None
        sdk = self.bus.piper
        original_gripper_ctrl = sdk.GripperCtrl

        def ensure_gripper_ok():
            feedback = sdk.GetArmGripperMsgs()
            if feedback.time_stamp > 0:
                fault = gripper_fault(feedback.gripper_state.status_code)
                if fault:
                    raise RuntimeError(f"{self.id}: 夹爪故障({fault})，停止发送，不自动清错")

        def normal_gripper_ctrl(gripper_angle, gripper_effort, gripper_code, set_zero=0):
            ensure_gripper_ok()
            code = 0x01 if gripper_code == 0x03 and set_zero == 0 else gripper_code
            return original_gripper_ctrl(gripper_angle, gripper_effort, code, set_zero)

        sdk.GripperCtrl = normal_gripper_ctrl
        original_set_action = self.bus.set_action

        def tracked_set_action(action, is_conv=True):
            normalized = action if is_conv else self.bus._normalize(action)
            command = np.asarray([normalized[name] for name in MOTORS], dtype=float)
            if not np.isfinite(command).all():
                raise ValueError("Non-finite follower command")
            ensure_gripper_ok()
            result = original_set_action(action, is_conv=is_conv)
            self.last_command = command.copy()
            return result

        self.bus.set_action = tracked_set_action


def last_pair_command(followers):
    commands = [arm.last_command for arm in followers]
    if any(c is None for c in commands):
        raise RuntimeError("缺少从臂最后发送目标，拒绝用反馈位置代替它启动返回")
    return np.concatenate(commands).copy()
