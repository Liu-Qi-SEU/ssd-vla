"""Capture mode selection after alignment; never reset or disable an arm.

This is PC target forwarding over separate CAN interfaces. Selecting the official
firmware high-follow mode does not turn it into a physical master/slave CAN link.
"""

import json
import time
from pathlib import Path
import numpy as np
from tools.capture_follower import last_pair_command
from tools.start_pose import JOINTS, TOLERANCE, vector

MODES = ("position_velocity", "high_follow")


def confirm_position_mode_recovery(marker_path, ask=input):
    """A local history guard, not a measurement of the firmware's current mode.

    SDK status does not distinguish MOVE J position-velocity from MOVE J high-follow.
    Keep the marker across successful exits and partial mode-switch failures. Before
    another startup/parking, require the operator to restore the firmware externally.
    """
    path = Path(marker_path)
    if not path.exists():
        return True
    print("上次采集曾准备发送官方高跟随指令；正常退出不会自动恢复位置速度模式。")
    print(
        "本程序启动归位使用位置速度模式。请先按厂商流程恢复/复位并确认已恢复；复位可能卸力，先支撑机械臂。"
    )
    print("这只是本地历史提醒，不能检测固件当前模式；不要删除状态文件来代替设备恢复。")
    if ask("已完成恢复输入 POSITION_READY 继续，其他输入退出：").strip() != "POSITION_READY":
        return False
    path.unlink()
    return True


def check_followers(arms):
    """Check both arms before either one receives the next target."""
    for arm in arms:
        status = arm.bus.piper.GetArmStatus()
        if not 0 <= time.time() - status.time_stamp <= 0.5:
            raise RuntimeError(f"{arm.id}: 固件状态反馈过期，停止发送")
        code = int(status.arm_status.arm_status)
        errors = int(status.arm_status.err_code)
        if code != 0 or errors != 0:
            raise RuntimeError(f"{arm.id}: 固件状态码 {code}，错误码 {errors}，停止发送")
        enabled = arm.bus.piper.GetArmEnableStatus()
        if len(enabled) != 6 or not all(enabled):
            raise RuntimeError(f"{arm.id}: 未全部使能，停止发送")


class FollowModeSession:
    def __init__(self, config, marker_path, report_path, control_hz):
        self.cfg = config
        self.marker_path = Path(marker_path)
        self.report_path = Path(report_path)
        self.activated = False
        self.report = {
            "transport": "pc_target_forwarding_separate_can",
            "native_can_direct_link": False,
            "follow_mode_command": config["follow_mode"],
            "mode_ctrl_command": [
                1,
                1,
                100 if config["follow_mode"] == "high_follow" else config["sdk_speed_percent"],
                0xAD if config["follow_mode"] == "high_follow" else 0,
            ],
            "speed_percent_applies_to_following": config["follow_mode"] == "position_velocity",
            "target_processing": "smooth" if config["enabled"] else "direct",
            "joint_following_window": config["joint_following_window"] if config["enabled"] else None,
            "control_hz": control_hz,
            # GetArmModeCtrl is a control-frame echo, not a firmware mode ACK.
            "firmware_high_follow_ack_available": False,
            "stage": "not_started",
        }
        self._save_report()

    def _save_report(self):
        self.report_path.write_text(json.dumps(self.report, indent=2))

    def activate(self, arms, initial, state):
        """Select mode only at the first aligned, continuous command boundary."""
        if self.activated:
            return
        initial, state = vector(initial), vector(state)
        check_followers(arms)
        if not np.allclose(initial, last_pair_command(arms), rtol=0, atol=1e-5):
            raise RuntimeError("模式切换目标与最后发送目标不一致，拒绝切换")
        if np.any(np.abs(initial - state)[JOINTS] > TOLERANCE[JOINTS]):
            raise RuntimeError("关节实际位置尚未对齐，拒绝切换跟随模式")
        if any(arm.bus.motion_control_mode != "position_velocity" for arm in arms):
            raise RuntimeError("本次会话已离开启动模式，拒绝再次切换")
        self.report.update(
            stage="prepared_before_first_send",
            prepared_at_unix_s=time.time(),
            initial_command=initial.tolist(),
            initial_state=state.tolist(),
        )
        # Persist BEFORE any 0xAD can be transmitted, including a partial failure.
        if self.cfg["follow_mode"] == "high_follow":
            self.marker_path.parent.mkdir(parents=True, exist_ok=True)
            self.marker_path.write_text(
                json.dumps(
                    {
                        "requires_position_mode_recovery": True,
                        "ports": [arm.port for arm in arms],
                        "report": str(self.report_path.resolve()),
                        "prepared_at_unix_s": self.report["prepared_at_unix_s"],
                    },
                    indent=2,
                )
            )
        self._save_report()
        for arm in arms:
            arm.bus.motion_control_mode = self.cfg["follow_mode"]
        self.activated = True

    def sent(self):
        if self.report["stage"] != "first_pair_command_sent":
            self.report.update(stage="first_pair_command_sent", first_pair_sent_at_unix_s=time.time())
            self._save_report()
