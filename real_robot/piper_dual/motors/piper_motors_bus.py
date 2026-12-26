import logging
import time
from typing import Any

from piper_sdk import C_PiperInterface_V2

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.motors_bus import MotorsBusBase

from .port_handler import PortHandler
from .tables import (
    INITIALIZE_POSITION,
    MODEL_RESOLUTION_TABLE,
    REST_POSITION,
)

logger = logging.getLogger(__name__)


class PiperMotorsBus(MotorsBusBase):
    apply_drive_mode = False

    def __init__(
        self,
        id: str,
        port: str,
        motors: dict[str, Motor],
        calibration: dict[str, MotorCalibration] | None = None,
    ):
        super().__init__(port, motors, calibration)

        self.port_handler = PortHandler()
        self.id = id
        self._is_connected = False
        self.motion_speed_percent = 30
        # Keep startup parking and other callers in their existing mode. Capture
        # may select high_follow only after its explicit first alignment.
        self.motion_control_mode = "position_velocity"
        self.piper = C_PiperInterface_V2(port)
        logger.info(f"{id} : {port} is selected.")

    # ---- MotorsBusBase abstract implementations ----

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def connect(self, handshake: bool = True, *, piper_init=True) -> None:
        self.port_handler.setupPort(self.piper)
        if not self.port_handler.openPort(piper_init=piper_init):
            raise ConnectionError(f"Failed to open port for {self.id}")
        self._is_connected = True
        # 等待 SDK 后台线程收到首批 CAN 反馈帧，否则随后读到的状态是陈旧值
        time.sleep(0.5)

    def disconnect(self, disable_torque: bool = True) -> None:
        if disable_torque:
            # 归位到安全停靠位（REST_POSITION），确认到位后才允许断电；
            # 断电前提示人工扶臂确认，防止坠落
            if self.parking(REST_POSITION):
                try:
                    input(
                        f">>> [{self.id}] 臂已回到初始位。请用手扶住机械臂，然后按 Enter 断电卸力 "
                        f"(按 Ctrl+C 则保持力矩)..."
                    )
                except KeyboardInterrupt:
                    print()
                    logger.warning(f"{self.id} torque left ON at user request.")
                else:
                    self.piper.DisablePiper()
            else:
                logger.warning(f"{self.id} NOT disabling torque: arm is not parked.")
        self.port_handler.closePort()
        self._is_connected = False

    def read(self, data_name: str, motor: str) -> int | float:
        pos = self.get_action()
        return pos.get(motor, 0)

    def write(self, data_name: str, motor: str, value: int | float) -> None:
        current = self.get_action()
        current[motor] = value
        self.set_action(current, is_conv=True)

    def sync_read(self, data_name: str, motors: str | list[str] | None = None) -> dict[str, int | float]:
        pos = self.get_action()
        if motors is None:
            return pos
        if isinstance(motors, str):
            motors = [motors]
        return {m: pos[m] for m in motors if m in pos}

    def sync_write(self, data_name: str, values: dict[str, int | float]) -> None:
        self.set_action(values, is_conv=True)

    def enable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        retry = 100  # 10 seconds max
        while not self.piper.EnablePiper() and retry:
            retry -= 1
            time.sleep(0.1)
        logger.info(f"{self.piper.GetArmEnableStatus()}")
        if not retry:
            logger.warning(f"{self.id} enable_torque timed out, continuing anyway")
        else:
            logger.info(f"{self.id} torque on.")

    def disable_torque(self, motors: str | list[str] | None = None, num_retry: int = 0) -> None:
        self.piper.DisablePiper()

    def read_calibration(self) -> dict[str, MotorCalibration]:
        return self.calibration

    def write_calibration(self, calibration_dict: dict[str, MotorCalibration], cache: bool = True) -> None:
        self.calibration = calibration_dict

    # ---- Piper-specific methods ----

    @property
    def is_calibrated(self) -> bool:
        return True

    def clear_gripper(self):
        self.piper.GripperCtrl(0, 1000, 0x03, 0)

    def parking(
        self, target: dict[str, float] | None = None, timeout_s: float = 15.0, tol: float = 3.0
    ) -> bool:
        """命令臂回到指定位姿并等到实际到位（按关节位置判断）。

        不依赖 motion_status 语义，直接比较当前位置与目标位置。
        target 缺省为 INITIALIZE_POSITION（工作起始位）。
        返回 True 表示到位；超时返回 False（调用方不应在这种情况下断电）。
        """
        if target is None:
            target = INITIALIZE_POSITION
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            self.set_action(target, True)
            time.sleep(0.1)
            pos = self.get_action()  # 当前关节位置（归一化单位，与 target 一致）
            if all(abs(pos[m] - target[m]) <= tol for m in target):
                return True
        logger.warning(f"{self.id} parking timed out, arm may NOT be at target position!")
        return False

    def set_slave(self):
        self.piper.MasterSlaveConfig(0xFC, 0, 0, 0)

    def set_master(self):
        self.piper.MasterSlaveConfig(0xFA, 0, 0, 0)

    def get_action(self, *, extrapolate_joints: bool = False) -> dict[str, Any]:
        msg_joint = self.piper.GetArmJointMsgs()
        msg_gripr = self.piper.GetArmGripperMsgs()
        rlt = {
            "joint1": float(msg_joint.joint_state.joint_1),
            "joint2": float(msg_joint.joint_state.joint_2),
            "joint3": float(msg_joint.joint_state.joint_3),
            "joint4": float(msg_joint.joint_state.joint_4),
            "joint5": float(msg_joint.joint_state.joint_5),
            "joint6": float(msg_joint.joint_state.joint_6),
            "gripper": float(msg_gripr.gripper_state.grippers_angle),
        }
        return self._normalize(rlt, extrapolate_joints=extrapolate_joints)

    def get_control(self) -> dict[str, Any]:
        msg_joint = self.piper.GetArmJointCtrl()
        msg_gripr = self.piper.GetArmGripperCtrl()
        rlt = {
            "joint1": float(msg_joint.joint_ctrl.joint_1),
            "joint2": float(msg_joint.joint_ctrl.joint_2),
            "joint3": float(msg_joint.joint_ctrl.joint_3),
            "joint4": float(msg_joint.joint_ctrl.joint_4),
            "joint5": float(msg_joint.joint_ctrl.joint_5),
            "joint6": float(msg_joint.joint_ctrl.joint_6),
            "gripper": float(msg_gripr.gripper_ctrl.grippers_angle),
        }
        return self._normalize(rlt)

    def set_action(self, action: dict[str, Any], is_conv: bool = True) -> dict[str, Any]:
        if is_conv:
            action_denormalized = self._unnormalize(action)
        else:
            action_denormalized = action

        ratio = self.motion_speed_percent
        if isinstance(ratio, bool) or not isinstance(ratio, int) or not 1 <= ratio <= 100:
            raise ValueError("motion_speed_percent must be an integer in [1, 100]")
        mode = self.motion_control_mode
        if mode not in ("position_velocity", "high_follow"):
            raise ValueError("Unknown motion_control_mode")
        # Official MOVE J high-follow uses 0xAD + JointCtrl, not MOVE M or
        # per-motor JointMitCtrl. The speed percentage is ignored in this mode.
        self.piper.ModeCtrl(
            0x01, 0x01, 100 if mode == "high_follow" else ratio, 0xAD if mode == "high_follow" else 0x00
        )
        self.piper.JointCtrl(
            int(action_denormalized["joint1"]),
            int(action_denormalized["joint2"]),
            int(action_denormalized["joint3"]),
            int(action_denormalized["joint4"]),
            int(action_denormalized["joint5"]),
            int(action_denormalized["joint6"]),
        )
        self.piper.GripperCtrl(abs(int(action_denormalized["gripper"])), 1000, 0x03, 0)
        return self.get_control()

    # ---- Normalization ----

    def _normalize(
        self, ids_values: dict[str, int], *, extrapolate_joints: bool = False
    ) -> dict[str, float]:
        if not self.calibration:
            raise RuntimeError(f"{self} has no calibration registered.")

        normalized_values = {}
        for motor, val in ids_values.items():
            min_ = self.calibration[motor].range_min
            max_ = self.calibration[motor].range_max
            drive_mode = self.apply_drive_mode and self.calibration[motor].drive_mode
            if max_ == min_:
                raise ValueError(f"Invalid calibration for motor '{motor}': min and max are equal.")

            bounded_val = (
                val
                if extrapolate_joints and self.motors[motor].norm_mode is MotorNormMode.RANGE_M100_100
                else min(max_, max(min_, val))
            )
            if self.motors[motor].norm_mode is MotorNormMode.RANGE_M100_100:
                norm = (((bounded_val - min_) / (max_ - min_)) * 200) - 100
                normalized_values[motor] = -norm if drive_mode else norm
            elif self.motors[motor].norm_mode is MotorNormMode.RANGE_0_100:
                norm = ((bounded_val - min_) / (max_ - min_)) * 100
                normalized_values[motor] = 100 - norm if drive_mode else norm
            elif self.motors[motor].norm_mode is MotorNormMode.DEGREES:
                mid = (min_ + max_) / 2
                max_res = MODEL_RESOLUTION_TABLE[self.motors[motor].model] - 1
                normalized_values[motor] = (val - mid) * 360 / max_res
            else:
                raise NotImplementedError

        return normalized_values

    def _unnormalize(self, ids_values: dict[str, float]) -> dict[str, int]:
        if not self.calibration:
            raise RuntimeError(f"{self} has no calibration registered.")

        unnormalized_values = {}
        for motor, val in ids_values.items():
            min_ = self.calibration[motor].range_min
            max_ = self.calibration[motor].range_max
            drive_mode = self.apply_drive_mode and self.calibration[motor].drive_mode
            if max_ == min_:
                raise ValueError(f"Invalid calibration for motor '{motor}': min and max are equal.")

            if self.motors[motor].norm_mode is MotorNormMode.RANGE_M100_100:
                val = -val if drive_mode else val
                bounded_val = min(100.0, max(-100.0, val))
                unnormalized_values[motor] = int(((bounded_val + 100) / 200) * (max_ - min_) + min_)
            elif self.motors[motor].norm_mode is MotorNormMode.RANGE_0_100:
                val = 100 - val if drive_mode else val
                bounded_val = min(100.0, max(0.0, val))
                unnormalized_values[motor] = int((bounded_val / 100) * (max_ - min_) + min_)
            elif self.motors[motor].norm_mode is MotorNormMode.DEGREES:
                mid = (min_ + max_) / 2
                max_res = MODEL_RESOLUTION_TABLE[self.motors[motor].model] - 1
                unnormalized_values[motor] = int((val * max_res / 360) + mid)
            else:
                raise NotImplementedError

        return unnormalized_values
