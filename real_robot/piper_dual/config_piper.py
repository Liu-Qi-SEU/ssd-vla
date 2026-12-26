from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("piper_follower")
@dataclass(kw_only=True)
class PiperFollowerConfig(RobotConfig):
    # Port to connect to the arm
    port: str

    disable_torque_on_disconnect: bool = True

    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # `max_relative_target` limits the magnitude of the relative positional target vector for safety purposes.
    # Set this to a positive scalar to have the same value for all motors, or a dictionary that maps motor
    # names to the max_relative_target value for that motor.
    max_relative_target: float | dict[str, float] | None = None

    # MOVE J position-velocity mode speed percentage, independent of loop Hz.
    motion_speed_percent: int = 30

    # Existing pi0.5 checkpoints use 68000. New collection explicitly selects 100000.
    gripper_range_raw: int = 68000

    @property
    def type(self) -> str:
        return self.get_choice_name(self.__class__)
