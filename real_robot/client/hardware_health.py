"""Read-only Piper joint driver fault checks for supervised motion."""

import time


MOTOR_FAULT_FLAGS = (
    "voltage_too_low",
    "motor_overheating",
    "driver_overcurrent",
    "driver_overheating",
    "collision_status",
    "driver_error_status",
    "stall_status",
)


def motor_drive_faults(piper):
    message = piper.GetArmLowSpdInfoMsgs()
    age = time.time() - message.time_stamp
    if not 0 <= age <= 0.3:
        raise RuntimeError(f"motor driver feedback stale: {age:.3f}s")
    faults = []
    for index in range(1, 7):
        status = getattr(message, f"motor_{index}").foc_status
        faults.extend(f"joint{index}.{flag}" for flag in MOTOR_FAULT_FLAGS if getattr(status, flag))
    return faults
