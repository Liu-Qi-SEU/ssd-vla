"""Snapshot reported follower limits without changing firmware settings."""

import time


def snapshot(arms):
    for arm in arms:
        sdk = arm.bus.piper
        sdk.SearchAllMotorMaxAngleSpd()
        sdk.SearchAllMotorMaxAccLimit()
        sdk.ArmParamEnquiryAndConfig(param_enquiry=0x02)
    time.sleep(0.2)
    result = {}
    for arm in arms:
        sdk = arm.bus.piper
        speeds = sdk.GetAllMotorAngleLimitMaxSpd()
        accel = sdk.GetAllMotorMaxAccLimit()
        collision = sdk.GetCrashProtectionLevelFeedback()
        status = sdk.GetArmStatus()
        firmware = sdk.GetPiperFirmwareVersion() if hasattr(sdk, "GetPiperFirmwareVersion") else None
        row = {
            "status_code": status.arm_status.arm_status if status.time_stamp > 0 else None,
            "firmware_version": firmware if isinstance(firmware, str) else None,
            "motion_mode_at_snapshot": getattr(arm.bus, "motion_control_mode", "position_velocity"),
            "firmware_speed_percent_command": arm.bus.motion_speed_percent,
            "motor_limits": [],
            "collision_protection_levels": None,
        }
        for i in range(1, 7):
            s, a = speeds.all_motor_angle_limit_max_spd.motor[i], accel.all_motor_max_acc_limit.motor[i]
            row["motor_limits"].append(
                {
                    "joint": i,
                    "max_joint_speed_rad_s": s.max_joint_spd / 1000 if s.motor_num == i else None,
                    "max_joint_acc_rad_s2": a.max_joint_acc / 1000 if a.joint_motor_num == i else None,
                }
            )
        if collision.time_stamp > 0:
            levels = collision.crash_protection_level_feedback
            row["collision_protection_levels"] = [
                getattr(levels, f"joint_{i}_protection_level") for i in range(1, 7)
            ]
        result[arm.id] = row
    return result
