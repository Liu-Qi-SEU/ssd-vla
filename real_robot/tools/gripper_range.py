"""Follower gripper travel chosen for new captures and confirmed by device query."""

import time


CAPTURE_FOLLOWER_RANGE_RAW = 100000
LEGACY_FOLLOWER_RANGE_RAW = 68000


def device_limit_raw(piper, port):
    """Query firmware's gripper travel limit; send no motion or setting command."""
    sent = time.time()
    piper.ArmParamEnquiryAndConfig(param_enquiry=0x04)
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        msg = piper.GetGripperTeachingPendantParamFeedback()
        if msg.time_stamp >= sent - 0.1:
            maximum_mm = int(msg.arm_gripper_teaching_param_feedback.max_range_config)
            if maximum_mm not in (70, 100):
                raise RuntimeError(f"{port}: 设备报告的夹爪最大行程无效：{maximum_mm} mm")
            return maximum_mm * 1000
        time.sleep(0.05)
    raise RuntimeError(f"{port}: 未收到新的夹爪行程参数反馈")
