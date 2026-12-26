"""Read-only follower readiness explanations. No hardware imports or commands."""

import re

PORTS = ("can_follower1", "can_follower2")
ARM_LABELS = {PORTS[0]: "右臂", PORTS[1]: "左臂"}
CTRL = ("待机", "CAN 控制", "示教", "以太网控制", "无线控制", "遥控", "联动示教", "离线轨迹")
MOVE = ("MOVE_P", "MOVE_J", "MOVE_L", "MOVE_C", "MOVE_M", "MOVE_CPV")
TEACH = ("关闭", "录制中", "录制已结束", "轨迹执行中", "已暂停", "继续执行", "终止执行", "移向起点")
ARM = (
    "正常",
    "急停",
    "无解",
    "奇异点",
    "目标角度超限",
    "关节通信异常",
    "关节制动未释放",
    "碰撞",
    "拖动示教超速",
    "关节状态异常",
    "其他异常",
    "示教录制",
    "示教执行",
    "示教暂停",
    "主控温度过高",
    "泄放电阻温度过高",
)
DRIVER = {
    "voltage_too_low": "电压过低",
    "motor_overheating": "电机过热",
    "driver_overcurrent": "驱动过流",
    "driver_overheating": "驱动过热",
    "driver_error_status": "驱动报错",
    "collision_status": "碰撞报警",
    "stall_status": "堵转",
    "sensor_status": "传感器异常",
    "angle_invalid": "开度反馈超出允许范围",
}
PREFIX = "PIPER_DRIVES_JSON "


def label(names, value):
    return names[value] if 0 <= value < len(names) else f"未知（{value}）"


def ready(state, *, expected_move=1):
    status, joints, gripper, faults = state
    return (
        int(status.ctrl_mode) == 1
        and expected_move in (0, 1)
        and int(status.mode_feed) == expected_move
        and int(status.teach_status) in (0, 2)
        and int(status.arm_status) == 0
        and int(status.err_code) == 0
        and len(joints) == 6
        and all(joints)
        and gripper
        and not faults
    )


def failure(exc):
    """Return only known diagnostic facts to the group site, never paths or raw exceptions."""
    text = str(exc)
    for key, name in (("motor driver", "关节驱动"), ("gripper", "夹爪"), ("arm", "控制器")):
        if text.startswith(key + " feedback stale"):
            match = re.search(r"stale: (-?\d+(?:\.\d+)?)s", text)
            if match and 0 <= float(match[1]) < 3600:
                return f"{name}反馈超时（{match[1]} 秒，要求不超过 0.3 秒）"
            return f"{name}无有效反馈，请检查供电和 CAN 通信"
    if "Another capture/control program" in text or isinstance(exc, BlockingIOError):
        return "采集或控制程序正占用设备，请结束其他控制程序后复查"
    if isinstance(exc, PermissionError):
        return "当前进程无权访问设备或控制锁"
    if isinstance(exc, OSError) or "can" in text.lower():
        return "无法连接 CAN 接口，请核对接口状态、接线与供电"
    return "无法读取完整状态，请在采集机查看检查日志"


def arm_result(port, state):
    status, joints, gripper, faults = state
    mode, move, teach, code, err = (
        int(v)
        for v in (
            status.ctrl_mode,
            status.mode_feed,
            status.teach_status,
            status.arm_status,
            status.err_code,
        )
    )
    problems = []
    if code:
        problems.append(f"控制器报告{label(ARM, code)}（0x{code:02X}）")
    if err:
        decoded = [
            f"J{i + 1} {name}"
            for offset, name in ((0, "通信异常"), (8, "角度超限"))
            for i in range(6)
            if err & (1 << (i + offset))
        ]
        problems.append(f"错误码 0x{err:04X}" + (" · " + "、".join(decoded) if decoded else ""))
    if teach not in (0, 2):
        problems.append("示教状态为" + label(TEACH, teach))
    if mode not in (0, 1):
        problems.append("控制模式为" + label(CTRL, mode) + "，请现场确认控制权")
    if move not in range(len(MOVE)):
        problems.append("运动模式未知")
    if len(joints) != 6 or any(type(x) is not bool for x in joints):
        problems.append("六关节使能反馈不完整")
    for reason in faults:
        axis, _, flag = reason.partition(".")
        name = "夹爪" if axis == "gripper" else axis.replace("joint", "J")
        problems.append(f"{name} {DRIVER.get(flag, '驱动异常')}")
    disabled = [f"J{i}" for i, value in enumerate(joints, 1) if not value]
    return dict(
        arm=ARM_LABELS[port],
        port=port,
        mode=label(CTRL, mode),
        move=label(MOVE, move),
        teach=label(TEACH, teach),
        status=label(ARM, code),
        error=err,
        joints=list(joints),
        disabled=disabled,
        gripper=bool(gripper),
        problems=problems,
        ready=bool(ready(state) and not problems),
    )


def unavailable(port, exc):
    return dict(arm=ARM_LABELS[port], port=port, problems=[failure(exc)], unavailable=True, ready=False)


def switchable_teaching(row):
    """True only for a fault-free, stopped teaching state with every drive enabled."""
    return (
        row.get("mode") == label(CTRL, 2)
        and row.get("teach") in (label(TEACH, 0), label(TEACH, 2))
        and row.get("status") == label(ARM, 0)
        and row.get("error") == 0
        and row.get("joints") == [True] * 6
        and row.get("gripper") is True
        and row.get("disabled") == []
        and row.get("problems") == ["控制模式为示教，请现场确认控制权"]
    )


def report(rows, marker):
    """One available action at most. A fault or missing input always wins over setup."""
    result = dict(arms=rows, recovery=marker, action=None, ok=False)
    if len(rows) != 2 or any(row.get("unavailable") for row in rows):
        result.update(label="检查不完整", hint="先核对供电、CAN 和设备占用情况，再复查从臂。")
    elif any(row.get("problems") and not switchable_teaching(row) for row in rows):
        result.update(label="状态异常", hint="请在现场排查上述异常，排除后复查。暂停使能和模式恢复。")
    elif marker:
        result.update(
            label="待恢复",
            action="recover",
            hint="上次高跟随采集后尚未确认恢复。真机部署前需恢复 CAN / MOVE_J，再核对使能。仅回放无需操作。",
        )
    elif any(row.get("mode") == label(CTRL, 2) for row in rows):
        if all(row.get("ready") or switchable_teaching(row) for row in rows):
            result.update(
                label="待切换模式",
                action="enable",
                hint="从臂处于示教控制，录制已结束但控制权仍在示教模式。现场确认示教指示灯熄灭、录制和回放已停止后，可切换到 CAN / MOVE_J。网页只切换模式，不发送位置目标。",
            )
        else:
            result.update(
                label="状态异常", hint="示教模式之外还存在未就绪状态或设备报警；请查看各臂明细并现场排查。"
            )
    elif not all(row["ready"] for row in rows):
        missing = any(row["disabled"] or not row["gripper"] for row in rows)
        result.update(
            label="待使能" if missing else "待切换模式",
            action="enable",
            hint="驱动未报告故障。部署需要 CAN / MOVE_J，两臂各六个关节和夹爪均须使能。",
        )
    else:
        result.update(label="已就绪", ok=True, hint="双臂模式及使能符合部署要求。检查未发送运动目标。")
    return result
