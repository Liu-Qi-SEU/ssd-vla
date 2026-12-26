"""Piper X flange geometry and drive diagnostics for SDK 0.6.2."""

from contextlib import contextmanager, ExitStack
import fcntl
import json
import logging
import threading
import time

import numpy as np

from feedback import SmoothTarget
from follower_diagnostics import (
    ARM,
    PORTS,
    arm_result,
    label,
    ready,
    report,
    unavailable,
)
from joint_scale import RAW_HIGH, RAW_LOW
from ik import chain
from geometry import rpy_matrix


# AgileX pyAgxArm/api/constants.py, ROBOT_MDH_PRESET["piper_x"].
# The shared chain() takes d and a in mm, alpha and theta in radians.
class PiperX:
    model = "piper_x"
    _d = (123, 0, 0, 0, 0, 35.26)
    _a = (0, 0, 285.03, 273.64, 74.66, 0)
    _alpha = np.deg2rad([0, 90, 0, 0, -90, 90])
    _theta = np.deg2rad([180, 7.78, 162.61, 4.62, 90, 0])


# Both Piper X controllers on the acquisition station reported these ranges.
# Position targets in 0.001 degrees. These are not limits on observations.
X_LOW = np.array([-150000, 0, -170000, -89000, -89000, -170000], dtype=float)
X_HIGH = np.array([150000, 180000, 0, 89000, 89000, 170000], dtype=float)
# Diagnostics also report margins for the original capture range.
LOW = np.maximum(RAW_LOW, X_LOW)
HIGH = np.minimum(RAW_HIGH, X_HIGH)
AXES = ("X_axis", "Y_axis", "Z_axis", "RX_axis", "RY_axis", "RZ_axis")
MOVE_P = 0
MOVE_J = 1
SPEED_PERCENT = 3
# Local constraints in 0.001 degrees. Never change the controller's limits.
# Recovery target only for axes that actually lack clearance.
START_INSET = 500
MIN_CLEARANCE = 100
PLAN_BOUNDS = np.deg2rad(np.stack([LOW + MIN_CLEARANCE, HIGH - MIN_CLEARANCE]) / 1000)


def controlled_indices(active_arm):
    """Indices in hardware order, independent of the model's left-first layout."""
    return {"both": (0, 1), "right": (0,), "left": (1,)}[active_arm]


class CoordinatedTarget(SmoothTarget):
    """Preserve each arm's coordinated joint motion inside the existing limits."""

    def reanchor(self, observed, controlled):
        """Start the next stopped block at measured joints, retaining gripper state."""
        q = np.asarray(observed, float)
        if q.shape != (14,) or not np.isfinite(q).all() or np.any(self.velocity):
            raise ValueError("MOVE_P 仅能在停稳后按有效反馈更新起点")
        delta = (q - self.last).reshape(2, 7)[:, :6]
        if np.max(abs(delta)) > 0.5:
            raise ValueError("MOVE_P 停稳后关节偏离上一块末点，停止重新规划")
        for i in controlled:
            axes = slice(7 * i, 7 * i + 6)
            self.last[axes] = self.filtered[axes] = q[axes]
        return delta.tolist()

    def start_velocity(self, velocity, lower, upper):
        return velocity

    def bounded_velocity(self, requested, lower, upper):
        result = super().bounded_velocity(requested, lower, upper)
        for offset in range(0, len(result), 7):
            axes = slice(offset, offset + 6)
            # Use the same speed scale for all six axes, then advance along
            # the line between previous and desired velocity. Grippers keep
            # the original independent contact and acceleration handling.
            target = requested[axes]
            target = target / max(1.0, np.max(abs(target) / self.rates[axes]))
            v = self.start_velocity(self.velocity[axes], lower[axes], upper[axes])
            change = target - v
            lo, hi = lower[axes], upper[axes]
            # A braking bound may temporarily be stricter than the nominal
            # acceleration bound. SmoothTarget.step resolves that case by
            # applying direct, non-reversing braking after this method returns.
            # Keep conflicted axes out of arm-wide scaling and leave their
            # placeholder velocity for that established braking branch.
            feasible = lo <= hi
            if not np.any(feasible):
                continue
            falling = change < 0
            start = np.where(falling, hi, lo) - v
            stop = np.where(falling, lo, hi) - v
            moving = (abs(change) > 1e-12) & feasible
            if np.any(feasible & ~moving & ((v < lo - 1e-10) | (v > hi + 1e-10))):
                raise ValueError("MOVE_P 实测跟随不足，无法协调限速")
            scale = 0.0
            if np.any(moving):
                first = np.max(start[moving] / change[moving], initial=0.0)
                last = np.min(stop[moving] / change[moving], initial=1.0)
                if last < first - 1e-10:
                    raise ValueError("MOVE_P 无法在加速度限制内协调限速")
                scale = float(np.clip(last, 0.0, 1.0))
            candidate = v + scale * change
            arm_result = result[axes].copy()
            arm_result[feasible] = np.clip(candidate[feasible], lo[feasible], hi[feasible])
            result[axes] = arm_result
        return result


def limit_issues(raw, minimum=0, *, x_only=False):
    """Use unclipped SDK values, in thousandths of a degree."""
    raw = np.asarray(raw, float)
    if raw.shape != (6,) or not np.isfinite(raw).all():
        raise ValueError("Piper X 关节数据无效")
    low, high = (X_LOW, X_HIGH) if x_only else (LOW, HIGH)
    gaps = np.minimum(raw - low, high - raw)
    issues = []
    for j in np.flatnonzero(gaps < minimum - 1e-6):
        upper = high[j] - raw[j] < raw[j] - low[j]
        bound = f"上限 {high[j] / 1000:g}°" if upper else f"下限 {low[j] / 1000:g}°"
        source = "采集标定" if not x_only and j in (4, 5) else "Piper X 目标"
        detail = (
            f"{source}范围外，超出{bound}（偏差 {-gaps[j] / 1000:.3f}°）"
            if gaps[j] < 0
            else f"距{source}{bound}仅 {gaps[j] / 1000:.3f}°，MOVE_P 软件余量要求 {minimum / 1000:g}°"
        )
        issues.append(f"J{j + 1} 实测 {raw[j] / 1000:+.3f}°，{detail}")
    return issues


def checked_joints(raw):
    raw = np.asarray(raw, float)
    issues = limit_issues(raw)
    if issues:
        raise ValueError("Piper X 关节超出采集与硬件共同范围，" + "，".join(issues))
    return measured_joints(raw)


def measured_joints(raw):
    """Convert encoder feedback without treating the measured angle as a target."""
    raw = np.asarray(raw, float)
    if raw.shape != (6,) or not np.isfinite(raw).all():
        raise ValueError("Piper X 关节反馈无效")
    return np.deg2rad(raw / 1000)


def joint_raw(q):
    q = np.asarray(q, float)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise ValueError("无效的双臂命令")
    return (q.reshape(2, 7)[:, :6] + 100) / 200 * (RAW_HIGH - RAW_LOW) + RAW_LOW


def margin(raw):
    return np.minimum(raw - LOW, HIGH - raw)


def flange_from_radians(q):
    p, z, r = chain(PiperX, q)
    # A small Cartesian command may still yield a large joint change near
    # singularities. Check the physical Jacobian (100 mm rotation scale).
    jac = np.vstack([np.cross(z, p[-1] - p[1:]).T, 0.1 * z.T])
    if np.linalg.svd(jac, compute_uv=False)[-1] < 0.002:
        raise ValueError("Piper X 雅可比矩阵接近奇异，暂停 MOVE_P")
    h = np.hypot(r[0, 0], r[1, 0])
    if h < 0.01:
        raise ValueError("Piper X 欧拉角接近俯仰奇异位置")
    rpy = np.arctan2([r[2, 1], -r[2, 0], r[1, 0]], [r[2, 2], h, r[0, 0]])
    return np.r_[p[-1] * 1000, np.rad2deg(rpy)]


def pose_gap(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (6,) or b.shape != (6,) or not np.isfinite([a, b]).all():
        raise ValueError("无效末端反馈")
    rot = rpy_matrix(np.deg2rad(a[3:])) @ rpy_matrix(np.deg2rad(b[3:])).T
    angle = np.arccos(np.clip((np.trace(rot) - 1) / 2, -1, 1))
    return float(np.linalg.norm(a[:3] - b[:3])), float(angle)


def snapshot(sdk, port, fk=None, *, diagnostic=False):
    """Check fresh, unclipped feedback against the actual arm geometry."""
    if sdk.GetCanName() != port:
        raise RuntimeError(f"{port} 与 SDK 端口不匹配")
    joints = sdk.GetArmJointMsgs()
    raw = [getattr(joints.joint_state, f"joint_{i}") for i in range(1, 7)]
    js = joints.time_stamp
    pose = sdk.GetArmEndPoseMsgs()
    actual = np.array([getattr(pose.end_pose, k) for k in AXES], float) / 1000
    ps = pose.time_stamp
    msg = sdk.GetArmStatus()
    status = msg.arm_status
    now = time.time()
    # SDK 0.6.2 reports zero Hz if any of the three CAN frame pairs is missing.
    if not (joints.Hz > 0 and pose.Hz > 0):
        raise RuntimeError(f"{port} 关节或法兰分帧反馈不完整")
    if not all(0 <= now - stamp <= 0.1 for stamp in (js, ps, msg.time_stamp)):
        raise RuntimeError(f"{port} 关节、末端或状态反馈过期")
    if abs(js - ps) > 0.03:
        raise RuntimeError(f"{port} 关节和末端反馈不同步")
    if int(status.arm_status) or int(status.err_code):
        raise RuntimeError(
            f"{port} 控制器{label(ARM, int(status.arm_status))}"
            f"（arm_status={int(status.arm_status):#04x}，err_code={int(status.err_code):#06x}）"
        )
    if int(status.motion_status) not in (0, 1):
        raise RuntimeError(f"{port} 运动状态无效")
    if not np.isfinite(raw).all() or not np.isfinite(actual).all():
        raise RuntimeError(f"{port} 关节或末端反馈无效")
    # A read-only FK comparison must use the actual encoder angle, even
    # when that angle would not be a legal position command.
    q = measured_joints(raw) if diagnostic else checked_joints(raw)
    expected = flange_from_radians(q)
    mm, rad = pose_gap(expected, actual)
    if mm > 1 or rad > 0.01:
        raise RuntimeError(f"{port} 未通过 Piper X 法兰核对 {mm:.3f} mm / {rad:.5f} rad")
    row = dict(
        port=port,
        joint_raw=raw,
        flange_mm_deg=actual.tolist(),
        fk_mm_deg=expected.tolist(),
        gap_mm_rad=[mm, rad],
        joint_stamp=js,
        pose_stamp=ps,
        status_stamp=msg.time_stamp,
        move=int(status.mode_feed),
        ctrl=int(status.ctrl_mode),
        motion=int(status.motion_status),
    )
    if fk is not None:
        row["training_fk_gap_mm_rad"] = pose_gap(fk.CalFK(q)[-1], actual)
    return row


def compare_pair(arms, state, fk=None):
    if len(arms) != 2 or [a.id for a in arms] != ["follower1", "follower2"]:
        raise RuntimeError("从臂顺序错误，须为右臂、左臂")
    if np.shape(state) != (14,) or not np.isfinite(state).all():
        raise ValueError("实测双臂状态无效")
    measured = getattr(fk, "extrapolate_joint_feedback", False) is True
    rows = [snapshot(a.bus.piper, port, fk, diagnostic=measured) for a, port in zip(arms, PORTS)]
    for row, q in zip(rows, np.asarray(state).reshape(2, 7)):
        norm = (np.array(row["joint_raw"]) - RAW_LOW) * 200 / (RAW_HIGH - RAW_LOW) - 100
        if np.max(abs(norm - q[:6])) > 0.5:
            raise RuntimeError(f"{row['port']} 关节反馈与采样姿态不一致")
    return rows


@contextmanager
def passive_pair(base, *, shared=False):
    """Standalone readers may share the lock. Deployment always needs exclusivity."""
    from piper_sdk import C_PiperInterface_V2

    cfg = json.loads((base / "config.json").read_text())
    if tuple(p["follower"] for p in cfg["pairs"]) != tuple(PORTS):
        raise ValueError("配置文件中的从臂顺序不符")
    (base / "tmp").mkdir(exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((base / "tmp/deploy.lock").open("a"))
        kind = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(lock, kind | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(
                "设备锁正被占用。请先核对现场运行的程序。若已完成角度监测，在 --watch-joints 窗口按 Ctrl+C 退出。"
            ) from exc
        devices = []
        for port in PORTS:
            sdk = C_PiperInterface_V2(port)
            sdk.ConnectPort(piper_init=False)
            stack.callback(sdk.DisconnectPort)
            devices.append(sdk)
        time.sleep(0.5)
        yield devices


def drive_status(
    devices, marker, controlled=(0, 1), *, allow_move_p=False, require_arrival=True, flange_feedback=False
):
    """Collect both sides' faults even when the first one is out of range."""
    from feedback import read_status

    rows = []
    entry_mode = MOVE_J
    for i, (port, sdk) in enumerate(zip(PORTS, devices, strict=True)):
        try:
            if sdk.GetCanName() != port:
                raise RuntimeError("CAN 接口顺序不符")
            state = read_status(sdk)
            row = arm_result(port, state)
            # Only a matched pair may start another dual-arm MOVE_P trial.
            # Reassert the speed and measured hold before the first new target.
            if allow_move_p and controlled == (0, 1):
                if i == 0 and int(state[0].mode_feed) == MOVE_P:
                    entry_mode = MOVE_P
                if int(state[0].mode_feed) != entry_mode:
                    row["problems"].append("两臂运动模式不一致，请先核对控制权")
                row["ready"] = ready(state, expected_move=entry_mode)
            motion = int(state[0].motion_status)
            row["motion"] = motion
            if motion not in (0, 1):
                row["problems"].append("控制器到位状态无效")
            elif require_arrival and motion and int(state[0].ctrl_mode) == 1:
                row["problems"].append("控制器尚未确认到位")
        except Exception as exc:
            rows.append(unavailable(port, exc))
            continue
        try:
            msg = sdk.GetArmJointMsgs()
            if not (msg.Hz > 0 and 0 <= time.time() - msg.time_stamp <= 0.1):
                raise RuntimeError("关节反馈过期或分帧不完整")
            raw = [getattr(msg.joint_state, f"joint_{j}") for j in range(1, 7)]
            row["position_notes"] = limit_issues(
                raw,
                MIN_CLEARANCE if i in controlled and not flange_feedback else 0,
                x_only=flange_feedback,
            )
            row["feedback_ok"] = (
                not int(state[0].arm_status)
                and not int(state[0].err_code)
                and not state[3]
                and motion in (0, 1)
            )
            row["joint_raw"] = raw
            row["joint_stamp"] = msg.time_stamp
            gaps = np.minimum(raw - X_LOW, X_HIGH - raw) if flange_feedback else margin(np.asarray(raw))
            row["margin_deg"] = (gaps / 1000).tolist()
        except Exception as exc:
            row["problems"].append(f"原始关节角读取失败（{exc}）")
        row["ready"] = row["ready"] and not row["problems"]
        rows.append(row)
    status = report(rows, marker.exists())
    status["entry_mode"] = entry_mode
    if not status["ok"] and not status["recovery"] and all(row.get("feedback_ok") for row in rows):
        status.update(
            label="尚未具备控制条件",
            hint="部署前核对 CAN 控制权、MOVE_J 和使能。"
            + ("本操作也要求到位。" if require_arrival else ""),
        )
    status["move_p_start_ok"] = status["ok"] and not any(row.get("position_notes") for row in rows)
    return status


class SendErrors(logging.Handler):
    # SDK 0.6.2 returns None even on a failed CAN write and logs the error.
    def __init__(self):
        super().__init__(logging.ERROR)
        self.error = None
        self.owner = threading.get_ident()

    def emit(self, record):
        self.error = record.getMessage()
        # Abort the SDK's three-frame write immediately. Background receive
        # threads only latch failures for the next check on the control thread.
        if threading.get_ident() == self.owner:
            self.check()

    def check(self):
        if self.error:
            raise RuntimeError(f"Piper SDK 通信异常，停止下发 {self.error}")
