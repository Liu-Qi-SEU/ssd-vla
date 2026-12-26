"""Supervised dual Piper X station. Preview by default, never replay commands."""

import argparse
import copy
from concurrent.futures import Future
from threading import Thread
from contextlib import ExitStack
from datetime import datetime
import json
import select
import sys
import time
import traceback

import numpy as np
from common import BASE, NAMES
from feedback import feedback, check_other_controllers
from transport import SPEC, live_reader, evaluate, request
from ik import ArmPlanError, plan
from manifest import TASKS, task_id
import motion
import piper_x as px
import flange_limits

ACTION_HZ = 15
JOINT_FOLLOW_LIMIT = 1.5
RGB_CHANGE_LIMIT = 25.0
MARKER = BASE / "state/high_follow_recovery.json"
ACCEPTANCE_SAMPLES = 3


def inspect_prediction(q, result, workspace, horizon, controller, grippers, *, retry_residual=False):
    """Solve for the trained flange frame and preview bounded MOVE_J ticks."""
    issues = result["issues"] = []
    result.update(control="joint", planned_points=horizon, active_arm="both")
    controlled = (0, 1)
    path = None
    try:
        path, err = plan(
            motion.Flange,
            q,
            result,
            horizon=horizon,
            continuous_wrist=False,
            bounds=motion.Flange.target_bounds_rad,
            controlled=controlled,
            prefer_short=False,
            adaptive=False,
        )
        result.update(ik_error_mm_rad=err, joint_targets=path.tolist())
        workspace.check(q)
        prev = q
        preview = copy.deepcopy(controller)
        result["preview_commands"] = []
        for tick in range(round(len(path) * 27 / ACTION_HZ)):
            index = min(int(tick * ACTION_HZ / 27), len(path) - 1)
            cmd = preview.step(path[index], prev, 1 / 27, grippers)
            motion.check_targets(cmd, controlled)
            workspace.segment(prev, cmd)
            result["preview_commands"].append(cmd.tolist())
            prev = cmd.copy()
            for k in preview.contact_command:
                prev[k] = q[k]
    except ValueError as exc:
        if isinstance(exc, ArmPlanError):
            result["ik_failure"] = dict(arm=exc.arm, attempts=exc.attempts)
        # A numerical miss only invalidates this unsent prediction. Keep
        # singularity, step, joint-limit and contract errors terminal.
        if (
            retry_residual
            and isinstance(exc, ArmPlanError)
            and exc.attempts
            and all("position_mm" in t and "rotation_rad" in t for t in exc.attempts)
        ):
            result.setdefault("refresh_reasons", []).append(str(exc))
        else:
            issues.append(str(exc))
    return path


def show_preview(q, result, controlled, fk):
    """Display the planned MOVE_J endpoint, in hardware order, without sending."""
    commands = result.get("preview_commands")
    if not commands or result.get("issues") or result.get("refresh_reasons"):
        return
    start = np.asarray(q, float)
    end = np.asarray(commands[-1], float)
    before, after = px.joint_raw(start), px.joint_raw(end)
    summary = {}
    for i in controlled:
        first = np.asarray(fk.CalFK(px.measured_joints(before[i]))[-1])[:3]
        last = np.asarray(fk.CalFK(px.measured_joints(after[i]))[-1])[:3]
        delta = last - first
        k = 7 * i + 6
        grip = [round(float(v[k]), 3) for v in (start, end)]
        entry = dict(
            delta_xyz_mm=delta.round(3).tolist(),
            displacement_mm=round(float(np.linalg.norm(delta)), 3),
            gripper_start_end_mm=grip,
        )
        summary[f"follower{i + 1}"] = entry
        print(
            f"{'右' if i == 0 else '左'}臂计划（未下发）：{len(commands)} 个控制周期，"
            f"本臂基座系法兰 ΔXYZ {entry['delta_xyz_mm']} mm，"
            f"净位移 {entry['displacement_mm']} mm，夹爪 {grip[0]} → {grip[1]} mm。"
        )
    result["planned_motion"] = summary


def ik_summary(result):
    if "ik_error_mm_rad" not in result:
        return "逆解未完成，无法计算整段最大误差"
    mm, rad = result["ik_error_mm_rad"]
    summary = f"逆解最大误差 {mm:.4f} mm / {rad:.5f} rad"
    if result.get("control") == "joint" and "planned_points" in result:
        summary = f"MOVE_J 规划 {result['planned_points']}/25 点，{summary}"
        if result.get("ik_segments"):
            summary += "，分段逆解 " + "、".join(
                f"{arm} 第 {','.join(points)} 点" for arm, points in result["ik_segments"].items()
            )
        elif result.get("first_ik_segments"):
            summary += "，首点分段逆解 " + str(result["first_ik_segments"])
        if result.get("prefix_replans"):
            summary += "；缩短原因：" + result["prefix_replans"][-1]["reason"]
    return summary


def check_programs():
    if MARKER.exists():
        raise RuntimeError("请先完成高跟随恢复")
    check_other_controllers()


def drive_lines(status):
    for arm in status["arms"]:
        if "joint_raw" in arm:
            angles = " ".join(f"{v / 1000:+8.3f}" for v in arm["joint_raw"])
            arrival = {0: "到位", 1: "未到位"}.get(arm["motion"], "到位状态未知")
            yield (
                f"{arm['arm']} {angles}   {arm['mode']} / {arm['move']}，"
                f"示教{arm['teach']}，控制器{arm['status']}，{arrival}"
            )
        else:
            yield f"{arm['arm']} 无有效原始关节反馈"


def preflight_joint(log, *, continuous=False, enforce_joint_position_range=True):
    """Inspect both drives without changing their mode or sending a target."""
    with px.passive_pair(BASE, shared=True) as devices:
        opts = {"flange_feedback": True} if not enforce_joint_position_range else {}
        status = px.drive_status(devices, MARKER, require_arrival=not continuous, **opts)
        if (
            opts
            and not continuous
            and not status["ok"]
            and [issue for row in status["arms"] for issue in row["problems"]]
            in (["控制器尚未确认到位"], ["控制器尚未确认到位"] * 2)
        ):
            # Require fresh, stationary encoders throughout the arrival recheck.
            first = status["arms"]
            stamps = [row["joint_stamp"] for row in first]
            log["arrival_recheck"] = [status]
            for _ in range(6):
                time.sleep(0.05)
                status = px.drive_status(devices, MARKER, require_arrival=False, **opts)
                log["arrival_recheck"].append(status)
                if not status["ok"]:
                    break
                for i, row in enumerate(status["arms"]):
                    if row["joint_stamp"] <= stamps[i]:
                        raise RuntimeError(f"{row['arm']}关节反馈未更新")
                    stamps[i] = row["joint_stamp"]
                    delta = abs(np.subtract(row["joint_raw"], first[i]["joint_raw"]))
                    tolerance = np.full(6, 100)
                    if i == 1 and max(abs(row["joint_raw"][4]), abs(first[i]["joint_raw"][4])) <= 357:
                        tolerance[4] = 357
                    if np.any(delta > tolerance):
                        axis = int(np.argmax(delta - tolerance))
                        raise RuntimeError(f"{row['arm']}到位复核期间 J{axis + 1} 仍在变化")
            if status["ok"]:
                print("到位标志异常，已连续复核双臂编码器 0.3 秒，姿态稳定。")
    log["drive_check"] = status
    print("原始关节角 (°) 按 J1–J6 排列", *drive_lines(status), sep="\n")
    issues = []
    for arm in status["arms"]:
        issues.extend(f"{arm['arm']}：{s}" for s in arm["problems"])
        if arm.get("move") != "MOVE_J":
            issues.append(f"{arm['arm']} 当前为 {arm.get('move', '未知')}，本入口要求 MOVE_J")
        if "joint_raw" in arm and enforce_joint_position_range:
            notes = px.limit_issues(arm["joint_raw"], 0)
            if notes:
                issues.extend(f"{arm['arm']} {note}" for note in notes)
    if issues or not status["ok"]:
        raise RuntimeError("；".join(issues or [status["hint"]]))


class Finish(Exception):
    pass


class DelayedFrame(RuntimeError):
    """Only raised before a mode request, target, or controller update."""


def poll():
    if select.select([sys.stdin], [], [], 0)[0]:
        raw = sys.stdin.readline()
        if not raw:
            raise Finish("stopped")
        key = raw.strip().lower()
        outcomes = {"s": "success", "f": "failure", "q": "stopped"}
        if key in outcomes:
            raise Finish(outcomes[key])
        if key:
            print("按 q 停止、s 成功、f 失败，再回车。", flush=True)


def feedback_changes(before, after, flange):
    changes = np.abs(np.subtract(before, after))
    # Same near-zero left wrist jitter allowance as the return procedure.
    if flange and max(abs(before[11]), abs(after[11])) <= 0.55 and changes[11] <= 0.55:
        changes[11] = 0
    return changes


def recheck(
    sample, latest, result, *, joint_anchor=None, controller=None, rgb_change_gate=True, flange=False
):
    """Check observation freshness; optionally gate on local RGB changes."""
    before, after = sample[3], latest[3]
    joints = np.asarray([before["joints"], after["joints"]], dtype=float)
    if joints.shape != (2, 14) or not np.isfinite(joints).all():
        raise ValueError("推理前后双臂反馈无效")
    changes = feedback_changes(*joints, flange)
    if flange and changes[11] == 0 and joints[0, 11] != joints[1, 11]:
        result["left_j5_jitter_deg"] = (joints[:, 11] * 0.65).tolist()
    refresh = result.setdefault("refresh_reasons", [])
    gap = float(np.max(changes))
    result["joint_change"] = gap
    result["changed_axes"] = {}
    if gap > 0.5:
        details = []
        raw = np.array([px.joint_raw(q) for q in joints]) / 1000
        for i in np.flatnonzero(changes > 0.5):
            side, j = divmod(int(i), 7)
            arm = ("右臂", "左臂")[side]
            row = dict(before=float(joints[0, i]), after=float(joints[1, i]), delta=float(changes[i]))
            if j < 6:
                a, b = raw[:, side, j]
                row["before_after_deg"] = [float(a), float(b)]
                detail = f"{arm} J{j + 1} {a:+.3f}° → {b:+.3f}°"
            else:
                detail = f"{arm}夹爪 {joints[0, i]:.3f} → {joints[1, i]:.3f}"
            result["changed_axes"][NAMES[i]] = row
            details.append(f"{detail}（差 {changes[i]:.4f}）")
        moving_grips = [k for k in (6, 13) if changes[k] > 0.5]
        if joint_anchor is None:
            result["issues"].append(
                "推理期间反馈变化：" + "，".join(details) + "，允许差值 0.5 个归一化单位"
            )
        elif moving_grips:
            # An unloaded gripper catching up with its command can make the
            # input stale. Never rebaseline a slipping or out-of-track grip.
            tracking = controller is not None and all(
                k not in controller.contact_command
                and k not in controller.contact_releasing
                and np.all((0 <= joints[:, k]) & (joints[:, k] <= 100))
                and np.max(abs(joints[:, k] - joint_anchor[k])) <= controller.relative[k]
                and abs(joints[1, k] - joint_anchor[k]) < abs(joints[0, k] - joint_anchor[k])
                for k in moving_grips
            )
            (refresh if tracking else result["issues"]).append(
                "推理期间夹爪开度变化：" + "，".join(details)
            )
    if joint_anchor is not None:
        # Samples can differ while each correctly follows the last sent
        # command. Do not infer a tracking failure from their span.
        follow = [joint_follow_gap(state, joint_anchor) for state in joints]
        result["joint_follow_gap_at_recheck"] = follow
        if max(follow) > JOINT_FOLLOW_LIMIT:
            result["issues"].append(f"推理前后关节跟随偏差 {max(follow):.3f}，上限 {JOINT_FOLLOW_LIMIT:g}")
    scores, regions = {}, {}
    result["rgb_recheck"] = {k: v for k, v in after.items() if k.startswith("rgb_")}
    for cam in SPEC["cameras"]:
        a, b = sample[0][cam], latest[0][cam]
        # 32x32 tiles retain local changes which whole-image averages hide.
        diff = np.abs(a.astype(np.int16) - b)
        tiles = diff.reshape(15, 32, 20, 32, 3).mean(axis=(1, 3, 4))
        score = float(tiles.max())
        scores[cam] = round(score, 2)
        if score > RGB_CHANGE_LIMIT:
            y, x = np.unravel_index(tiles.argmax(), tiles.shape)
            regions[cam] = dict(
                x=int(x) * 32,
                y=int(y) * 32,
                size=32,
                count=int(np.count_nonzero(tiles > RGB_CHANGE_LIMIT)),
            )
            if rgb_change_gate:
                refresh.append(
                    f"{cam} 推理期间画面变化：最大区块差 {score:.2f} > {RGB_CHANGE_LIMIT:g}，"
                    f"位置 ({x * 32}, {y * 32})，共 {regions[cam]['count']} 块"
                )
        numbers = before.get("rgb_frame_numbers")
        if numbers is not None and after["rgb_frame_numbers"][cam] <= numbers[cam]:
            result["issues"].append(f"{cam} 相机帧号未更新")
    result["max_tile_rgb_change"] = scores
    result["rgb_changed_regions"] = regions
    stamp = after["oldest_rgb_monotonic_s"]
    age = time.monotonic() - stamp
    if not np.isfinite(age) or age < 0 or stamp <= before["oldest_rgb_monotonic_s"]:
        result["issues"].append("相机复核帧未更新或时钟无效")
    elif age > 0.25:
        refresh.append(f"复核图像已更新，但距接收已过 {age:.3f} 秒")
    return stamp


def recheck_live(sample, read, result, workspace, *, joint_anchor=None, controller=None, check_stop=None):
    """A single suspect RGB sample can be resolved locally, before any command."""
    previous = sample[3]
    history = []
    for attempt in range(3):
        if check_stop is not None:
            check_stop()
        latest = read()
        if check_stop is not None:
            check_stop()
        source = latest[3]
        for cam in SPEC["cameras"]:
            image = latest[0][cam]
            if image.shape != (480, 640, 3) or image.dtype != np.uint8:
                raise ValueError(f"{cam} 复核 RGB 格式错误")
            if source["rgb_frame_numbers"][cam] <= previous["rgb_frame_numbers"][cam]:
                raise ValueError(f"{cam} 相机帧号未更新")
        if source["oldest_rgb_monotonic_s"] <= previous["oldest_rgb_monotonic_s"]:
            raise ValueError("相机复核帧未更新")
        previous = source
        workspace.check(np.asarray(source["joints"], float))
        # Always compare with the input to this prediction, not the preceding
        # image: a changed scene that settles is still a different scene.
        probe = {"issues": []}
        stamp = recheck(
            sample,
            latest,
            probe,
            joint_anchor=joint_anchor,
            controller=controller,
            # Wrist-camera pixels naturally change as either arm and the tool move.
            # Fresh frame numbers and feedback remain checked above; RGB deltas are
            # logged for diagnosis but do not invalidate a flange prediction.
            rgb_change_gate=False,
            flange=True,
        )
        if not attempt:
            # IK/feedback retries cannot be cleared by acquiring better images.
            if (
                result.get("refresh_reasons")
                or result["issues"]
                or probe["issues"]
                or not probe["refresh_reasons"]
                or probe["joint_change"] > 0.5
            ):
                break
            result["local_recheck"] = dict(samples=history, matched=False)
        history.append(probe)
        if attempt:
            if probe["issues"] or probe["refresh_reasons"]:
                break
            if probe["joint_change"] > 0.5:
                probe["refresh_reasons"].append("补采时反馈发生变化，重新推理")
                break
    if history:
        matched = len(history) == 3 and not probe["issues"] and not probe["refresh_reasons"]
        result["local_recheck"]["matched"] = matched
        if matched:
            print("连续两组新画面及反馈与原观测相符，沿用本次预测。", flush=True)
    result["issues"].extend(probe["issues"])
    result.setdefault("refresh_reasons", []).extend(probe["refresh_reasons"])
    result.update({k: v for k, v in probe.items() if k not in ("issues", "refresh_reasons")})
    return stamp


def trial_prediction(a, meta, sample, deadline):
    """Only the HTTP/codec work may outlive a stop; it has no device handles."""
    result = Future()

    def predict():
        try:
            result.set_result(evaluate(a, meta, sample))
        except BaseException as exc:
            result.set_exception(exc)

    guard(deadline)
    worker = Thread(target=predict, name="ssd-inference", daemon=True)
    worker.start()
    while worker.is_alive():
        guard(deadline)
        worker.join(timeout=min(0.05, max(0, deadline - time.monotonic())))
    guard(deadline)
    return result.result()


def guard(deadline):
    poll()
    now = time.monotonic()
    if now >= deadline:
        raise Finish("timeout")
    if MARKER.exists():
        raise RuntimeError("恢复标记存在，停止发送")


def joint_motion_feedback(arms, workspace):
    allow_outside = isinstance(workspace, motion.FlangeWorkspace)
    q = feedback(arms, require_enabled=True, extrapolate_joint_feedback=allow_outside)
    if [a.id for a in arms] != ["follower1", "follower2"] or q.shape != (14,):
        raise RuntimeError("实测反馈须为右臂、左臂各 7 维")
    for arm in arms:
        msg = arm.bus.piper.GetArmJointMsgs()
        if not (msg.Hz > 0 and 0 <= time.time() - msg.time_stamp <= 0.3):
            raise RuntimeError(f"{arm.id} 原始关节反馈过期或分帧不完整")
        raw = [getattr(msg.joint_state, f"joint_{j}") for j in range(1, 7)]
        try:
            (px.measured_joints if allow_outside else px.checked_joints)(raw)
        except ValueError as exc:
            raise RuntimeError(f"{arm.id} {exc}") from exc
        status = arm.bus.piper.GetArmStatus().arm_status
        if int(status.motion_status) not in (0, 1):
            raise RuntimeError(f"{arm.id} 控制器运动状态无效")
    workspace.check(q)
    return q


def joint_follow_gap(measured, previous):
    pair = np.array([measured, previous], dtype=float)
    if pair.shape != (2, 14) or not np.isfinite(pair).all():
        raise ValueError("双臂跟随反馈或上一条指令无效")
    return float(np.max(abs(pair[0] - pair[1]).reshape(2, 7)[:, :6]))


def report_joint_gaps(chunk, measured, command, controlled):
    # Compare the final planned goal, last sent command and fresh feedback
    # separately. A small tracking error alone can hide an unfinished path.
    planned = px.joint_raw(chunk["joint_targets"][-1])
    sent = px.joint_raw(command)
    feedback = px.joint_raw(measured)
    gaps = chunk["joint_gaps_deg"] = {}
    for i in controlled:
        remaining = (planned[i] - sent[i]) / 1000
        tracking = (sent[i] - feedback[i]) / 1000
        gaps[f"follower{i + 1}"] = dict(
            plan_minus_command=remaining.round(4).tolist(),
            command_minus_feedback=tracking.round(4).tolist(),
        )
        axis = int(np.argmax(abs(remaining)))
        print(
            f"第 {chunk['block_number']} 块{'右' if i == 0 else '左'}臂末点，"
            f"计划与指令最大差 J{axis + 1} {abs(remaining[axis]):.2f}°，"
            f"指令与即时反馈最大差 {max(abs(tracking)):.2f}°。"
        )


def check_joint_following(measured, previous):
    error = joint_follow_gap(measured, previous)
    if error > JOINT_FOLLOW_LIMIT:
        raise RuntimeError(f"关节反馈跟随偏差过大（{error:.3f}，上限 {JOINT_FOLLOW_LIMIT:g}）")
    return error


def drive(arms, controller, q, path, workspace, checked_at, deadline, log, joint_errors, joint_handoff):
    if (
        log["active_arm"] != "both"
        or not isinstance(controller, motion.LoadedTarget)
        or not isinstance(workspace, motion.FlangeWorkspace)
        or len(arms) != 2
    ):
        raise RuntimeError("MOVE_J 控制协议不匹配")
    first = time.monotonic()
    if not np.isfinite(checked_at) or first < checked_at:
        raise RuntimeError("复核帧时钟无效")
    if first - checked_at > 0.25:
        raise DelayedFrame("开始控制前复核帧已过期")
    end = first + len(path) / ACTION_HZ
    previous = first - 1 / 27
    last_index = -1
    strict_window = len(path) < 25
    while True:
        guard(deadline)
        now = time.monotonic()
        index = int((now - first) * ACTION_HZ)
        if strict_window:
            if last_index == len(path) - 1 and end - now < 0.5 / 27:
                break
            if index >= len(path) or index > last_index + 1:
                raise RuntimeError("MOVE_J 控制循环落后，未完整跟踪规划点")
        elif index >= len(path):
            break
        joint_errors.check()
        state = joint_motion_feedback(arms, workspace)
        if not log["ticks"] and not joint_handoff and np.max(feedback_changes(q, state, True)) > 0.5:
            raise RuntimeError("预测期间姿态发生变化")
        dt = now - previous
        last = controller.last.copy()
        check_joint_following(state, last)
        # The long MOVE_J window may end before a computed tick can be
        # sent. Commit its tracking and gripper history only after both arms.
        stepper = controller if strict_window else copy.deepcopy(controller)
        cmd = stepper.step(path[index], state, dt, [a._deploy_gripper for a in arms])
        if np.any(abs(cmd - last) > controller.rates * dt + 1e-7):
            raise RuntimeError("命令速度超限")
        workspace.check_command(last, state, cmd)
        tick = dict(index=index, feedback=state.tolist(), command=cmd.tolist(), sent=[], dt=dt)
        tick.update(
            gripper_feedback=[dict(a._deploy_gripper) for a in arms],
            preserve_grip=[k in stepper.preloaded for k in (6, 13)],
        )
        if stepper.brake_axes:
            # SmoothTarget permits protective deceleration only: no increase
            # in speed or reversal, and the same position and tracking limits.
            tick["protective_brake_axes"] = stepper.brake_axes.copy()
        log["ticks"].append(tick)
        for i, arm in enumerate(arms):
            guard(deadline)
            if time.monotonic() >= end:
                if strict_window or tick["sent"]:
                    raise RuntimeError("控制窗口已结束，本周期未完整下发")
                tick["not_sent"] = "window_ended"
                controller.pause()
                return
            if time.monotonic() - now > 0.08:
                raise RuntimeError("本次控制计算超时")
            tick["attempted"] = i + 1
            joint_errors.check()

            def send_guard():
                guard(deadline)
                stamp = time.monotonic()
                if stamp >= end or stamp - now > 0.08:
                    raise RuntimeError("MOVE_J 发送超出本次控制时间窗口")

            stepper.send(arm, i, cmd, joint_errors, send_guard)
            joint_errors.check()
            tick["sent"].append(i + 1)
            log["motion_sent"] = True
        if stepper is not controller:
            vars(controller).update(vars(stepper))
        last_index = index
        previous = now
        time.sleep(max(0, now + 1 / 27 - time.monotonic()))
    controller.pause()


def start_prompt(a, selection, window_label):
    window_label += " · " + flange_limits.description(flange_limits.checked(getattr(a, "limits", {})))
    duration = f"最多 {a.seconds:g} 秒" if a.trial else "单块短测"
    print(f"{a.profile.upper()} · {a.task} · {selection} MOVE_J（{window_label}）· {duration}", flush=True)
    print(
        "核对双臂、夹爪及所持道具不会碰到桌面、场景道具或彼此。模型可能松爪。\n"
        "如有持物，确认轻质道具无刃无尖端且夹持牢固。人员离开运动和掉落区，现场全程看护且可立即急停。",
        flush=True,
    )
    try:
        prompt = "确认后输入 EXECUTE，其他输入取消："
        return input(prompt) == "EXECUTE"
    except EOFError:
        return False


def confirm_start(a, meta, selection, window_label, log):
    """Wait once with devices released, then recheck the service and both drives."""
    log["start_method"] = "terminal_confirmation"
    log["operator_confirmed"] = False
    started = time.monotonic()
    try:
        proceed = start_prompt(a, selection, window_label)
    finally:
        log["operator_wait_s"] = round(time.monotonic() - started, 3)
    if not proceed:
        return False
    log["operator_confirmed"] = True
    check_programs()
    fresh = request(a.port)
    if fresh != meta:
        raise ValueError("等待期间推理服务已变化，请重新核对模型并启动。")
    preflight_joint(log, continuous=False, enforce_joint_position_range=False)
    print("正在打开三路相机并核对夹爪反馈。q 加回车停止，硬件急停优先。", flush=True)
    return True


def verify_station(a, meta, cfg):
    serials = {k: v["serial"] for k, v in cfg["realsense"].items()}
    if (
        set(serials) != set(SPEC["cameras"])
        or len(set(serials.values())) != 3
        or any(not v or v.startswith("REPLACE") for v in serials.values())
        or [p["follower"] for p in cfg["pairs"]] != ["can_follower1", "can_follower2"]
        or (cfg["width"], cfg["height"], cfg["fps"]) != (640, 480, 15)
    ):
        raise ValueError("请核对 real_robot/config.json 中的三路相机、从臂顺序和图像规格")
    expected = dict(
        SPEC, task_id=a.profile, step=a.step, dataset=TASKS[a.profile]["dataset"], camera_serials=serials
    )
    mismatches = [k for k, v in expected.items() if meta.get(k) != v]
    if not meta.get("service_id") or meta.get("inference_steps") not in (1, 2, 10) or mismatches:
        raise ValueError("模型、接口或相机不匹配：" + ", ".join(mismatches))


def run(a, log):
    cfg = json.loads((BASE / "config.json").read_text())
    meta = request(a.port)
    verify_station(a, meta, cfg)
    log.update(
        service_id=meta["service_id"],
        inference_steps=meta["inference_steps"],
        split_sha256=meta["split_sha256"],
    )
    print(f"{a.profile.upper()} · step {a.step} · {meta['inference_steps']} 轮 · {a.task}")
    check_programs()
    preflight_joint(log, continuous=False, enforce_joint_position_range=False)
    if a.execute and not confirm_start(a, meta, "双臂", f"每块 {a.horizon} 点", log):
        return "cancelled"
    fk = motion.Flange
    workspace = motion.FlangeWorkspace()
    limits = log["requested_limits"] = flange_limits.checked({})
    with ExitStack() as stack:
        arms = []
        read = live_reader(stack, meta, fk, devices=arms, extrapolate_joint_feedback=True)
        for _ in range(6):
            read()
        initial = feedback(
            arms, require_enabled=True, expected_move=px.MOVE_J, extrapolate_joint_feedback=True
        )
        workspace.check(initial)
        log["geometry"] = px.compare_pair(arms, initial, fk)
        errors = None
        if a.execute:
            errors = px.SendErrors()
            for logger in {arm.bus.piper.logger.logger for arm in arms}:
                logger.addHandler(errors)
                stack.callback(logger.removeHandler, errors)
            print("q 停止、s 成功、f 失败，均需回车。Ctrl+C 中止，硬件急停优先。", flush=True)
        controller = None
        deadline = time.monotonic() + a.seconds if a.execute else None
        while True:
            if a.execute:
                guard(deadline)
                errors.check()
                measured = joint_motion_feedback(arms, workspace)
                if controller is not None:
                    check_joint_following(measured, controller.last)
            sample = read()
            q = np.asarray(sample[3]["joints"], float)
            workspace.check(q)
            observed = sample[3]["oldest_rgb_monotonic_s"]
            if not 0 <= time.monotonic() - observed <= 0.25:
                raise ValueError("相机帧过期或时钟无效")
            r = trial_prediction(a, meta, sample, deadline) if a.execute else evaluate(a, meta, sample)
            r.update(
                ticks=[], motion_sent=False, refresh_reasons=[], block_number=log["completed_blocks"] + 1
            )
            log["chunks"].append(r)
            feedback(arms, require_enabled=True, expected_move=px.MOVE_J, extrapolate_joint_feedback=True)
            grips = [arm._deploy_gripper for arm in arms]
            candidate = controller
            if candidate is None:
                candidate = (
                    motion.LoadedTarget(q, grips, limits=limits)
                    if a.execute
                    else motion.JointTarget(q, limits=limits)
                )
            path = inspect_prediction(q, r, workspace, a.horizon, candidate, grips, retry_residual=a.trial)
            anchor = controller.last.copy() if controller is not None else None
            if not r["issues"]:
                checked_at = recheck_live(
                    sample,
                    read,
                    r,
                    workspace,
                    joint_anchor=anchor,
                    controller=controller,
                    check_stop=(lambda: guard(deadline)) if a.execute else None,
                )
            if a.execute:
                guard(deadline)
            r["age_s"] = time.monotonic() - observed
            if not np.isfinite(r["age_s"]) or r["age_s"] < 0:
                raise ValueError("观测时钟无效")
            print(
                f"往返 {r['round_trip_s']:.3f}s · {ik_summary(r)}",
                r["issues"] or r["refresh_reasons"],
                flush=True,
            )
            if r["issues"] or (r["refresh_reasons"] and not a.trial):
                return "rejected"
            if r["refresh_reasons"]:
                r["discarded"] = True
                continue
            if not a.execute:
                show_preview(q, r, (0, 1), fk)
                if len(log["chunks"]) >= ACCEPTANCE_SAMPLES:
                    print("三次只读预检通过，未下发动作。")
                    return "acceptance_passed"
                continue
            drive(arms, candidate, q, path, workspace, checked_at, deadline, r, errors, anchor is not None)
            controller = candidate
            errors.check()
            measured = joint_motion_feedback(arms, workspace)
            r["final_joint_follow_gap"] = check_joint_following(measured, controller.last)
            report_joint_gaps(r, measured, controller.last, (0, 1))
            log["completed_blocks"] += 1
            if not a.trial:
                return "short_complete"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="双 Piper X 现场客户端，默认连续三次只读预检。")
    p.add_argument("profile", type=task_id, help="T1–T4")
    p.add_argument("-s", "--step", type=int, default=1000)
    p.add_argument("--port", type=int, default=18052)
    p.add_argument("-p", "--prompt", dest="task", help="具体任务指令；多指令任务必填")
    p.add_argument("--horizon", type=int, default=5, help="每次使用的动作点数，1–25，默认 5")
    p.add_argument("--execute", action="store_true", help="经现场人员确认后执行一个窗口")
    p.add_argument("--seconds", type=float, help="改为限时闭环（需 --execute，最多 120 秒）")
    a = p.parse_args(argv)
    prompts = TASKS[a.profile]["prompts"]
    if a.task is None and len(prompts) == 1:
        a.task = next(iter(prompts))
    if not a.task or not a.task.strip() or not a.task.isprintable():
        p.error("请用 -p 明确输入一条指令，例如：" + " / ".join(prompts))
    if not (a.step > 0 and 1 <= a.port <= 65535 and 1 <= a.horizon <= 25):
        p.error("请检查 step、port、horizon")
    a.trial = a.seconds is not None
    if a.trial and (not a.execute or not 0 < a.seconds <= 120):
        p.error("--seconds 需配合 --execute，范围 (0,120]")
    if a.execute and not sys.stdin.isatty():
        p.error("执行必须在现场交互终端确认")
    a.seconds = a.seconds or 30
    a.mode = "live"
    return a


def main(argv=None):
    a = parse_args(argv)
    from tools.runtime import setup

    setup()
    out = BASE / "checks" / datetime.now().strftime("%Y%m%d_%H%M%S_%f.json")
    out.parent.mkdir(exist_ok=True)
    log = dict(options=vars(a), active_arm="both", result="error", chunks=[], completed_blocks=0)
    try:
        log["result"] = run(a, log)
    except Finish as exc:
        log["result"] = str(exc)
    except KeyboardInterrupt:
        log["result"] = "interrupted"
    except Exception as exc:
        log["error"] = str(exc)
        log["traceback"] = traceback.format_exc()
        print("停止：", exc, file=sys.stderr)
    finally:
        log["send_attempts"] = sum("attempted" in t for c in log["chunks"] for t in c.get("ticks", []))
        with out.open("x") as f:
            json.dump(log, f, ensure_ascii=False, allow_nan=False, indent=2)
        print(log["result"], "尝试下发的控制周期数", log["send_attempts"], out)
    return 0 if log["result"] in ("acceptance_passed", "short_complete", "success") else 2


if __name__ == "__main__":
    raise SystemExit(main())
