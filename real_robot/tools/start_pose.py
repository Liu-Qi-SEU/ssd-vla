"""First-episode setup and shared normalized-position guards."""

import json
import select
import sys
import time
from pathlib import Path
import numpy as np
from tools.control_loop import ControlLoop

NAMES = [
    f"follower{a}.{j}.pos"
    for a in (1, 2)
    for j in ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "gripper")
]
TOLERANCE = np.array([2.0] * 6 + [3.0] + [2.0] * 6 + [3.0])
LOW = np.array([-100.0] * 6 + [0.0] + [-100.0] * 6 + [0.0])
JOINTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])
GRIPPERS = np.array([6, 13])
# First ALIGN only: normalized units/second, unrelated to camera/control FPS.
ALIGN_JOINT_SPEED = 5.0
ALIGN_GRIPPER_SPEED = 20.0
RATES = np.array(
    [ALIGN_JOINT_SPEED] * 6 + [ALIGN_GRIPPER_SPEED] + [ALIGN_JOINT_SPEED] * 6 + [ALIGN_GRIPPER_SPEED]
)


class AlignmentStopped(RuntimeError):
    """Alignment ended without success; no background motion sender remains."""


class PreparationNotReady(RuntimeError):
    """Missing input/feedback before following starts; operator may retry."""


def vector(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (14,) or not np.isfinite(a).all() or np.any(a < LOW) or np.any(a > 100):
        raise ValueError("Invalid start pose: expected 14 finite normalized positions in range")
    return a


def saved_command(reference):
    value = reference.get("command", reference.get("leader_action"))
    if value is None:
        raise ValueError("起点文件缺少command/leader_action；不能把实际反馈当作发送目标")
    return vector(value).copy()


class FeedbackHistory:
    """A stable sample needs new joint and gripper feedback from both arms."""

    def __init__(self):
        self.stamps = None
        self.states = []

    def append(self, state, stamps):
        stamps = np.asarray(stamps, dtype=float)
        if stamps.shape != (4,) or not np.isfinite(stamps).all() or np.any(stamps <= 0):
            raise PreparationNotReady("从臂反馈时间戳无效")
        if self.stamps is not None:
            if np.any(stamps < self.stamps):
                raise PreparationNotReady("从臂反馈时间戳倒退")
            if not np.all(stamps > self.stamps):
                return
        self.stamps = stamps.copy()
        self.states.append(vector(state).copy())
        self.states = self.states[-8:]


def stop_requested():
    if select.select([sys.stdin], [], [], 0)[0]:
        line = sys.stdin.readline()
        if not line or line.strip().lower() == "q":
            raise KeyboardInterrupt


class AlignPlanner:
    """Continuous command ramp toward a frozen master target, with joint tracking."""

    def __init__(self, initial_command, target, initial_state, now, *, line_speed=None):
        self.line_speed = line_speed
        self.last = vector(initial_command).copy()
        self.initial = self.last.copy()
        self.goal = vector(target).copy()
        self.previous = now
        self.wait_since = None
        self.phase = "aligning"
        self.note = ""
        self.best_gap = np.abs(vector(initial_state) - self.goal)
        self.progress_at = np.full(14, now, dtype=float)

    @property
    def command_arrived(self):
        return bool(np.all(np.abs(self.last - self.goal) <= 1e-6))

    def update(self, state, now):
        state = vector(state)
        dt = now - self.previous
        self.previous = now
        if not 0 < dt <= 0.2:
            raise AlignmentStopped(f"对齐调度间隔{dt:.3f}s异常，停止发送，不补发目标")
        error = np.abs(self.last - state)
        k = int(JOINTS[np.argmax(error[JOINTS])])
        if error[k] > 3:
            raise AlignmentStopped(f"{NAMES[k]} 关节跟踪误差{error[k]:.2f}>3，停止对齐")
        gap = np.abs(state - self.goal)
        # For a synchronized return a short axis may move only a few
        # encoder counts in three seconds. Detect stalls against commanded
        # travel as well as the measured gap.
        if self.line_speed is not None:
            tracking = error < 0.25
            self.progress_at[tracking] = now
        improved = gap < self.best_gap - 0.25
        self.best_gap[improved] = gap[improved]
        self.progress_at[improved] = now
        for k in JOINTS:
            if gap[k] > TOLERANCE[k] and now - self.progress_at[k] > 3:
                raise AlignmentStopped(f"{NAMES[k]} 3秒未向目标取得进展；停止对齐，检查阻挡或跟踪异常")
        rate = RATES if self.line_speed is None else self.line_speed
        lower = np.maximum(LOW, self.last - rate * dt)
        upper = np.minimum(100.0, self.last + rate * dt)
        lower[JOINTS] = np.maximum(lower[JOINTS], state[JOINTS] - 1)
        upper[JOINTS] = np.minimum(upper[JOINTS], state[JOINTS] + 1)
        command = np.clip(self.goal, lower, upper)
        if self.line_speed is not None:
            # All joints advance by the same fraction of the remaining line.
            # A lagging joint slows the whole pair without changing the path.
            delta = self.goal - self.last
            moving = JOINTS[abs(delta[JOINTS]) > 1e-9]
            if moving.size:
                step = np.min((command[moving] - self.last[moving]) / delta[moving])
                command = self.last + delta * np.clip(step, 0.0, 1.0) if step < 1 else self.goal.copy()
        if (
            np.any(lower[JOINTS] > upper[JOINTS])
            or np.any(command[JOINTS] < lower[JOINTS] - 1e-9)
            or np.any(command[JOINTS] > upper[JOINTS] + 1e-9)
        ):
            if self.wait_since is None:
                self.wait_since = now
            k = int(JOINTS[np.argmax(lower[JOINTS] - upper[JOINTS])])
            self.phase = "wait_tracking"
            self.note = f"{NAMES[k]} 等待关节反馈跟上；本周期不发送新目标"
            if now - self.wait_since > 2:
                raise AlignmentStopped(self.note + "；等待超过2秒，停止对齐")
            return None
        self.wait_since = None
        # Gripper feedback can differ from its target. Ramp the command only;
        # never increase effort, invent a zero point, or overshoot the endpoint.
        command[GRIPPERS] = np.clip(
            command[GRIPPERS],
            np.minimum(self.initial, self.goal)[GRIPPERS],
            np.maximum(self.initial, self.goal)[GRIPPERS],
        )
        self.phase = "wait_settle" if np.all(np.abs(command - self.goal) <= 1e-6) else "aligning"
        self.note = "目标命令已到位，等待实际反馈稳定" if self.phase == "wait_settle" else "限速对齐中"
        return command

    def accepted(self, command):
        self.last = vector(command).copy()


def load_reference(path):
    ref = json.loads(Path(path).read_text())
    if ref.get("names") != NAMES or ref.get("units") != "Piper normalized absolute positions":
        raise ValueError("Start pose joint order/units mismatch")
    vector(ref["state"])
    saved_command(ref)
    return ref


def readiness(state, action, reference, history, command=None):
    state = vector(state)
    action = vector(action)
    baseline = state.copy()
    if command is not None:
        baseline[[6, 13]] = vector(command)[[6, 13]]
    if np.any(np.abs(baseline - action) > TOLERANCE):
        return False, "主从关节或夹爪目标尚未对齐"
    if reference is not None:
        gap = np.abs(state - vector(reference["state"]))
        bad = gap > TOLERANCE
        if bad.any():
            k = int(np.argmax(gap / TOLERANCE))
            return (
                False,
                f"{NAMES[k]} 当前={state[k]:.2f}，起点={reference['state'][k]:.2f}，偏差={gap[k]:.2f}",
            )
    if len(history) < 8 or np.ptp(np.asarray(history[-8:]), axis=0).max() > 0.5:
        return False, "请保持姿态静止约半秒"
    return True, "起始姿态已到位；确认物体摆好后按 Enter 开始采集"


def _pair_sample(read_pair, read_sample):
    if read_sample is None:
        state, leader = read_pair()
        stamps = None
    else:
        state, leader, stamps = read_sample()
    return vector(state), vector(leader), stamps


def _remember_feedback(history, state, stamps):
    # Production always supplies stamped SDK feedback. Unstamped callback is for
    # pure simulated plants/backward-compatible numerical callers only.
    if stamps is None:
        history.states.append(state.copy())
        history.states = history.states[-8:]
    else:
        history.append(state, stamps)


def _remember_leader(history, leader, now):
    if not history or now - history[-1][0] >= 0.03:
        history.append((now, leader.copy()))
        history[:] = history[-8:]


def _leader_stable(history, leader):
    return (
        len(history) >= 8
        and history[-1][0] - history[0][0] >= 0.25
        and np.ptp(np.asarray([a for _, a in history] + [leader]), axis=0).max() <= 0.5
    )


def slow_align(read_pair, send_target, report_path=None, read_command=None, read_sample=None):
    """Freeze a chosen master pose, then move followers there with bounded targets."""
    report = {
        "tolerance": TOLERANCE.tolist(),
        "rates": RATES.tolist(),
        "status": "not_started",
        "samples": [],
    }
    try:
        state, target, stamps = _pair_sample(read_pair, read_sample)
        target = target.copy()
        if read_command is None:
            raise ValueError("对齐缺少最后发送目标，无法计算连续轨迹")
        initial = vector(read_command()).copy()
        report.update(
            target=target.tolist(), initial_state=state.tolist(), initial_command=initial.tolist()
        )
        print(
            "【开始对齐准备】已锁定主臂目标；3秒后从臂主动靠近。保持两只主臂及夹爪不动，清空路径。",
            flush=True,
        )
        print(
            f"对齐速度：关节{ALIGN_JOINT_SPEED:g}、夹爪{ALIGN_GRIPPER_SPEED:g}归一化单位/秒；无避碰功能，q+Enter或Ctrl+C停止。",
            flush=True,
        )
        countdown = time.monotonic() + 3
        settle_deadline = countdown + 5
        history = FeedbackHistory()
        leaders = []
        while True:
            stop_requested()
            state, leader, stamps = _pair_sample(read_pair, read_sample)
            now = time.monotonic()
            if np.max(np.abs(leader - target)) > 2:
                raise AlignmentStopped("对齐准备期间主臂移动；重新摆好后再输入ALIGN")
            _remember_feedback(history, state, stamps)
            _remember_leader(leaders, leader, now)
            stable = len(history.states) >= 8 and np.ptp(np.asarray(history.states), axis=0).max() <= 0.5
            if now >= countdown and stable and _leader_stable(leaders, leader):
                break
            if now > settle_deadline:
                raise AlignmentStopped("对齐准备超时：反馈或主臂未稳定，尚未发送新目标")
            time.sleep(0.05)
        timeout = min(
            150.0,
            max(
                20.0,
                float(
                    max(
                        np.max(np.abs(target - initial) / RATES),
                        np.max(np.abs(target[JOINTS] - state[JOINTS]) / RATES[JOINTS]),
                    )
                )
                + 20.0,
            ),
        )
        now = time.monotonic()
        planner = AlignPlanner(initial, target, state, now)
        deadline = now + timeout
        report["timeout_s"] = timeout
        last_print = 0
        history = FeedbackHistory()
        print("【正在对齐】从臂正在移动，请保持两只主臂和夹爪不动。", flush=True)
        while True:
            stop_requested()
            state, leader, stamps = _pair_sample(read_pair, read_sample)
            now = time.monotonic()
            if now > deadline:
                raise AlignmentStopped(f"从臂对齐{timeout:.1f}秒超时，停止发送")
            if np.max(np.abs(leader - target)) > 2:
                raise AlignmentStopped("对齐期间主臂移动，停止发送；摆好后重新ALIGN")
            _remember_feedback(history, state, stamps)
            item = {"time": now, "state": state.tolist(), "leader": leader.tolist()}
            if stamps is not None:
                item["feedback_stamps"] = list(stamps)
            report["samples"].append(item)
            stable = len(history.states) >= 8 and np.ptp(np.asarray(history.states), axis=0).max() <= 0.5
            joints_ready = np.all(np.abs(state - target)[JOINTS] <= TOLERANCE[JOINTS]) and (
                not history.states
                or np.all(
                    np.abs(np.asarray(history.states)[:, JOINTS] - target[JOINTS]) <= TOLERANCE[JOINTS]
                )
            )
            if planner.command_arrived and joints_ready and stable:
                report["status"] = "complete"
                report["final_state"] = state.tolist()
                report["final_command"] = planner.last.tolist()
                print(
                    "【对齐完成】从臂已停止移动，主臂跟随未开启。请摆好物体，并保持主臂静止。", flush=True
                )
                return {
                    "state": state.copy(),
                    "command": planner.last.copy(),
                    "leader_action": leader.copy(),
                }
            command = planner.update(state, max(now, planner.previous + 1e-6))
            item["phase"] = planner.phase
            if command is not None:
                send_target(command)
                just_arrived = not planner.command_arrived and np.all(np.abs(command - target) <= 1e-6)
                planner.accepted(command)
                if just_arrived:
                    history.states = []
                    item["arrival_history_restarted"] = True
                item["command"] = command.tolist()
            if now - last_print >= 1:
                k = int(JOINTS[np.argmax(np.abs(target - state)[JOINTS])])
                print(
                    f"对齐中：{NAMES[k]} 当前={state[k]:.2f} 主臂目标={target[k]:.2f}；{planner.note}",
                    flush=True,
                )
                last_print = now
            time.sleep(max(0, 1 / 27 - (time.monotonic() - now)))
    except BaseException as exc:
        report["status"] = "stopped"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if report_path is not None:
            try:
                report_path = Path(report_path)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(json.dumps(report, indent=2))
                print("对齐记录：", report_path)
            except OSError as exc:
                print("对齐记录保存失败：", exc)


def prepare_episode(
    make_step,
    read_pair,
    reference,
    reference_path,
    control_cfg,
    episode,
    total,
    send_target=None,
    read_command=None,
    read_sample=None,
    *,
    task_prompt=None,
):
    """Choose masters -> explicit ALIGN -> passive scene setup -> Enter to record."""
    from tools.episode_handoff import EpisodeHandoff
    from tools.task_plan import print_task_prompt

    if not sys.stdin.isatty():
        raise RuntimeError("Interactive terminal required for episode preparation")
    if reference is not None:
        print("已加载起点参考，将显示本次实际起点与参考的偏差。")
    print(f"\nEpisode {episode + 1}/{total} 准备：此阶段不写入训练帧。")
    print("请将两只主臂和夹爪摆到本次任务的起始姿态。")
    print("摆好并保持不动后输入ALIGN，从臂会主动限速对齐；没有避碰功能，先确认路径空旷。q退出。")
    align_requested = False
    while True:
        if not align_requested:
            if task_prompt:
                print(task_prompt, flush=True)
            answer = input("主臂已摆好，输入 ALIGN 让从臂对齐（q退出）：").strip().lower()
            if answer == "q":
                raise KeyboardInterrupt
            if answer != "align":
                print("请输入 ALIGN 开始对齐，或输入 q 退出。")
                continue
        align_requested = False
        if send_target is None or read_command is None:
            raise ValueError("First preparation requires an explicit sender and last command reader")
        try:
            aligned = slow_align(
                read_pair,
                send_target,
                Path(reference_path).parent / "alignment" / f"align_{time.time_ns()}.json",
                read_command=read_command,
                read_sample=read_sample,
            )
        except (PreparationNotReady, AlignmentStopped) as exc:
            print(f"对齐已停止：{exc}。不会自动重试；摆好后重新输入ALIGN，q退出。")
            continue
        candidate = {
            "version": 2,
            "names": NAMES,
            "units": "Piper normalized absolute positions",
            "state": aligned["state"].tolist(),
            "command": aligned["command"].tolist(),
            "leader_action": aligned["leader_action"].tolist(),
            "tolerance": TOLERANCE.tolist(),
        }
        history = FeedbackHistory()
        leaders = []
        last_message = None
        last_print = 0
        last_ok = None
        print_task_prompt(
            "等待姿态稳定。准备好后按 Enter 开始录制；如需调整起点，摆好主臂后输入 ALIGN；q 退出。",
            task_prompt,
        )
        while True:
            try:
                state, action, stamps = _pair_sample(read_pair, read_sample)
                now = time.monotonic()
                _remember_feedback(history, state, stamps)
                _remember_leader(leaders, action, now)
                command = vector(read_command())
                ok, message = readiness(state, action, candidate, history.states, command=command)
                if np.max(np.abs(command - np.asarray(candidate["command"]))) > 1e-6:
                    ok = False
                    message = "从臂最后目标已改变；需要重新ALIGN，不开始采集。"
                elif np.any(np.abs(action - np.asarray(candidate["command"])) > TOLERANCE):
                    ok = False
                    message = "主臂已离开刚才目标；如需更换起点，摆好后输入ALIGN让从臂重新对齐。"
                elif ok and not _leader_stable(leaders, action):
                    ok = False
                    message = "请保持主臂静止约半秒，尚未开始采集。"
                elif ok:
                    message = "【可以开始】姿态已稳定。物体摆好后按 Enter 开始录制。"
            except PreparationNotReady as exc:
                ok = False
                message = str(exc)
                history = FeedbackHistory()
                leaders = []
            if message != last_message and (
                last_message is None or ok != last_ok or time.monotonic() - last_print >= 1
            ):
                if ok and reference is not None:
                    gap = np.abs(state - vector(reference["state"]))
                    k = int(np.argmax(gap))
                    print(f"与参考起点最大差：{NAMES[k]} {gap[k]:.2f} 归一化单位（仅提示）。", flush=True)
                print_task_prompt(message, task_prompt)
                last_message, last_ok, last_print = message, ok, time.monotonic()
            if select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline()
                if not line or line.strip().lower() == "q":
                    raise KeyboardInterrupt
                answer = line.strip().lower()
                if answer == "align":
                    align_requested = True
                    break
                if answer:
                    print_task_prompt(
                        "按 Enter 开始录制；输入 ALIGN 重新对齐，或输入 q 退出。", task_prompt
                    )
                    continue
                if not ok:
                    print_task_prompt("尚未开始采集：" + message, task_prompt)
                    continue
                try:
                    state, action, stamps = _pair_sample(read_pair, read_sample)
                    _remember_feedback(history, state, stamps)
                    command = vector(read_command())
                    ok, message = readiness(state, action, candidate, history.states, command=command)
                    if np.max(np.abs(command - np.asarray(candidate["command"]))) > 1e-6:
                        ok = False
                        message = "确认期间从臂最后目标改变；需要重新ALIGN。"
                    elif np.any(
                        np.abs(action - np.asarray(candidate["command"])) > TOLERANCE
                    ) or not _leader_stable(leaders, action):
                        ok = False
                        message = "主臂在确认期间移动；保持不动，或输入ALIGN重新对齐。"
                except PreparationNotReady as exc:
                    ok = False
                    message = str(exc)
                    history = FeedbackHistory()
                    leaders = []
                if not ok:
                    print_task_prompt("尚未开始采集：" + message, task_prompt)
                    continue
                actual_start = {**candidate, "state": state.tolist(), "leader_action": action.tolist()}
                handoff = EpisodeHandoff(action, actual_start)
                if reference is None:
                    reference = actual_start
                controller = ControlLoop(make_step(handoff), **control_cfg)
                try:
                    with Path(reference_path).open("x") as f:
                        json.dump(reference, f, indent=2)
                    print("起点参考已保存：", reference_path)
                    print("保持主臂不动，等待【开始采集】后再示教。", flush=True)
                    controller.start()
                    return (
                        controller,
                        reference,
                        {
                            "episode": episode,
                            "state": state.tolist(),
                            "action": command.tolist(),
                            "leader_action": action.tolist(),
                            "reference_delta": (state - vector(reference["state"])).tolist(),
                            "handoff": handoff.metadata(),
                            "host_monotonic_s": time.monotonic(),
                        },
                    )
                except BaseException:
                    controller.stop()
                    raise
            time.sleep(0.04)
