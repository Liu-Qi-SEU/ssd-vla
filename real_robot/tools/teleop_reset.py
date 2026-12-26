"""Unrecorded reset with an already-running teleoperator; no motor SDK imports."""

import os
import select
import signal
import sys
import threading
import time
import numpy as np
from tools.start_pose import (
    FeedbackHistory,
    JOINTS,
    vector,
    NAMES,
    PreparationNotReady,
    _remember_leader,
    _leader_stable,
)
from tools.task_plan import print_task_prompt


_input_buffer = ""


def read_lines():
    """Use raw TTY reads so TextIO prefetch cannot hide old Enter presses."""
    global _input_buffer
    lines = []
    while select.select([sys.stdin], [], [], 0)[0]:
        data = os.read(sys.stdin.fileno(), 4096)
        if not data:
            raise KeyboardInterrupt
        _input_buffer += data.decode("utf-8", errors="replace")
        while "\n" in _input_buffer:
            line, _input_buffer = _input_buffer.split("\n", 1)
            lines.append(line.strip())
    return lines


def consume_input():
    lines = read_lines()
    if any(line.lower() == "q" for line in lines):
        raise KeyboardInterrupt
    return bool(lines)


def recording_stop_requested(*, task_prompt=None):
    """Only a fresh empty line finishes the current recorded episode."""
    lines = read_lines()
    if any(line.lower() == "q" for line in lines):
        raise KeyboardInterrupt
    if "" in lines:
        return True
    if lines:
        print_task_prompt("录制中按 Enter 结束当前回合，再选择保留或重做；输入 q 退出采集。", task_prompt)
    return False


def review_episode(controller, *, task_prompt=None):
    """Await a fresh keep/redo decision while maintaining the control heartbeat."""
    message = (
        "【确认样本】Enter 保留并保存；r+Enter 重做当前任务；q+Enter 放弃当前样本并退出。"
        "\n确认期间不录制，主臂仍控制从臂；摆放物体时固定主臂并避开运动范围。"
    )
    try:
        if not sys.stdin.isatty():
            raise RuntimeError("Interactive terminal required for episode review")
        # Do not interpret the recording-stop Enter (or queued input) as approval.
        consume_input()
        print_task_prompt(message, task_prompt)
        while True:
            controller.ping()
            lines = read_lines()
            if any(line.lower() == "q" for line in lines):
                raise KeyboardInterrupt
            if lines:
                # An explicit redo wins over an extra Enter in the same burst.
                if any(line.strip().lower() == "r" for line in lines):
                    controller.check()
                    return "redo"
                if "" in lines:
                    controller.check()
                    return "keep"
                print_task_prompt(message, task_prompt)
            time.sleep(0.04)
    except BaseException:
        controller.stop()
        raise


def prompt_after_recording(controller):
    """Read a task annotation without starving the teleoperation heartbeat."""
    try:
        if not sys.stdin.isatty():
            raise RuntimeError("Interactive terminal required for prompt annotation")
        consume_input()
        print(
            "【输入 Prompt】请输入本回合实际完成的任务，Enter 确认；不能为空；q 退出不保存。"
            "\n此时不录制，主从仍保持跟随。",
            flush=True,
        )
        while True:
            controller.ping()
            lines = read_lines()
            if any(line.lower() == "q" for line in lines):
                raise KeyboardInterrupt
            for line in lines:
                task = line.strip()
                if task:
                    controller.check()
                    return task
                print("Prompt 不能为空，请重新输入：", flush=True)
            time.sleep(0.04)
    except BaseException:
        controller.stop()
        raise


def save_while_following(save_fn, controller):
    """One writer owns the files; cancellation stops control, then drains writes."""
    done = threading.Event()
    interrupted = threading.Event()
    errors = []

    def worker():
        try:
            save_fn()
        except BaseException as exc:
            errors.append(exc)
        finally:
            done.set()

    thread = threading.Thread(target=worker, name="piper-episode-save", daemon=False)
    started = False
    # Defer SIGINT to the polling loop for the complete worker lifetime. This
    # covers cancellation during Thread.start and repeated Ctrl+C during cleanup.
    on_main = threading.current_thread() is threading.main_thread()
    previous_handler = signal.getsignal(signal.SIGINT) if on_main else None
    if on_main:
        signal.signal(signal.SIGINT, lambda *_: interrupted.set())
    try:
        try:
            thread.start()
            started = True
            if interrupted.is_set():
                raise KeyboardInterrupt
            while not done.wait(0.04):
                if interrupted.is_set():
                    raise KeyboardInterrupt
                controller.ping()
                if consume_input():
                    print("正在保存，Enter不开始下一回合；保存完成后请重新确认。", flush=True)
            if interrupted.is_set():
                raise KeyboardInterrupt
            consume_input()
            controller.check()
            if errors:
                raise errors[0]
            thread.join()
            if interrupted.is_set():
                raise KeyboardInterrupt
        except BaseException:
            try:
                controller.stop()
            finally:
                if started:
                    if not done.is_set():
                        print("已请求停止跟随，正在完成已录回合的保存；不会开始下一回合。", flush=True)
                    while not done.is_set():
                        try:
                            done.wait(0.1)
                        except KeyboardInterrupt:
                            interrupted.set()
                    thread.join()
                if errors:
                    print(f"保存未成功完成：{errors[0]}", flush=True)
            raise
    finally:
        if on_main:
            signal.signal(signal.SIGINT, previous_handler)
        # Catch a last signal between the final poll and restoring the handler.
        if interrupted.is_set() and sys.exc_info()[0] is None:
            controller.stop()
            raise KeyboardInterrupt


def reset_readiness(state, command, leader, history, leader_history):
    state, command, leader = vector(state), vector(command), vector(leader)
    if len(history) < 8 or np.ptp(np.asarray(history), axis=0).max() > 0.5:
        return False, "通过主臂归位；准备好后保持主从静止约半秒。"
    gap = np.abs(state - command)
    if np.any(gap[JOINTS] > 3):
        k = int(JOINTS[np.argmax(gap[JOINTS])])
        return False, f"等待从臂跟上主臂：{NAMES[k]} 跟踪差={gap[k]:.2f}。"
    if not _leader_stable(leader_history, leader):
        return False, "主臂仍在移动；准备好后保持静止约半秒。"
    return True, "【可以开始】主从已稳定。确认起点和物体准备好，按 Enter 开始录制。"


def prepare_teleop_episode(
    controller, read_sample, reference, episode, total, *, handoff_metadata=None, task_prompt=None
):
    if not sys.stdin.isatty():
        raise RuntimeError("Interactive terminal required")
    print(f"\nEpisode {episode + 1}/{total} 准备：主臂持续控制从臂，当前不录制。", flush=True)
    print("通过主臂松爪、归位并准备场景；跟随始终开启，摆放物体时固定主臂并避开运动范围。", flush=True)
    print_task_prompt("准备好起点、夹爪和物体后保持主从静止，等待就绪提示；q 退出。", task_prompt)
    # Never reuse input typed before this preparation page was displayed.
    consume_input()
    history = FeedbackHistory()
    leaders = []
    last_message = None
    last_print = 0
    last_ok = None
    ready_previous = False
    try:
        while True:
            controller.ping()
            state, leader, stamps = read_sample()
            state, leader = vector(state), vector(leader)
            _, command, _ = controller.snapshot()
            command = vector(command)
            history.append(state, stamps)
            _remember_leader(leaders, leader, time.monotonic())
            ok, message = reset_readiness(state, command, leader, history.states, leaders)
            if message != last_message and (
                last_message is None or ok != last_ok or time.monotonic() - last_print >= 1
            ):
                if ok:
                    delta = np.abs(state - vector(reference["state"]))
                    k = int(np.argmax(delta))
                    print(f"与参考起点最大差：{NAMES[k]} {delta[k]:.2f} 归一化单位（仅提示）。", flush=True)
                print_task_prompt(message, task_prompt)
                last_message, last_ok, last_print = message, ok, time.monotonic()
            if ok and not ready_previous:
                # A new Enter must follow the ready message, not precede it.
                consume_input()
            else:
                lines = read_lines()
                if any(line.lower() == "q" for line in lines):
                    raise KeyboardInterrupt
                if not lines:
                    ready_previous = ok
                    time.sleep(0.04)
                    continue
                line = lines[-1]
                if line.strip():
                    print_task_prompt("按 Enter 开始录制，或输入 q 退出。", task_prompt)
                elif not ok:
                    print_task_prompt("尚未开始：" + message, task_prompt)
                else:
                    controller.ping()
                    state, leader, stamps = read_sample()
                    state, leader = vector(state), vector(leader)
                    _, command, tick = controller.snapshot()
                    command = vector(command)
                    history.append(state, stamps)
                    ok, message = reset_readiness(state, command, leader, history.states, leaders)
                    if ok:
                        record = {
                            "episode": episode,
                            "state": state.tolist(),
                            "action": command.tolist(),
                            "leader_action": leader.tolist(),
                            "host_monotonic_s": time.monotonic(),
                            "reference_delta": (state - vector(reference["state"])).tolist(),
                            "reset_mode": "teleop",
                            "handoff": handoff_metadata,
                            "control_tick": tick,
                        }
                        return controller, reference, record
                    print_task_prompt("尚未开始：" + message, task_prompt)
            ready_previous = ok
            time.sleep(0.04)
    except BaseException:
        controller.stop()
        raise
