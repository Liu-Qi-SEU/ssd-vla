"""Teaching targets may be silent at rest; verify the CAN link separately.

The only transmitted command is a read-only 0x472 motor-limit query. A reply
proves CAN/controller reachability, not the health of every teaching sensor.
"""

import math
import threading
import time

from tools.start_pose import PreparationNotReady


class LeaderFeedbackGuard:
    QUERY_INTERVAL_S = 0.2
    REPLY_WAIT_S = 0.08
    LINK_TIMEOUT_S = 0.5

    def __init__(self, leaders):
        self.leaders = tuple(leaders)
        self.started_at = time.time()
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None
        self.rows = {
            arm.id: {"last_reply": None, "required_after": self.started_at, "lost": True}
            for arm in self.leaders
        }

    def start(self):
        self.thread = threading.Thread(target=self._run, name="piper-leader-link", daemon=False)
        self.thread.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
            if self.thread.is_alive():
                raise RuntimeError("主臂只读查询线程未退出")

    def _lost(self, row, wall_now):
        if not row["lost"]:
            row["required_after"] = wall_now
        row["lost"] = True

    def _probe(self, arm):
        sdk = arm.bus.piper
        previous = sdk.GetCurrentMotorAngleLimitMaxVel().time_stamp
        requested_at = time.time()
        sdk.SearchMotorMaxAngleSpdAccLimit(1, 0x01)
        deadline = time.monotonic() + self.REPLY_WAIT_S
        while not self.stop_event.is_set():
            reply = sdk.GetCurrentMotorAngleLimitMaxVel()
            stamp = reply.time_stamp
            wall_now = time.time()
            if (
                math.isfinite(stamp)
                and previous < stamp
                and requested_at <= stamp <= wall_now
                and reply.current_motor_angle_limit_max_vel.motor_num == 1
            ):
                mono_now = time.monotonic()
                with self.lock:
                    row = self.rows[arm.id]
                    if row["last_reply"] is not None and mono_now - row["last_reply"] > self.LINK_TIMEOUT_S:
                        self._lost(row, wall_now)
                    row["last_reply"] = mono_now
                    row["lost"] = False
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            self.stop_event.wait(min(0.005, remaining))
        with self.lock:
            row = self.rows[arm.id]
            if row["last_reply"] is None or time.monotonic() - row["last_reply"] > self.LINK_TIMEOUT_S:
                self._lost(row, time.time())

    def _run(self):
        try:
            while not self.stop_event.is_set():
                begin = time.monotonic()
                for arm in self.leaders:
                    if self.stop_event.is_set():
                        return
                    self._probe(arm)
                self.stop_event.wait(max(0, self.QUERY_INTERVAL_S - (time.monotonic() - begin)))
        except BaseException as exc:
            with self.lock:
                self.error = exc
            self.stop_event.set()

    def check(self):
        """Reject missing targets and lost links before either follower is sent a target."""
        problems = []
        with self.lock:
            if self.error is not None:
                raise PreparationNotReady(f"主臂链路查询失败：{self.error}") from self.error
            for arm in self.leaders:
                row = self.rows[arm.id]
                label = f"{arm.id}({arm.port})"
                mono_now, wall_now = time.monotonic(), time.time()
                if (
                    row["last_reply"] is None
                    or row["lost"]
                    or mono_now - row["last_reply"] > self.LINK_TIMEOUT_S
                ):
                    self._lost(row, wall_now)
                    problems.append(f"{label}: 只读链路查询未应答或超过0.5秒")
                for name, description in (("GetArmJointCtrl", "关节"), ("GetArmGripperCtrl", "夹爪")):
                    stamp = getattr(arm.bus.piper, name)().time_stamp
                    # The SDK receive thread may update a message during this check.
                    if not math.isfinite(stamp) or stamp <= 0 or stamp > time.time():
                        problems.append(f"{label}: 尚未收到有效{description}示教数据")
                    elif stamp < row["required_after"]:
                        problems.append(
                            f"{label}: 需要重新移动{description}，获取本次连接/中断后的示教数据"
                        )
        if problems:
            raise PreparationNotReady(
                "主臂示教未就绪："
                + "；".join(problems)
                + "。首次请轻动两只主臂及夹爪，再摆好保持静止；链路异常请检查连接。"
            )
