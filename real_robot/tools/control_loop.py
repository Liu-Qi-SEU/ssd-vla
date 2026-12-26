"""Periodic arm I/O, independent of camera reads and disk writes. No hardware imports."""

import json
import threading
import time
from pathlib import Path
import numpy as np


class ControlLoop:
    def __init__(self, step, hz=30, max_gap_s=0.2, recorder_timeout_s=0.5):
        if hz <= 0 or max_gap_s <= 1 / hz or recorder_timeout_s <= 0:
            raise ValueError("Invalid control timing settings")
        self.step = step
        self.period = 1 / hz
        self.max_gap_s = max_gap_s
        self.recorder_timeout_s = recorder_timeout_s
        self.stop_event = threading.Event()
        self.condition = threading.Condition()
        self.error = None
        self.records = []
        self.heartbeat = time.monotonic()
        self.thread = None

    def start(self):
        self.heartbeat = time.monotonic()
        self.thread = threading.Thread(target=self._run, name="piper-control", daemon=False)
        self.thread.start()
        with self.condition:
            ready = self.condition.wait_for(lambda: self.records or self.error, timeout=2)
        if not ready:
            self.stop()
            raise RuntimeError("Control startup timed out")
        self.check()
        return self

    def ping(self):
        self.heartbeat = time.monotonic()
        self.check()

    def check(self):
        if self.error is not None:
            raise RuntimeError(f"Control stopped: {self.error}") from self.error

    def _run(self):
        next_tick = time.monotonic()
        previous = None
        try:
            while not self.stop_event.is_set():
                if self.stop_event.wait(max(0, next_tick - time.monotonic())):
                    break
                now = time.monotonic()
                if now - self.heartbeat > self.recorder_timeout_s:
                    raise RuntimeError("Recorder stalled; stopped sending targets")
                if previous is not None and now - previous > self.max_gap_s:
                    raise RuntimeError("Control deadline gap exceeded; no catch-up burst sent")
                sample = self.step()
                if len(sample) == 2:
                    state, action = sample
                    requested = action
                elif len(sample) == 3:
                    state, action, requested = sample
                else:
                    raise ValueError("Control step must return state, action[, requested_action]")
                state, action = np.array(state, copy=True), np.array(action, copy=True)
                requested = np.array(requested, copy=True)
                if (
                    requested.shape != action.shape
                    or not np.isfinite(state).all()
                    or not np.isfinite(action).all()
                    or not np.isfinite(requested).all()
                ):
                    raise RuntimeError("Non-finite control sample")
                done = time.monotonic()
                with self.condition:
                    self.records.append((now, done, state, action, requested))
                    self.condition.notify_all()
                previous = now
                # Do not burst old commands when a tick overruns its period.
                next_tick = max(
                    next_tick + self.period,
                    done + self.period if done > next_tick + self.period else next_tick + self.period,
                )
        except BaseException as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()
            self.stop_event.set()

    def snapshot(self):
        self.check()
        with self.condition:
            if not self.records:
                raise RuntimeError("No control sample")
            tick = len(self.records) - 1
            stamp, done, state, action, _ = self.records[tick]
        if time.monotonic() - done > self.max_gap_s:
            raise RuntimeError("Control snapshot stale")
        return state.copy(), action.copy(), tick

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2)
            if self.thread.is_alive():
                raise RuntimeError("Arm I/O did not stop; use local hardware stop")

    def freeze_report(self, frame_ticks, start_tick=0):
        """Freeze one completed recording window while the sender may keep running."""
        with self.condition:
            stop_tick = len(self.records)
            ticks = np.asarray(frame_ticks, dtype=np.int64)
            if (
                not 0 <= start_tick <= stop_tick
                or ticks.ndim != 1
                or (len(ticks) and (ticks.min() < start_tick or ticks.max() >= stop_tick))
            ):
                raise ValueError("Frame ticks outside frozen control window")
            records = [
                (a, b, c.copy(), d.copy(), e.copy()) for a, b, c, d, e in self.records[start_tick:stop_tick]
            ]
            error = str(self.error) if self.error else None
        return {
            "records": records,
            "frame_ticks": ticks - start_tick,
            "source_tick_start": start_tick,
            "source_tick_stop": stop_tick,
            "error": error,
        }

    def write_report(self, folder, frame_ticks, *, snapshot=None):
        if snapshot is None:
            if self.thread is not None and self.thread.is_alive():
                raise RuntimeError("Stop control or explicitly freeze a report before writing")
            snapshot = self.freeze_report(frame_ticks)
        records = snapshot["records"]
        frame_ticks = snapshot["frame_ticks"]
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        name = f"attempt_{time.time_ns()}"
        starts = np.array([r[0] for r in records])
        finishes = np.array([r[1] for r in records])
        states = np.array([r[2] for r in records])
        actions = np.array([r[3] for r in records])
        requested = np.array([r[4] for r in records])
        gaps = np.diff(starts)
        report = {
            "control_ticks": len(starts),
            "recorded_frames": len(frame_ticks),
            "target_hz": 1 / self.period,
            "error": snapshot["error"],
            "source_tick_start": snapshot["source_tick_start"],
            "source_tick_stop": snapshot["source_tick_stop"],
            "gap_ms_p50_p95_max": (np.quantile(gaps, [0.5, 0.95, 1]) * 1000).tolist() if len(gaps) else [],
            "actual_hz": (len(starts) - 1) / (starts[-1] - starts[0]) if len(starts) > 1 else 0,
            "clock": "host monotonic seconds; matches depth host_monotonic_s",
            "frame_tick_mapping": "frame_ticks[i] indexes the exact state/action stored in recording frame i",
        }
        if len(actions) > 1:
            report["max_target_step_per_axis"] = np.max(np.abs(np.diff(actions, axis=0)), axis=0).tolist()
            report["max_requested_step_per_axis"] = np.max(
                np.abs(np.diff(requested, axis=0)), axis=0
            ).tolist()
            report["max_following_error_per_axis"] = np.max(np.abs(actions - states), axis=0).tolist()
        np.savez_compressed(
            folder / (name + ".npz"),
            control_start_s=starts,
            control_end_s=finishes,
            state=states,
            action=actions,
            requested_action=requested,
            frame_ticks=np.asarray(frame_ticks, dtype=np.int64),
        )
        (folder / (name + ".json")).write_text(json.dumps(report, indent=2))
        return report
