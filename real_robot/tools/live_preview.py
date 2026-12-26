"""On-demand RGB thumbnails for the workbench, isolated from recording and control."""

import base64
import fcntl
import io
import json
import logging
import os
from pathlib import Path
import re
import socket
import threading
import time

KINDS = {"live", "collect", "shadow", "execute"}
IDLE_SECONDS = 15
MAX_AGE = 1.0


def address(job_id):
    if not re.fullmatch("[0-9a-f]{24}", job_id):
        raise ValueError("Invalid preview job")
    return Path("/tmp") / f"piper-live-{os.getuid()}-{job_id}" / "rgb.sock"


def read_preview(job, job_id):
    if not (job and job.id == job_id and job.info["running"] and job.kind in KINDS):
        return {"state": "ended"}
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(0.65)
            client.connect(str(address(job.id)))
            with client.makefile("rb") as stream:
                data = json.loads(stream.readline(2_000_000))
        now = time.monotonic()
        frames = {}
        for name, item in data["frames"].items():
            age = now - item["stamp"]
            if 0 <= age < MAX_AGE:
                frames[name] = dict(jpeg=item["jpeg"], age_ms=round(age * 1000))
        if not job.info["running"]:
            return {"state": "ended"}
        return dict(state="ready", cameras=data["cameras"], frames=frames, info=data["info"])
    except (OSError, ValueError, KeyError, TypeError):
        return {"state": "waiting"}


class LivePreview:
    def __init__(self, cameras):
        self.cameras = cameras
        self.info = {}
        self.stop = threading.Event()
        self.thread = None
        self.last_view = time.monotonic()

    def start(self):
        job_id = os.environ.get("PIPER_JOB_ID", "")
        if not job_id:
            return
        try:
            self.path = address(job_id)
            thread = threading.Thread(target=self._run, name="web-preview", daemon=True)
            thread.start()
            self.thread = thread
        except (OSError, RuntimeError, ValueError):
            logging.exception("网页预览不可用")

    def update(self, phase, *, started=None, **fields):
        self.info = dict(phase=phase, started=started, **fields)

    def snapshot(self):
        from PIL import Image

        info = self.info.copy()
        start = info.pop("started", None)
        if start is not None:
            info["elapsed"] = int(time.monotonic() - start)
        frames = {}
        for name, cam in self.cameras.items():
            # Only retain a reference under the lock. The RGBD reader replaces its
            # arrays every frame. Never consume async_read() or touch last_sample.
            with cam.condition:
                sample = cam.latest if cam.error is None else None
            if sample is None or not 0 <= time.monotonic() - sample["host_monotonic_s"] < MAX_AGE:
                continue
            image = Image.fromarray(sample["rgb"])
            image.thumbnail((480 if name == "cam3" else 320, 360), Image.Resampling.BILINEAR)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=72)
            frames[name] = dict(
                stamp=sample["host_monotonic_s"],
                jpeg=base64.b64encode(buffer.getvalue()).decode("ascii"),
            )
        return dict(info=info, frames=frames, cameras=list(self.cameras))

    def _run(self):
        try:
            self.path.parent.mkdir(mode=0o700)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
                    listener.bind(str(self.path))
                    listener.listen(5)
                    listener.settimeout(0.2)
                    last = None
                    while not self.stop.is_set():
                        try:
                            client, _ = listener.accept()
                        except socket.timeout:
                            continue
                        with client:
                            self.last_view = time.monotonic()
                            if last is None or self.last_view - last >= 0.15:
                                packet = json.dumps(self.snapshot(), ensure_ascii=False).encode() + b"\n"
                                last = self.last_view
                            try:
                                client.settimeout(0.3)
                                client.sendall(packet)
                            except OSError:
                                pass
            finally:
                self.path.unlink(missing_ok=True)
                self.path.parent.rmdir()
        except Exception:
            logging.exception("网页预览已停止")
        finally:
            self.stop.set()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join(timeout=1)


def main():
    base = Path(__file__).resolve().parents[1]
    (base / "tmp").mkdir(exist_ok=True)
    with (base / "tmp/deploy.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("采集机正在使用相机或机械臂，请等采集、评测或检查结束再取景。") from None
        # Workbench stops this reader and waits for USB release before starting
        # a camera task. Do not retain the robot control lock for RGB viewing.
        if os.environ.get("PIPER_JOB_ID"):
            fcntl.flock(lock, fcntl.LOCK_UN)
        run_preview(base)


def run_preview(base):
    from tools.rgbd import make_cameras

    config = json.loads((base / "config.json").read_text())
    cams = make_cameras(config, with_depth=False)
    preview = LivePreview(cams)
    preview.update("取景预览")
    address(os.environ["PIPER_JOB_ID"])
    try:
        for cam in cams.values():
            cam.connect(allow_reset=False)
        preview.last_view = time.monotonic()
        preview.start()
        print("正在预览三路相机。采集或评测开始时自动交接相机。", flush=True)
        while not preview.stop.wait(0.3):
            if time.monotonic() - preview.last_view >= IDLE_SECONDS:
                print("无人观看，自动结束预览。")
                break
        if preview.stop.is_set():
            raise RuntimeError("网页预览不可用")
    except KeyboardInterrupt:
        print("结束预览。")
    finally:
        preview.close()
        for cam in cams.values():
            try:
                cam.disconnect()
            except Exception:
                logging.exception("相机关闭失败")


if __name__ == "__main__":
    main()
