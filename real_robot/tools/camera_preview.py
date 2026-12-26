"""Optional GUI process using snapshots of the recorder's existing RGB streams."""

import logging
import argparse
import fcntl
import mmap
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
import os
import threading
import time

import numpy as np


def _show(buffer, lock, stop, names, width, height):
    # Keep GUI calls on this process's main thread, including during input().
    import cv2

    frames = np.frombuffer(buffer, dtype=np.uint8).reshape(len(names), height, width, 3)
    title = "Camera preview (Esc: close preview)"
    stacked = len(names) == 3 and set(names) == {"cam1", "cam2", "cam3"}
    tile_height = round(height * 480 / width)
    labels = {"cam3": "cam3 - Head", "cam2": "cam2 - Left arm", "cam1": "cam1 - Right arm"}
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 960 if stacked else 480 * len(names), tile_height * (2 if stacked else 1))
        announced = False
        while not stop.is_set():
            with lock:
                snapshot = frames.copy()
            tiles = []
            now = time.monotonic()
            for name, frame in zip(names, snapshot):
                tile = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                tile = cv2.resize(tile, (480, tile_height))
                cv2.putText(
                    tile, labels.get(name, name), (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )
                tiles.append(tile)
            if stacked:
                views = dict(zip(names, tiles))
                h, w = views["cam3"].shape[:2]
                canvas = np.zeros((h * 2, w * 2, 3), dtype=np.uint8)
                canvas[:h, w // 2 : w // 2 + w] = views["cam3"]
                canvas[h:, :w] = views["cam2"]
                canvas[h:, w:] = views["cam1"]
            else:
                canvas = np.concatenate(tiles, axis=1)
            cv2.imshow(title, canvas)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if not announced:
                print("三路相机预览窗口已就绪；Esc/q 或关闭窗口仅关闭预览。", flush=True)
                announced = True
            stop.wait(max(0, 0.1 - (time.monotonic() - now)))
    except Exception:
        logging.exception("相机预览已关闭；采集继续")
    finally:
        stop.set()
        cv2.destroyAllWindows()


class _FileLock:
    """Separate open file descriptions in parent/child make flock synchronize them."""

    def __init__(self, fd):
        self.fd = fd

    def acquire(self, blocking=True):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            return True
        except BlockingIOError:
            return False

    def release(self):
        fcntl.flock(self.fd, fcntl.LOCK_UN)

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *args):
        self.release()


class CameraPreview:
    def __init__(self, cameras, width, height):
        self.cameras = cameras
        self.width, self.height = width, height
        self.stop = threading.Event()
        self.file = tempfile.TemporaryFile()
        self.file.truncate(len(cameras) * height * width * 3)
        self.buffer = mmap.mmap(self.file.fileno(), 0)
        self.lock = _FileLock(self.file.fileno())
        self.frames = np.ndarray((len(cameras), height, width, 3), dtype=np.uint8, buffer=self.buffer)
        self.process = None
        self.thread = None

    def start(self):
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            logging.warning("没有桌面显示环境，跳过相机预览；采集继续")
            return
        try:
            # Executing this file avoids spawn re-importing record_rgbd and its
            # dependencies, which can hang Qt's namedWindow on this workstation.
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    "--buffer-fd",
                    str(self.file.fileno()),
                    "--width",
                    str(self.width),
                    "--height",
                    str(self.height),
                    "--names",
                    *self.cameras,
                ],
                pass_fds=(self.file.fileno(),),
            )
            self.thread = threading.Thread(target=self._update, name="preview-snapshots", daemon=True)
            self.thread.start()
        except Exception:
            self.close()
            logging.exception("无法启动相机预览；采集继续")

    def _update(self):
        try:
            while not self.stop.is_set() and self.process.poll() is None:
                samples = []
                for cam in self.cameras.values():
                    # Never call async_read(): it consumes the recording sequence.
                    with cam.condition:
                        sample = cam.latest
                        error = cam.error
                    samples.append(sample if error is None else None)
                if self.lock.acquire(False):
                    try:
                        for frame, sample in zip(self.frames, samples):
                            if sample is None or time.monotonic() - sample["host_monotonic_s"] > 1:
                                frame.fill(0)
                            else:
                                frame[:] = sample["rgb"]
                    finally:
                        self.lock.release()
                self.stop.wait(0.1)
        except Exception:
            logging.exception("相机预览更新失败；采集继续")
        finally:
            self.stop.set()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=1)
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        self.frames = None
        self.buffer.close()
        self.file.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--buffer-fd", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--names", nargs="+", required=True)
    args = parser.parse_args()
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    # Reopen rather than dup: flock must use an independent file description.
    with open(f"/proc/self/fd/{args.buffer_fd}", "r+b", buffering=0) as source:
        with mmap.mmap(source.fileno(), 0) as buffer:
            _show(buffer, _FileLock(source.fileno()), stop, args.names, args.width, args.height)


if __name__ == "__main__":
    main()
