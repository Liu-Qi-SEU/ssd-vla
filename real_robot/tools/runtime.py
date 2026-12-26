"""Shared local paths and console logging for direct Python commands."""

import atexit
import datetime
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parents[1]
_logging_started = False
_console_progress_fd = None


def progress(text=""):
    """Overwrite the terminal status line; display failures must never interrupt control cleanup."""
    try:
        if _console_progress_fd is not None:
            os.write(_console_progress_fd, ("\r\x1b[2K" + text).encode("utf-8"))
        elif sys.stdout.isatty():
            print("\r\x1b[2K" + text, end="", flush=True)
    except (OSError, ValueError):
        pass


def setup(log_name=None):
    """Configure paths before importing robot/dataset libraries; never open hardware."""
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    paths = {
        "TMPDIR": "tmp",
        "XDG_CACHE_HOME": ".cache",
        "TORCH_HOME": ".cache/torch",
        "HF_HOME": ".cache/huggingface",
        "HF_LEROBOT_HOME": ".cache/huggingface/lerobot",
        "HF_LEROBOT_CALIBRATION": ".cache/huggingface/lerobot/calibration",
        "HF_HUB_CACHE": ".cache/huggingface/hub",
        "HF_DATASETS_CACHE": ".cache/huggingface/datasets",
        "MPLCONFIGDIR": ".cache/matplotlib",
    }
    for key, relative in paths.items():
        os.environ[key] = str(BASE / relative)
    for name in ("tmp", ".cache"):
        (BASE / name).mkdir(exist_ok=True)
    tempfile.tempdir = str(BASE / "tmp")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    for path in (str(BASE), str(BASE / ".vendor")):
        if path not in sys.path:
            sys.path.insert(0, path)
    if log_name:
        if importlib.metadata.version("lerobot") != "0.4.4":
            raise SystemExit("采集与部署需要 LeRobot 0.4.4；请先安装 real_robot/requirements.txt。")
        _start_logging(log_name)


def _start_logging(name):
    """Capture Python and native-library stdout/stderr while retaining console output."""
    global _logging_started, _console_progress_fd
    if _logging_started:
        return
    (BASE / "logs").mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    logfile = BASE / "logs" / f"{name}_{stamp}_{os.getpid()}.log"
    sys.stdout.flush()
    sys.stderr.flush()
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        # Ctrl+C belongs to Python's per-arm prompt. Keep the logging pipe alive.
        tee = subprocess.Popen(["tee", "--ignore-interrupts", "-a", str(logfile)], stdin=subprocess.PIPE)
    except BaseException:
        os.close(saved_out)
        os.close(saved_err)
        raise
    os.dup2(tee.stdin.fileno(), 1)
    os.dup2(tee.stdin.fileno(), 2)
    tee.stdin.close()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(line_buffering=True)
    _console_progress_fd = saved_out if os.isatty(saved_out) else None
    _logging_started = True

    def close_log():
        global _console_progress_fd
        _console_progress_fd = None
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(saved_out)
            os.close(saved_err)
        try:
            tee.wait(timeout=5)
        except subprocess.TimeoutExpired:
            tee.terminate()
            tee.wait(timeout=5)

    atexit.register(close_log)
    print(f"日志：{logfile}", flush=True)
