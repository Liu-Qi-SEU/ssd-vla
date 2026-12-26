"""Export one synchronized observation from a local dual-Piper recording. No CAN."""

import argparse
import json
from pathlib import Path
import subprocess
import numpy as np


def export(episode, frame, output):
    meta = json.loads((episode / "episode.json").read_text())
    capture = json.loads((episode / "capture_config.json").read_text())
    if not meta["complete"] or not 0 <= frame < meta["frames"]:
        raise ValueError("录制未完成或帧号越界")
    if (capture["fps"], capture["width"], capture["height"]) != (15, 640, 480):
        raise ValueError("需要 640×480、15 Hz 三路录制")
    (control,) = (episode / "control").glob("*.npz")
    with np.load(control, allow_pickle=False) as data:
        ticks = data["frame_ticks"]
        if len(ticks) != meta["frames"] or np.any(np.diff(ticks) <= 0) or ticks[0] < 0:
            raise ValueError("录制同步索引无效")
        state = data["state"][ticks[frame]]
    images = {}
    for cam in ("cam3", "cam2", "cam1"):
        video = episode / "videos" / cam / "chunk-000/file-000.mp4"
        rgb = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "1",
                "-i",
                str(video),
                "-threads",
                "1",
                "-vf",
                f"select=eq(n\\,{frame})",
                "-frames:v",
                "1",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
        )
        images[cam] = np.frombuffer(rgb, np.uint8).reshape(480, 640, 3)
    with output.open("xb") as f:
        np.savez_compressed(f, joints=state, prompt=meta["task"], **images)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episode", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--frame", type=int, default=0)
    args = p.parse_args()
    export(args.episode, args.frame, args.output)
