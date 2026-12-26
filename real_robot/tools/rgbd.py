"""Three RGB-D streams and lossless, frame-indexed depth sidecars."""

import json
import logging
from pathlib import Path
import threading
import time
import numpy as np


def intrinsics(profile):
    i = profile.as_video_stream_profile().get_intrinsics()
    return {
        "width": i.width,
        "height": i.height,
        "fx": i.fx,
        "fy": i.fy,
        "ppx": i.ppx,
        "ppy": i.ppy,
        "model": str(i.model),
        "coeffs": list(i.coeffs),
    }


class RGBDCamera:
    def __init__(self, name, cfg, *, with_depth=True):
        self.name = name
        self.cfg = cfg
        self.with_depth = with_depth
        self.serial = cfg["realsense"][name]["serial"]
        self.is_connected = False
        self.condition = threading.Condition()
        self.stop_event = threading.Event()
        self.latest = self.last_sample = self.error = None
        self.sequence = self.used_sequence = 0
        self.metadata = {}

    def connect(self, *, allow_reset=True):
        import pyrealsense2 as rs

        self.pipeline = rs.pipeline()
        c = rs.config()
        c.enable_device(self.serial)
        c.enable_stream(
            rs.stream.color, self.cfg["width"], self.cfg["height"], rs.format.rgb8, self.cfg["fps"]
        )
        if self.with_depth:
            c.enable_stream(
                rs.stream.depth,
                self.cfg["depth"]["width"],
                self.cfg["depth"]["height"],
                rs.format.z16,
                self.cfg["fps"],
            )
        self.config = c
        self.profile = profile = self.pipeline.start(c)
        self.is_connected = True
        try:
            try:
                self.pipeline.wait_for_frames(5000)
            except RuntimeError:
                if not allow_reset:
                    raise
                logging.warning(
                    "%s: startup timeout; resetting this camera once (serial %s)", self.name, self.serial
                )
                self.pipeline.stop()
                self.is_connected = False
                device = profile.get_device()
                if device.get_info(rs.camera_info.serial_number) != self.serial:
                    raise RuntimeError("Camera identity mismatch before reset")
                device.hardware_reset()
                time.sleep(4)
                self.pipeline = rs.pipeline()
                self.profile = profile = self.pipeline.start(c)
                self.is_connected = True
                self.pipeline.wait_for_frames(5000)
            # Let the depth clock/exposure settle before frames reach the dataset.
            deadline = time.monotonic() + 1.2
            while time.monotonic() < deadline:
                self.pipeline.wait_for_frames(5000)
            color = profile.get_stream(rs.stream.color)
            self.metadata = {
                "serial": self.serial,
                "color_intrinsics": intrinsics(color),
                "fps": self.cfg["fps"],
                "color_format": "RGB8",
            }
            if self.with_depth:
                depth = profile.get_stream(rs.stream.depth)
                extrinsics = depth.get_extrinsics_to(color)
                self.metadata.update(
                    depth_scale_m=profile.get_device().first_depth_sensor().get_depth_scale(),
                    depth_intrinsics=intrinsics(depth),
                    depth_to_color={
                        "rotation": list(extrinsics.rotation),
                        "translation_m": list(extrinsics.translation),
                    },
                    aligned_to_color=False,
                    depth_format="Z16",
                )
            self.thread = threading.Thread(target=self._reader, name=f"rgbd-{self.name}", daemon=False)
            self.thread.start()
        except BaseException:
            try:
                if self.is_connected:
                    self.pipeline.stop()
            except RuntimeError as exc:
                logging.warning("%s: camera cleanup after startup failure: %s", self.name, exc)
            finally:
                self.is_connected = False
            raise

    def _reader(self):
        try:
            while not self.stop_event.is_set():
                frames = self.pipeline.wait_for_frames(5000)
                color = frames.get_color_frame()
                depth = frames.get_depth_frame() if self.with_depth else None
                if not color or (self.with_depth and not depth):
                    continue
                sample = {
                    "rgb": np.asanyarray(color.get_data()).copy(),
                    "color_timestamp_ms": color.get_timestamp(),
                    "color_frame_number": color.get_frame_number(),
                    "host_time_s": time.time(),
                    "host_monotonic_s": time.monotonic(),
                }
                self.metadata["color_timestamp_domain"] = str(color.get_frame_timestamp_domain())
                if self.with_depth:
                    sample.update(
                        depth=np.asanyarray(depth.get_data()).copy(),
                        depth_timestamp_ms=depth.get_timestamp(),
                        depth_frame_number=depth.get_frame_number(),
                    )
                    self.metadata["depth_timestamp_domain"] = str(depth.get_frame_timestamp_domain())
                with self.condition:
                    self.latest = sample
                    self.sequence += 1
                    self.condition.notify_all()
        except Exception as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def async_read(self):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.error is not None or self.sequence > self.used_sequence, timeout=6
            )
            if self.error is not None:
                raise RuntimeError(f"{self.name}: RGB-D read failed: {self.error}") from self.error
            if not ready or self.latest is None or time.monotonic() - self.latest["host_monotonic_s"] > 1:
                raise RuntimeError(f"{self.name}: RGB-D frame timeout")
            self.used_sequence = self.sequence
            self.last_sample = self.latest
            return self.last_sample["rgb"]

    def disconnect(self):
        if not self.is_connected:
            return
        self.stop_event.set()
        self.thread.join(timeout=3)
        try:
            self.pipeline.stop()
        except RuntimeError as exc:
            if "stop() cannot be called before start()" not in str(exc):
                raise
            logging.warning("%s: stream already stopped: %s", self.name, exc)
        finally:
            self.thread.join(timeout=3)
            self.is_connected = False
        if self.thread.is_alive():
            raise RuntimeError(f"{self.name}: camera thread did not stop")


def make_cameras(cfg, *, with_depth=True):
    if set(cfg["realsense"]) != set(cfg["cameras"]):
        raise ValueError("Every RGB camera must have a matching RGB-D serial")
    return {name: RGBDCamera(name, cfg, with_depth=with_depth) for name in cfg["cameras"]}


class DepthWriter:
    """One lossless HDF5 file per episode, mapped to LeRobot episode/frame_index."""

    FIELDS = {
        "color_timestamp_ms": "f8",
        "depth_timestamp_ms": "f8",
        "host_time_s": "f8",
        "host_monotonic_s": "f8",
        "color_frame_number": "i8",
        "depth_frame_number": "i8",
    }

    def __init__(self, root, cams):
        self.folder = Path(root) / "depth"
        self.folder.mkdir()
        self.cams = cams
        self.file = None
        self.count = 0
        manifest = {
            "format": "hdf5_lzf_uint16",
            "indexing": "episode_XXXXXX.h5, row = LeRobot frame_index",
            "distance": "depth_uint16 * depth_scale_m gives meters; zero means invalid",
            "synchronization": "per-camera SDK frameset; no cross-camera hardware synchronization",
            "cameras": {name: cam.metadata for name, cam in cams.items()},
        }
        (self.folder / "manifest.json").write_text(json.dumps(manifest, indent=2))

    def begin(self, episode):
        import h5py

        if self.file is not None:
            raise RuntimeError("Previous depth episode is still open")
        self.final = self.folder / f"episode_{episode:06d}.h5"
        self.partial = self.final.with_suffix(".h5.partial")
        if self.final.exists() or self.partial.exists():
            raise FileExistsError(self.final)
        self.file = h5py.File(self.partial, "x")
        self.file.attrs["episode_index"] = episode
        self.file.attrs["complete"] = False
        self.count = 0
        for name, cam in self.cams.items():
            i = cam.metadata["depth_intrinsics"]
            h, w = i["height"], i["width"]
            group = self.file.create_group(name)
            group.attrs["depth_scale_m"] = cam.metadata["depth_scale_m"]
            group.create_dataset(
                "depth",
                shape=(0, h, w),
                maxshape=(None, h, w),
                dtype="u2",
                chunks=(1, h, w),
                compression="lzf",
            )
            for key, dtype in {"frame_index": "i8", **self.FIELDS}.items():
                group.create_dataset(key, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(256,))

    def append(self):
        if self.file is None:
            raise RuntimeError("Depth episode not started")
        # Validate all streams before writing any part of this sample.
        samples = {name: cam.last_sample for name, cam in self.cams.items()}
        for name, sample in samples.items():
            if (
                sample is None
                or sample["depth"].dtype != np.uint16
                or sample["depth"].shape != self.file[name]["depth"].shape[1:]
            ):
                raise RuntimeError(f"{name}: missing or invalid raw depth")
        for name, sample in samples.items():
            group = self.file[name]
            for key, data in group.items():
                data.resize(self.count + 1, axis=0)
                data[self.count] = self.count if key == "frame_index" else sample[key]
        self.count += 1

    def commit(self, expected_frames):
        if self.file is None or self.count != expected_frames:
            raise RuntimeError(f"Depth/RGB count mismatch: {self.count} vs {expected_frames}")
        self.file.attrs["frame_count"] = self.count
        self.file.attrs["complete"] = True
        self.close()
        self.partial.rename(self.final)

    def discard(self):
        if self.file is not None:
            self.close()
            self.partial.unlink()

    def close(self):
        if self.file is not None:
            self.file.flush()
            self.file.close()
            self.file = None


def verify_depth(root, episode_counts):
    import h5py

    folder = Path(root) / "depth"
    if not folder.exists():
        return
    manifest = json.loads((folder / "manifest.json").read_text())
    expected_files = {f"episode_{ep:06d}.h5" for ep in episode_counts}
    if {p.name for p in folder.glob("*.h5")} != expected_files:
        raise RuntimeError("Depth files do not match saved RGB episodes")
    for ep, count in episode_counts.items():
        with h5py.File(folder / f"episode_{ep:06d}.h5", "r") as f:
            assert (
                f.attrs["complete"] and f.attrs["episode_index"] == ep and f.attrs["frame_count"] == count
            )
            assert set(f.keys()) == set(manifest["cameras"])
            for name in f:
                group = f[name]
                meta = manifest["cameras"][name]
                assert group["depth"].shape == (
                    count,
                    meta["depth_intrinsics"]["height"],
                    meta["depth_intrinsics"]["width"],
                )
                assert group["depth"].dtype == np.uint16 and group.attrs["depth_scale_m"] > 0
                assert np.array_equal(group["frame_index"][:], np.arange(count))
                for key in DepthWriter.FIELDS:
                    assert len(group[key]) == count and np.isfinite(group[key][:]).all()
                for index in range(count):
                    group["depth"][index]  # Decode every compressed chunk, not just its header.
                print(f"{name} depth: {count} lossless uint16 frames (episode {ep})")
    if list(folder.glob("*.partial")):
        print("WARNING: incomplete depth episode files retained for inspection")
