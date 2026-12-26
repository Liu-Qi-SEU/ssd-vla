"""One independent raw episode; hidden until every writer closes successfully."""

import json
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tools.rgbd import DepthWriter


class EpisodeStorage:
    def __init__(self, batch_root, number):
        if number < 1:
            raise ValueError("Episode directory numbers start at 1")
        self.number = number
        parent = Path(batch_root) / "episodes"
        self.root = parent / f"episode_{number:06d}"
        self.pending = parent / f".episode_{number:06d}.partial"
        if self.root.exists() or self.pending.exists():
            raise FileExistsError(f"Episode already exists: {self.root}")
        self.dataset = self.depth = None
        self.rejected = None
        self.finalized = self.images_stopped = self.committed = False

    def open(self, cfg, features, cams):
        # The owner exists before this method runs, including in a worker.
        # Register each resource immediately so cancellation can close it.
        if self.dataset is not None:
            raise RuntimeError("Episode storage already opened")
        self.pending.parent.mkdir(parents=True, exist_ok=True)
        self.dataset = LeRobotDataset.create(
            repo_id=f"local/piper_episode_{self.number:06d}",
            root=self.pending,
            fps=cfg["fps"],
            features=features,
            robot_type="piper_dual",
            use_videos=True,
            metadata_buffer_size=1,
            image_writer_threads=4,
        )
        self.depth = DepthWriter(self.pending, cams)
        (self.pending / "capture_config.json").write_text(json.dumps(cfg, indent=2))

    def close(self):
        """Close all writers; propagate any error so it cannot become a commit."""
        errors = []
        if self.depth is not None:
            try:
                self.depth.close()
            except BaseException as exc:
                errors.append(exc)
        if self.dataset is not None:
            if not self.finalized:
                try:
                    self.dataset.finalize()
                    self.finalized = True
                except BaseException as exc:
                    errors.append(exc)
            if not self.images_stopped:
                try:
                    self.dataset.stop_image_writer()
                    self.images_stopped = True
                except BaseException as exc:
                    errors.append(exc)
        if errors:
            raise errors[0]

    def reject(self, attempt):
        """Close and archive an unaccepted attempt outside the training episodes."""
        if type(attempt) is not int or attempt < 1:
            raise ValueError("Attempt numbers start at 1")
        if self.committed or self.rejected is not None or self.dataset is None:
            raise RuntimeError("Only an open, unpublished attempt can be rejected")
        destination = (
            self.root.parent.parent
            / "rejected"
            / (f"episode_{self.number:06d}_attempt_{attempt:03d}.partial")
        )
        if destination.exists():
            raise FileExistsError(destination)
        self.close()
        destination.parent.mkdir(parents=True, exist_ok=True)
        self.pending.rename(destination)
        self.rejected = destination
        return destination

    def commit(self, count, task):
        if self.committed or self.finalized or self.dataset is None or self.depth is None:
            raise RuntimeError("Episode is not open for commit")
        if count < 1 or self.dataset.episode_buffer["size"] != count:
            raise ValueError("Cannot commit an empty or mismatched episode")
        if not isinstance(task, str) or not task.strip() or task == "[PENDING MANUAL PROMPT]":
            raise ValueError("A nonempty final task is required before commit")
        # LeRobot constructs its task table and task_index from this buffer at save time.
        self.dataset.episode_buffer["task"] = [task] * count
        self.dataset.save_episode(parallel_encoding=False)
        self.depth.commit(count)
        self.close()
        info = json.loads((self.pending / "meta/info.json").read_text())
        if info["total_episodes"] != 1 or info["total_frames"] != count:
            raise ValueError("Finalized episode metadata does not match recorded frames")
        # Control data is needed for timestamp conversion, and must move with RGB-D.
        traces = list((self.pending / "control").glob("*.npz"))
        if len(traces) != 1 or not traces[0].with_suffix(".json").is_file():
            raise ValueError("Expected exactly one completed control trace")
        report = json.loads(traces[0].with_suffix(".json").read_text())
        if report.get("error") or report.get("recorded_frames") != count:
            raise ValueError("Control trace is incomplete or reports an error")
        if not (self.pending / "depth/episode_000000.h5").is_file():
            raise ValueError("Missing completed depth file")
        marker = {
            "format": "piper_episode_v1",
            "complete": True,
            "batch_episode": self.number,
            "episode_index": 0,
            "frames": count,
            "task": task,
        }
        (self.pending / "episode.json").write_text(json.dumps(marker, ensure_ascii=False, indent=2))
        if self.root.exists():
            raise FileExistsError(self.root)
        self.pending.rename(self.root)
        self.committed = True
        return self.root
