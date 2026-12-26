"""Local SSD-VLA prediction protocol shared with the dual-Piper station."""

import io
import struct
from http.client import HTTPConnection, IncompleteRead
import json
import time
import numpy as np
from geometry import check_decoding

CONTRACT = "piper_x_flange_per_arm_base_adjacent_xyz_local_rotvec_v1"
SPEC = dict(
    piper_contract=CONTRACT,
    action_hz=15,
    chunk_size=25,
    camera_mapping={"cam3": "cam_high", "cam2": "cam_left_wrist", "cam1": "cam_right_wrist"},
    cameras=["cam3", "cam2", "cam1"],
    arm_order=["follower2", "follower1"],
    units="base xyz delta (m), local rotation vector (rad), absolute gripper [0,1]",
    gripper_range_raw=100000,
    dimension=14,
    capability="shadow_only",
)


class TransportError(RuntimeError):
    """A transient transport failure, never a model contract refusal."""


def request(port, body=None):
    # Metadata requires no inference. A listening ssh process can be stalled.
    conn = HTTPConnection("127.0.0.1", port, timeout=8 if body is None else 120)
    try:
        if body is None:
            conn.request("GET", "/metadata")
        else:
            conn.request("POST", "/shadow", body)
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            # The running server reports a socket timeout as HTTP 400.
            # Only retry the precise timeout response, never arbitrary 400s.
            if body is not None and (response.status, data) in (
                (400, b'{"error": "timed out"}'),
                (408, b'{"error": "request_body_timeout"}'),
            ):
                raise TransportError("服务端请求超时，未收到预测")
            raise RuntimeError(data.decode(errors="replace"))
        return json.loads(data)
    except (OSError, IncompleteRead) as exc:
        endpoint = "模型元数据" if body is None else "推理"
        raise TransportError(
            f"本机 {port} 端口的{endpoint}请求失败（{exc}）。请核对本机模型服务端口 {port} 的服务状态。"
        ) from exc
    finally:
        conn.close()


def fresh_rgb(cams):
    """Exclude frames already queued when this observation was requested."""
    requested = time.monotonic()
    images, stamps, frame_numbers, skipped = {}, {}, {}, {}
    for name, camera in cams.items():
        skipped[name] = 0
        while True:
            rgb = camera.async_read()
            frame = camera.last_sample
            stamp = float(frame["host_monotonic_s"])
            now = time.monotonic()
            if not np.isfinite(stamp) or stamp > now:
                raise ValueError(f"{name} RGB 接收时间无效")
            if stamp > requested:
                break
            if now - requested > 0.25:
                raise ValueError(f"{name} RGB 未更新，无法取得观测请求后的图像")
            skipped[name] += 1
        images[name] = rgb
        stamps[name] = stamp
        frame_numbers[name] = int(frame["color_frame_number"])
    return images, dict(
        rgb_request_monotonic_s=requested,
        rgb_received_monotonic_s=stamps,
        rgb_frame_numbers=frame_numbers,
        rgb_skipped_queued=skipped,
        oldest_rgb_monotonic_s=min(stamps.values()),
    )


def live_reader(stack, meta, fk, *, devices=None, extrapolate_joint_feedback=False):
    import fcntl
    from common import BASE
    from feedback import feedback
    from piper_dual import PiperFollower, PiperFollowerConfig
    from geometry import link6
    from tools.rgbd import make_cameras

    lock = stack.enter_context((BASE / "tmp/deploy.lock").open("a"))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("采集机正在取景、采集或评测，请先结束占用设备的程序。") from exc
    cfg = json.loads((BASE / "config.json").read_text())
    ports = [p["follower"] for p in cfg["pairs"]]
    if (
        ports != ["can_follower1", "can_follower2"]
        or (cfg["width"], cfg["height"], cfg["fps"]) != (640, 480, 15)
        or {k: v["serial"] for k, v in cfg["realsense"].items()} != meta["camera_serials"]
    ):
        raise ValueError("现场接口、帧率或相机序列号不匹配")
    # The trained policy consumes RGB only. Do not compete with the three
    # color streams for USB bandwidth by enabling unused depth streams.
    cams = make_cameras(cfg, with_depth=False)
    for name, cam in cams.items():
        try:
            cam.connect(allow_reset=False)
        except RuntimeError as exc:
            raise RuntimeError(f"{name} ({cam.serial}) RGB 开流失败：{exc}") from exc
        stack.callback(cam.disconnect)
    arms = []
    for i, port in enumerate(ports, 1):
        arm = PiperFollower(
            PiperFollowerConfig(id=f"follower{i}", port=port, cameras={}, gripper_range_raw=100000)
        )
        # Live inference reads an already configured station, including on preview.
        arm.bus.connect(piper_init=False)
        stack.callback(arm.bus.disconnect, disable_torque=False)
        arms.append(arm)

    if devices is not None:
        devices.extend(arms)

    last_numbers = {}

    def read():
        images, timing = fresh_rgb(cams)
        for name, number in timing["rgb_frame_numbers"].items():
            if name in last_numbers and number <= last_numbers[name]:
                raise ValueError(f"{name} 相机帧号未更新：{last_numbers[name]} → {number}")
            last_numbers[name] = number
        q = feedback(
            arms,
            require_enabled=False,
            extrapolate_joint_feedback=extrapolate_joint_feedback,
        )
        age = time.monotonic() - timing["oldest_rgb_monotonic_s"]
        if not np.isfinite(age) or age < 0:
            raise ValueError("相机帧时间无效")
        # The deployment loop handles a delayed, advancing frame against its
        # trial deadline. Standalone shadow inference has no retry budget.
        if devices is None and age > 0.25:
            raise ValueError("相机帧过期")
        return (
            images,
            link6(
                q,
                fk,
                commanded=False,
                allow_outside_feedback=extrapolate_joint_feedback,
            ),
            None,
            dict(joints=q.tolist(), oldest_rgb_age_s=age, **timing),
        )

    read.cameras = cams
    return read


def evaluate(args, meta, sample):
    from PIL import Image

    images, state, goals, src = sample
    state = state.astype(np.float32)
    header = dict(task=args.task, state=state.tolist(), service_id=meta["service_id"])
    body = json.dumps(header, allow_nan=False).encode()
    encoded = []
    for cam in SPEC["cameras"]:
        rgb = images[cam]
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{cam} RGB 格式错误")
        image = Image.fromarray(rgb).resize((224, 224), Image.Resampling.LANCZOS)
        if meta.get("webp"):
            buf = io.BytesIO()
            image.save(buf, format="WEBP", lossless=True, method=0)
            encoded.append(buf.getvalue())
        else:
            body += image.tobytes()
    if encoded:
        body = b"RWP1" + struct.pack(">3I", *map(len, encoded)) + b"".join(encoded) + body
    started = time.monotonic()
    result = request(args.port, body)
    result.update(request_bytes=len(body), round_trip_s=time.monotonic() - started)
    if (
        result["service"] != meta
        or result["task"] != args.task
        or result["observed_eef_state"] != header["state"]
    ):
        raise ValueError("服务、指令或观测不匹配")
    raw, poses = (np.asarray(result[k], float) for k in ("physical_eef_actions", "decoded_eef_targets"))
    if any(a.shape != (25, 14) or not np.isfinite(a).all() for a in (raw, poses)):
        raise ValueError("非法预测")
    result.update(source=src, mode=args.mode, arms={}, motion_sent=False)
    if goals is not None:
        result["recorded_eef_targets"] = goals.tolist()
    for arm, offset in zip(SPEC["arm_order"], (0, 7)):
        ax, xyz = slice(offset, offset + 7), slice(offset, offset + 3)
        check_decoding(raw[:, ax], poses[:, ax], state[ax])
        dist = np.linalg.norm(poses[:, xyz] - state[xyz], axis=1)
        metrics = dict(max_displacement_mm=float(1000 * dist.max()))
        if goals is not None:
            metrics.update(
                mean_error_mm=float(1000 * np.linalg.norm(poses[:, xyz] - goals[:, xyz], axis=1).mean()),
                hold_error_mm=float(1000 * np.linalg.norm(state[xyz] - goals[:, xyz], axis=1).mean()),
            )
        result["arms"][arm] = metrics
    grip = raw[:, [6, 13]]
    result["gripper_outside"] = int(((grip < 0) | (grip > 1)).sum())
    return result
