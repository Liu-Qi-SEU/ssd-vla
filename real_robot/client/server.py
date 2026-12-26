"""Local SSD-VLA server. This process does not open any hardware."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import struct
import time
from uuid import uuid4
import numpy as np
from transport import SPEC

KEYS = ["image_primary", "image_left_wrist", "image_right_wrist"]
PIXELS = 3 * 224 * 224 * 3


def infer(body, meta, runtime):
    if body.startswith(b"RWP1"):
        from PIL import Image

        sizes = struct.unpack(">3I", body[4:16])
        buf = io.BytesIO(body[16:])
        chunks = []
        for size in sizes:
            with Image.open(io.BytesIO(buf.read(size)), formats=["WEBP"]) as im:
                if im.size != (224, 224) or im.mode != "RGB":
                    raise ValueError("RGB 图像无效")
                chunks.append(im.tobytes())
        body = buf.read() + b"".join(chunks)
    header = json.loads(body[:-PIXELS])
    task = header["task"]
    state = np.asarray(header["state"], np.float32)
    if header["service_id"] != meta["service_id"] or not isinstance(task, str) or not task.strip():
        raise ValueError("服务已切换或指令为空")
    if (
        state.shape != (14,)
        or not np.isfinite(state).all()
        or np.any((state[[6, 13]] < 0) | (state[[6, 13]] > 1))
    ):
        raise ValueError("末端状态无效")
    rgb = np.frombuffer(body[-PIXELS:], np.uint8).reshape(3, 1, 224, 224, 3).copy()
    frame = dict(
        observation=dict(zip(KEYS, rgb)),
        task=dict(language_instruction=task.encode()),
        dataset_name=meta["dataset"].encode(),
        action=np.zeros((25, 14), np.float32),
    )
    raw, poses, elapsed = runtime.predict(frame, state)
    return dict(
        service=meta,
        task=task,
        observed_eef_state=state.tolist(),
        inference_s=elapsed,
        physical_eef_actions=raw.tolist(),
        decoded_eef_targets=poses.tolist(),
    )


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def reply(self, result, status=200):
        data = json.dumps(result, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/metadata":
            self.reply(self.server.meta)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != "/shadow":
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 2 * PIXELS:
                raise ValueError("请求长度错误")
            try:
                body = self.rfile.read(n)
            except TimeoutError:
                self.reply(dict(error="request_body_timeout"), 408)
                return
            if len(body) != n:
                raise ValueError("图像不完整")
            started = time.monotonic()
            result = infer(body, self.server.meta, self.server.runtime)
            result["server_s"] = time.monotonic() - started
        except Exception as exc:
            self.reply(dict(error=str(exc)), 400)
            return
        self.reply(result)


def normalize_proprio_bounds(proprio, stats):
    """Match the frozen OpenVLA BOUNDS helper without importing its TensorFlow stack."""
    import numpy as np

    low = np.asarray(stats["min"], dtype=np.float32)
    high = np.asarray(stats["max"], dtype=np.float32)
    mask = np.asarray(stats.get("mask", np.ones(14, dtype=bool)), dtype=bool)
    if low.shape != (14,) or high.shape != (14,) or mask.shape != (14,):
        raise ValueError("Invalid 14D proprio statistics")
    scaled = 2 * (proprio - low) / np.maximum(high - low, 1e-8) - 1
    normalized = np.where(mask, np.clip(scaled, -1.0, 1.0), proprio)
    return np.where(mask & (low == high), 0.0, normalized).astype(np.float32)


class Policy:
    """Use the same image ordering, normalization and native token tape as training."""

    def __init__(self, checkpoint, base, backend, calls):
        import sys
        import torch
        from dream_robotwin.soft_feedback.runtime import load_codec, policy_dtype
        from simulation.policy.inference import load_adapter, load_projector, processor

        if not torch.cuda.is_available():
            raise RuntimeError("需要可用的 CUDA 显卡")
        sys.path.insert(0, str(backend))
        from dreamvla.configuration_dreamvl import DreamVLAConfig
        from dreamvla.modeling_dreamvl import DreamVLAForActionPrediction

        self.device = torch.device("cuda:0")
        self.calls = calls
        dtype = policy_dtype(self.device)
        self.processor = processor(checkpoint)
        self.codec = load_codec(self.processor.tokenizer, checkpoint, backbone=base)
        self.stats = json.loads((checkpoint / "train_statistics.json").read_text())["proprio"]
        config = DreamVLAConfig.from_pretrained(
            base, n_action_bins=256, norm_stats={}, local_files_only=True
        )
        config._attn_implementation = config.vision_config._attn_implementation = "sdpa"
        model = DreamVLAForActionPrediction.from_pretrained(
            base,
            config=config,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        self.model = (
            load_adapter(model, checkpoint, self.device, dtype, fixed_visual_adapter=True)
            .to(self.device)
            .eval()
        )
        self.projector = load_projector(backend, checkpoint, config.hidden_size, self.device, dtype)

    def predict(self, frame, state):
        import torch
        from dream_robotwin.data.action_contract import decode_relative_eef_actions
        from dream_robotwin.soft_feedback.runtime import SoftFeedbackBatchTransform, sample_actions

        # The one-sample prediction prefix is identical to the training transform;
        # no RLDS collator, TensorFlow or simulator crop is needed here.
        observation = frame["observation"]
        observation["proprio"] = normalize_proprio_bounds(state, self.stats)[None]
        row = SoftFeedbackBatchTransform(self.codec, self.processor)(frame)
        _, suffix = self.codec.tape.append([])
        prefix = int(row["action_positions"][0] - suffix[0])
        inputs = {k: row[k].to(self.device) for k in ("pixel_values", "image_grid_thw")}
        inputs["input_ids"] = row["input_ids"][None, :prefix].to(self.device)
        proprio = torch.as_tensor(row["proprio"], device=self.device)
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        actions = sample_actions(
            self.model,
            self.codec,
            inputs,
            proprio,
            self.projector,
            calls=self.calls,
            allow_refinement_call_override=True,
        )
        torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        poses = decode_relative_eef_actions(actions, state)
        if any(x.shape != (25, 14) or not np.isfinite(x).all() for x in (actions, poses)):
            raise ValueError("真机预测形状错误或含非有限值")
        return actions, poses, elapsed


def serve(port, metadata, checkpoint, base, backend, calls):
    with HTTPServer(("127.0.0.1", port), Handler, bind_and_activate=False) as http:
        http.server_bind()
        http.runtime = Policy(checkpoint, base, backend, calls)
        http.meta = dict(SPEC, **metadata, service_id=uuid4().hex, webp=True, inference_steps=calls)
        http.server_activate()
        print(f"READY · {metadata['task_id']} · step {metadata['step']} · 127.0.0.1:{port} · Ctrl+C 退出")
        http.serve_forever()
