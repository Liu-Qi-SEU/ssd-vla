"""One local-only serial endpoint per SSD-VLA checkpoint. Native models and action decoders."""

import fcntl
import hashlib
import json
import os
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import argparse
import catalog
from rollout_options import MAX_CALLS
from ssd_paths import DATA, RUNS, ROBOTWIN, PROJECT_DIR

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--port', type=int, default=8988)
parser.add_argument('--step', type=int, choices=[5000, 10000], default=10000)
parser.add_argument('--task', choices=catalog.CASES, default='comb10')
selection = parser.add_mutually_exclusive_group()
selection.add_argument('--ood-target', action='append', default=[])
selection.add_argument('--id-target', action='append', default=[])
parser.add_argument('--custom-prompts', action='store_true')
args = parser.parse_args()
if args.id_target and (args.custom_prompts or not set(args.id_target) <= catalog.ID[args.task].keys()):
    parser.error('ID 评测只接受所选模型的预设 ID 条件')
if args.step == 5000 and args.task not in ('comb08', 'comb10'):
    parser.error('step5000 只发布 Comb08 和 Comb10')
port = args.port
tag = catalog.tag(args.task, args.step)
cp = DATA / f'SSD-VLA-Comb/{args.task}/step{args.step}'
job = RUNS / f'{args.task}/step{args.step}/policy'
job.mkdir(parents=True, exist_ok=True)
log = job / 'actions.jsonl'
lock = (job / 'lock').open('a')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
# Comb01 also stores twelve component datasets. Use the aggregate training
# key recorded by the action codec, just as in the original evaluation.
key = json.loads((cp / 'soft_feedback.json').read_text())['method']['dataset_name']
plan = json.loads((RUNS / 'plan.json').read_text(encoding='utf-8')) if args.custom_prompts else None
allowed = catalog.allowed(args.task, args.id_target or args.ood_target, plan, 'ID' if args.id_target else 'OOD')
import numpy as np
sys.path[:0] = [str(ROBOTWIN), str(PROJECT_DIR.parent / 'src')]
from policy.model import Model


class Endpoint(BaseHTTPRequestHandler):
    def reply(self, status, data):
        buf = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def do_GET(self):
        self.reply(200, dict(tag=tag, task=args.task, step=args.step, pid=os.getpid(), checkpoint=str(cp)))

    def do_POST(self):
        try:
            size = int(self.headers["Content-Length"])
            shapes = catalog.image_shapes(args.task)
            expected = sum(int(np.prod(s)) for s in shapes)
            if not expected < size < expected + 8192:
                raise ValueError('Invalid observation size')
            raw = self.rfile.read(size)
            header, rgb = raw.split(b"\n", 1)
            v = json.loads(header)
            if v['tag'] != tag:
                raise ValueError('Client and policy task or step differ')
            instr = v["prompt"]
            n = v["calls"]
            if (v['seed'], instr) not in allowed or type(n) is not int or not 1 <= n <= MAX_CALLS:
                raise ValueError('Request outside the selected workstation conditions')
            if len(rgb) != expected:
                raise ValueError('Incorrect camera sizes')
            imgs = []
            offset = 0
            for shape in shapes:
                image = np.frombuffer(rgb, np.uint8, int(np.prod(shape)), offset).reshape(shape)
                imgs.append(image)
                offset += image.nbytes
            x = np.asarray(v["state"], np.float32)
            assert x.shape == (16,) and np.isfinite(x).all()
            obs = dict(
                instruction=instr,
                vision=dict(zip(("cam_head", "cam_left_wrist", "cam_right_wrist"), imgs)),
                state=dict(
                    left_ee_pose=x[:7], left_ee_joint_state=x[7:8], right_ee_pose=x[8:15], right_ee_joint_state=x[15:16]
                ),
            )
            model.reset()
            model.prepare_case({"instruction": instr})
            model.update_obs(obs)
            model.sampling_steps = n
            before = log.stat().st_size if log.exists() else 0
            y = model.get_action()
            arr = np.stack(
                [
                    np.concatenate(
                        [a[k] for k in ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")]
                    )
                    for a in y
                ]
            )
            assert arr.shape == (25, 16) and np.isfinite(arr).all()
            with log.open("rb") as f:
                f.seek(before)
                row = json.loads(f.read())
            assert (
                row["checkpoint"] == str(cp)
                and row["instruction"] == instr
                and row.get("sampling_steps", 1) == n
                and np.shape(row["model_action_chunk"]) == (25, 14)
            )
            self.reply(
                200, dict(tag=tag, request=v, sha256=hashlib.sha256(rgb).hexdigest(), output=arr.tolist(), native=row)
            )
        except Exception as exc:
            traceback.print_exc()
            self.reply(500, dict(error=repr(exc)))

    def log_message(self, *args):
        pass


def serve(obj):
    global model
    model = obj
    server = HTTPServer(("127.0.0.1", port), Endpoint)
    print('READY', tag, port, flush=True)
    server.serve_forever()


serve(Model(dict(checkpoint_path=str(cp), base_model_path=os.getenv('DREAM_VL_CHECKPOINT', str(DATA / 'Dream-VL-7B')),
                 dream_root=str(Path(os.environ['DREAM_VLX_ROOT']) / 'vla'), action_method='soft_feedback',
                 feedback_calls=2, allow_refinement_call_override=True, fixed_visual_adapter=True,
                 device='cuda:0', action_chunk=25,
                 action_dim=14, execution_horizon=25, num_images_in_input=3, use_proprio=True,
                 unnorm_key=key, action_log=str(log), attention_implementation='sdpa')))
