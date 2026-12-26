"""One closed-loop workstation episode from a released ID or OOD condition."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path

import numpy as np

import catalog
from rollout_options import PREDICTION_HORIZON, action_prefixes, add_rollout_options, report_progress, run_label
from scripts.episode_video import EpisodeVideo
from ssd_paths import RUNS


def request(port, method, payload=None):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=300)
    try:
        conn.request(method, '/', payload)
        response = conn.getresponse()
        data = json.load(response)
        if response.status != 200:
            raise RuntimeError(data)
        return data
    finally:
        conn.close()


def rollout(args):
    tag = catalog.tag(args.task, args.step)
    info = request(args.port, 'GET')
    if info.get('tag') != tag or info.get('task') != args.task:
        raise RuntimeError(f'模型不匹配。需要 {tag}，当前服务为 {info.get("tag")}')
    from workstation.world import World
    target, index = getattr(args, 'ood_target', None), getattr(args, 'index', 0)
    world = World(args.task, target, index) if target else World(args.task)
    default_limit = world.doc['max_control_steps']
    limit = args.max_steps or default_limit
    out = RUNS / args.task / f'step{args.step}'
    if target:
        out = out / 'ood' / target / run_label(args, default_limit) / f'case{index:03d}'
    else:
        out = out / 'workstation' / run_label(args, default_limit)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'receipt.json').exists():
        raise FileExistsError(f'已有完整视频，请设置新的 SSD_VLA_RUNS。{out}')
    print(f'{args.task} / {world.prompt} / soft{args.calls} → {out}', flush=True)
    height, width, _ = catalog.image_shapes(args.task)[0]
    initial = world.snapshot()
    video = EpisodeVideo(out/'head.mp4', (width,height))
    steps = chunks = 0
    success = False
    try:
        with (out/'actions.jsonl').open('w') as log, (out/'trace.jsonl').open('w') as trace:
            for count in action_prefixes(limit, args.execution_horizon):
                frames = world.rgb(True)
                if steps % 5 == 0:
                    video.write(frames[0])
                rgb = b''.join(frame.tobytes() for frame in frames)
                header = dict(tag=tag, prompt=world.prompt, seed=world.seed, chunk=chunks,
                              calls=args.calls, state=world.state())
                answer = request(args.port, 'POST', json.dumps(header).encode()+b'\n'+rgb)
                if (answer['tag'] != tag or answer['request'] != header
                        or answer['sha256'] != hashlib.sha256(rgb).hexdigest()
                        or answer['native']['checkpoint'] != info['checkpoint']):
                    raise ValueError('Policy response does not match the scene observation')
                actions = np.asarray(answer['output'])
                if actions.shape != (PREDICTION_HORIZON,16) or not np.isfinite(actions).all():
                    raise ValueError('Malformed action chunk')
                log.write(json.dumps(answer, allow_nan=False)+'\n')
                log.flush()
                chunks += 1
                for i, action in enumerate(actions[:count], 1):
                    success = world.control(action)
                    steps += 1
                    trace.write(json.dumps(world.snapshot(),allow_nan=False)+'\n')
                    if success:
                        break
                    # A boundary frame is captured by the next observation or the final image.
                    if steps % 5 == 0 and i < count:
                        video.write(world.rgb(False)[0])
                print(f'{args.task} {steps}/{limit}  IK skips {world.skips}', flush=True)
                report_progress(steps, limit, chunks)
                if success:
                    break
            final_image = world.rgb(False)[0]
            video.write(final_image)
            # Hold the last image for review without advancing physics or the model.
            if success:
                for _ in range(3):
                    video.write(final_image)
    finally:
        video.close()
    video.verify()
    receipt = dict(mode='workstation_ood_v1' if target else 'workstation_fixed_id_v2',
                   scored=True, task=args.task, tag=tag,
                   success=success, stop_reason='success' if success else 'step_limit',
                   success_criterion=world.doc['success_criterion'], outcome=world.outcome.metrics,
                   physics_steps=world.outcome.ticks, simulation_seconds=world.outcome.ticks * .004,
                   final_hold_frames=3 if success else 0,
                   checkpoint=info['checkpoint'], calls=args.calls, condition=world.doc['name'],
                   index=index, seed=world.seed, prompt=world.prompt, initial=initial,
                   initial_drift_m=world.initial_drift, final=world.snapshot(),
                   prediction_horizon=PREDICTION_HORIZON, execution_horizon=args.execution_horizon,
                   max_steps=limit, steps=steps, chunks=chunks, frames=video.frames)
    if target:
        receipt.update(split='OOD', ood_target=target, execution_arm=('left', 'right')[world.arm])
    tmp = out/'receipt.tmp'
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    tmp.replace(out/'receipt.json')
    print(f'{"任务成功" if success else "达到步数上限，未成功"}，执行 {steps} 步，视频保存在 {out / "head.mp4"}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task', choices=list(catalog.CASES)[:-1], required=True)
    ap.add_argument('--ood-target')
    ap.add_argument('--index', type=int, default=0)
    add_rollout_options(ap)
    ap.add_argument('--port', type=int, default=8988)
    ap.add_argument('--step', type=int, choices=(5000,10000), default=10000)
    args = ap.parse_args()
    if args.ood_target is None and args.index != 0:
        ap.error('ID demonstrations use index 0')
    if args.ood_target is not None and args.ood_target not in catalog.OOD[args.task]:
        ap.error('Unknown OOD condition for this task')
    rollout(args)
