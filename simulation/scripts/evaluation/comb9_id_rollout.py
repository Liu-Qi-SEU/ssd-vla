"""Shared rollout for the single-object Comb09 ID conditions."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

import ssd_paths as paths
PROJECT = paths.PROJECT_DIR
sys.path[:0] = [str(PROJECT), str(paths.ROBOTWIN / 'scripts')]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temp.replace(path)


def main(setup):
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    c = yaml.safe_load(a.config.read_text())
    assert c['combination'] == 9 and 0 <= a.index < 25
    import sapien
    from sapien.pysapien.render import SapienRenderer
    device = sapien.Device('cuda:0')
    sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    renderer = SapienRenderer(device)
    out = Path(c['output'])
    directory = out / 'simulators' / f'episode_{a.index:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    receipt = out / 'episodes' / f'episode_{a.index:04d}.json'
    if receipt.exists():
        return
    begin = time.monotonic()
    task, seed, arm, prompt, protocol, criterion = setup(c, a.index, directory)
    import eval_policy_xpolicylab as native
    task.eval_mode = True
    task.eval_video_log = True
    task.eval_success = False
    task.take_action_cnt = 0
    task.eval_video_path = None
    task.step_lim = c['max_control_steps']
    task.set_instruction(instruction=prompt)
    if a.preflight_only:
        print('COMB_FIXED_INITIAL_STATE_VERIFIED', c['combination'], a.index, flush=True)
        return
    head = task.get_obs()['observation']['head_camera']['rgb']
    h, w, channels = head.shape
    assert channels == 3
    video = out / 'video' / f'episode_{a.index:04d}_head.mp4'
    video.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen([os.environ.get('DREAM_ROBOTWIN_FFMPEG', '/usr/bin/ffmpeg'),
        '-nostdin', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', f'{w}x{h}', '-framerate', '10', '-i', '-', '-pix_fmt', 'yuv420p',
        '-c:v', 'libx264', '-threads', '1', '-crf', '23', str(video)], stdin=subprocess.PIPE)
    physical = task.scene.step
    ticks = [0]
    def step():
        physical()
        ticks[0] += 1
        if ticks[0] % 25 == 0:
            task._update_render()
            task.cameras.update_picture()
            encoder.stdin.write(np.ascontiguousarray(task.cameras.get_rgb()['head_camera']['rgb']).tobytes())
    task.scene.step = step
    encoder.stdin.write(np.ascontiguousarray(head).tobytes())
    client = native.build_policy_client(dict(protocol='ws', host='127.0.0.1', port=c['port'],
        xpolicylab_root=c['xpolicylab_root'], evaluation_id=c['evaluation_id'],
        trial_id=str(a.index), action_case_id=f'comb{c["combination"]}'))
    native.prepare_policy_case(client, task.__class__.__name__, seed, prompt, 'ee')
    native.reset_policy(client)
    chunks = 0
    while not native.is_episode_end(task):
        obs = task.get_obs()
        xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=prompt, env_idx=0, frequency=30, task_env=task)
        client.call(func_name='update_obs', obs=xobs)
        actions = native.normalize_action_chunk(client.call(func_name='get_action'))
        assert len(actions) == c['action_chunk'] == 25
        for action in actions[:c['execution_horizon']]:
            flat, mode = native.xpolicylab_action_to_robotwin(action, action_type='ee', current_observation=obs)
            assert mode == 'ee' and flat.shape == (16,) and np.isfinite(flat).all()
            task.take_action(flat, action_type='ee')
            if native.is_episode_end(task):
                break
            obs = task.get_obs()
        chunks += 1
        save(out / 'current_episode.json', dict(index=a.index, seed=seed, chunks=chunks,
             control_steps=task.take_action_cnt, outcome=task.outcome()))
        print('COMB_POLICY_CHUNK_EXECUTED', c['combination'], a.index, chunks, task.take_action_cnt, flush=True)
    task.scene.step = physical
    encoder.stdin.close()
    assert encoder.wait(timeout=60) == 0 and video.stat().st_size
    outcome = task.outcome()
    save(receipt, dict(episode_index=a.index, seed=seed, task_protocol=protocol, success_criterion=criterion,
        expected_arm=arm, prompt=prompt, success=bool(task.eval_success), outcome=outcome,
        control_steps=task.take_action_cnt, chunks=chunks, seconds=time.monotonic() - begin,
        video=str(video), expert_future_actions_used=False))
    print('COMB_EPISODE_COMPLETED', c['combination'], a.index, bool(task.eval_success), flush=True)
