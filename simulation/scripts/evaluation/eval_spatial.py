"""Evaluate fixed held plate to the specified left or right shelf through the native action adapter.

The original collection runtime, grasp handoff and camera are reused. The YAML
selects a versioned placement predicate. Each process evaluates one fixed scene;
infrastructure errors propagate without being recorded as policy failures.
"""
import ssd_paths as paths
from pathlib import Path
import argparse
import inspect
import json
import os
import sys
import time
import faulthandler
import signal
faulthandler.register(signal.SIGUSR1)

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    cli = parser.parse_args()
    import yaml
    c = yaml.safe_load(cli.config.read_text())
    same_side_protocol = c.get('initial_state_protocol')
    if same_side_protocol:
        from custom_tasks.task6_held_shelf_spatial_choice.protocol import PROTOCOL, CRITERION, verify_scene
        assert same_side_protocol == PROTOCOL
    action_type = c.get('action_type', 'ee')
    assert action_type in ('ee', 'joint')
    criterion = c.get('success_criterion', 'stable_support_v2')
    assert criterion == CRITERION
    assert c['inactive_tcp_max_displacement_m'] == .03
    if not cli.preflight_only:
        ready = json.loads((paths.RUNS/'READY.json').read_text())
        assert ready['verified'] and ready['completed'] == 25 and ready['criterion'] == CRITERION
        assert ready['paired_instruction_replays'] == 50
    condition = next(x for x in c['conditions'] if x['name'] == cli.condition)
    assert 0 <= cli.index < c['episodes'] == 100
    label = c.get('run_label', f"soft{c['feedback_calls']}")
    assert label and Path(label).name == label
    out = Path(c['output'])
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / 'episodes' / f'episode_{cli.index:04d}.json'
    if receipt.exists():
        old = json.loads(receipt.read_text())
        assert old.get('success_criterion', 'strict_footprint_v1') == criterion, 'Mixed scoring versions'
        assert old['condition'] == condition['name'] and Path(old['video']).is_file()
        assert old.get('initial_state_protocol') == same_side_protocol, 'Mixed initial-state protocols'
        print('ALREADY_COMPLETE', cli.index, flush=True)
        return
    from custom_tasks.task6_held_shelf_spatial_choice.common import configure, restore
    config = configure(c)
    if cli.preflight_only:
        from custom_tasks.task6_held_shelf_spatial_choice.preparation_runtime import install_replay_planners
        install_replay_planners()
    import numpy as np
    from custom_tasks.task6_held_shelf_spatial_choice.protocol import instruction
    import eval_policy_xpolicylab as native
    # No seed replacement: every condition shares these 25 independent layouts.
    initial_root = Path(c['initial_states'])
    reference_path = initial_root / 'records' / f'episode_{cli.index:04d}.json'
    reference = json.loads(reference_path.read_text())
    assert reference['record_type'] == 'held_initial_state_only' and reference['no_expert_placement']
    assert reference['restore_verified'] and reference['verified']
    assert reference['target'] == condition['target'] == 'plate'
    assert reference['shelf_geometry_sha256'] == c['shelf_geometry_sha256']
    assert same_side_protocol == PROTOCOL
    if same_side_protocol:
        assert reference['initial_state_protocol'] == same_side_protocol
        verify_scene(reference['handoff'])
        import hashlib
        assert hashlib.sha256(Path(reference['grasp_prefix_file']).read_bytes()).hexdigest() == reference['grasp_prefix_sha256']
    seed, layout = reference['seed'], reference['layout_index']
    target, destination = condition['target'], condition['destination']
    video = out / 'video' / f'episode{cli.index}.mp4'
    video.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    task, error = restore(c, config, reference, condition['target_side'])
    task.step_lim = c['max_control_steps']
    task.eval_video_log = True
    task.eval_video_save_dir = str(out / 'video')
    assert set(task.handoff_scene['objects']) == {target}
    verify_scene(task.handoff_scene)
    obs = task.get_obs()
    head = obs['observation']['head_camera']['rgb']
    assert head.shape == (480, 640, 3)
    import imageio.v2 as imageio
    imageio.imwrite(out / f'initial_scene_{cli.index:02d}.png', head)
    prompt = instruction(task.execution_arm, condition['target_side'])
    task.set_instruction(instruction=prompt)
    xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=prompt,
                                           env_idx=0, frequency=30, task_env=task)
    assert set(xobs['vision']) == {'cam_head','cam_left_wrist','cam_right_wrist'}
    initial = dict(seed=seed, layout_index=layout, condition=condition['name'],
                   success_criterion=criterion, inactive_tcp_max_displacement_m=.03,
                   prompt=prompt, handoff=task.handoff_scene, reference_handoff_error=error,
                   camera_intrinsics=config['scene']['head_camera_intrinsics'],
                   policy_observation_cameras=list(xobs['vision']),
                   prepared_seconds=time.monotonic()-started)
    if same_side_protocol:
        initial.update(initial_state_protocol=same_side_protocol,
                       spatial_verification=verify_scene(task.handoff_scene), target_side=condition['target_side'])
    save(out / 'initial_states' / f'episode_{cli.index:04d}.json', initial)
    print('TASK6_HANDOFF_READY', json.dumps(initial, default=str), flush=True)
    if cli.preflight_only:
        save(out / f'preflight_{cli.index:02d}.json', dict(passed=True, **initial))
        task.close_env()
        if c.get('isolated_episode_process', False):
            sys.stdout.flush(); os._exit(0)
        return
    # The expert-prefix check belongs to initialization/collection. Policy
    # trajectories use the native planner and the unchanged placement predicate.
    task.enforce_expert_motion_quality = False
    user = dict(protocol='ws', host='127.0.0.1', port=c['port'],
                xpolicylab_root=c.get('xpolicylab_root', str(paths.ROBOTWIN / "XPolicyLab")),
                evaluation_id='task6-' + condition['name'], trial_id=str(cli.index),
                action_case_id=condition['name'])
    print('TASK6_STAGE policy_connect', flush=True)
    if c.get('policy_request_timeout_s'):
        native.add_xpolicylab_paths(user['xpolicylab_root'])
        from client_server.ws import WsModelClient
        client = WsModelClient(url=f"ws://127.0.0.1:{c['port']}",
            evaluation_id=user['evaluation_id'], trial_id=user['trial_id'],
            action_case_id=user['action_case_id'],
            request_timeout_s=float(c['policy_request_timeout_s']),
            ws_ping_timeout_s=float(c['policy_request_timeout_s']))
        client._robotwin_protocol = 'ws'
    else:
        client = native.build_policy_client(user)
    # The native base task records real head-camera frames during take_action.
    import subprocess
    encoder = subprocess.Popen([os.environ.get('DREAM_ROBOTWIN_FFMPEG', '/usr/bin/ffmpeg'), '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '640x480',
        '-framerate', '10', '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx264',
        '-crf', '23', str(video)], stdin=subprocess.PIPE)
    task._set_eval_video_ffmpeg(encoder)
    # Capture the real head view at 10 Hz in simulated time, including motion
    # within each control command. This changes video sampling only.
    task.eval_video_path = None
    physical_step = task.scene.step
    video_steps = [0]
    def video_step():
        physical_step()
        video_steps[0] += 1
        if video_steps[0] % 25 == 0:
            task._update_render()
            task.cameras.update_picture()
            rgb = task.cameras.get_rgb()['head_camera']['rgb']
            encoder.stdin.write(np.ascontiguousarray(rgb).tobytes())
    task.scene.step = video_step
    encoder.stdin.write(np.ascontiguousarray(head).tobytes())
    task.eval_success = False
    task.take_action_cnt = 0
    native.prepare_policy_case(client, config['task_name'], seed, prompt, action_type)
    reset_parameters = inspect.signature(native.reset_policy).parameters
    if {'task_name', 'seed', 'instruction', 'action_type'} <= set(reset_parameters):
        native.reset_policy(client, config['task_name'], seed, prompt, action_type)
    else:
        native.reset_policy(client)
    chunks = 0
    start_ee = {arm: np.asarray(task.get_arm_pose(arm)[:3]) for arm in ('left', 'right')}
    success = False
    try:
        while not native.is_episode_end(task):
            obs = task.get_obs()
            xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=prompt,
                                                    env_idx=0, frequency=30, task_env=task)
            print('TASK6_STAGE request_action', chunks, flush=True)
            client.call(func_name='update_obs', obs=xobs)
            actions = native.normalize_action_chunk(client.call(func_name='get_action'))
            assert len(actions) == c['action_chunk'] == 25, 'Unexpected action chunk length'
            for action in actions[:c['execution_horizon']]:
                keys = {'left_ee_pose','right_ee_pose'} if action_type == 'ee' else {'left_arm_joint_state','right_arm_joint_state'}
                assert isinstance(action, dict) and keys <= action.keys()
                flat, mode = native.xpolicylab_action_to_robotwin(action, action_type=action_type, current_observation=obs)
                expected_mode, dimension = ('ee', 16) if action_type == 'ee' else ('qpos', 14)
                assert mode == expected_mode and flat.shape == (dimension,) and np.isfinite(flat).all()
                task.take_action(flat, action_type=mode)
                if native.is_episode_end(task):
                    break
                obs = task.get_obs()
            chunks += 1
            movement = {arm: float(np.linalg.norm(np.asarray(task.get_arm_pose(arm)[:3])-start_ee[arm])) for arm in start_ee}
            save(out / 'current_episode.json', dict(index=cli.index, seed=seed,
                control_steps=task.take_action_cnt, chunks=chunks, movement_m=movement,
                outcome=task.outcome(), updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
            print('TASK6_POLICY_CHUNK_EXECUTED', json.dumps(dict(index=cli.index,
                  steps=task.take_action_cnt,chunks=chunks,movement_m=movement)), flush=True)
        success = bool(task.eval_success)
        outcome = task.outcome()
    finally:
        task.scene.step = physical_step
        task._del_eval_video_ffmpeg()
        code = encoder.wait(timeout=30)
        native.close_policy_client(client)
    assert code == 0 and video.is_file() and video.stat().st_size > 0, 'Video encoding failed'
    row = dict(task_protocol=c['task_protocol'],episode_index=cli.index, seed=seed, layout_index=layout,
               success_criterion=criterion,
               condition=condition['name'], target=target, destination=destination,
               execution_arm=task.execution_arm, prompt=prompt, success=success,
               outcome=outcome, video=str(video), chunks=chunks, target_side=condition['target_side'],
               selection_correct=outcome['selection_correct'],
               ood_setting='III 空间指代 + VI 物体泛化', initial_state_file=str(reference_path), checkpoint_step=c['checkpoint_step'],
               shelf_geometry_sha256=c['shelf_geometry_sha256'],
               control_steps=task.take_action_cnt, action_type=action_type, seconds=time.monotonic()-started,
               reference_handoff_error=error, ended=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    if same_side_protocol:
        row.update(initial_state_protocol=same_side_protocol,
                   spatial_verification=initial['spatial_verification'])
    save(receipt, row)
    if c.get('isolated_episode_process', False):
        print('TASK6_EPISODE_COMPLETED', json.dumps(row), flush=True)
        os._exit(0)
    task.close_env()
    faulthandler.cancel_dump_traceback_later()
    print('TASK6_EPISODE_COMPLETED', json.dumps(row), flush=True)


if __name__ == '__main__':
    main()
