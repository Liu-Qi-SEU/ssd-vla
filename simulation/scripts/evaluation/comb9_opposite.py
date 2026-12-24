"""Comb09: opposite-side Mug and Bottle with continuous inactive-arm monitoring."""
import os
import argparse
import subprocess
import time
import fcntl
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import yaml

import ssd_paths as paths
PROJECT = paths.PROJECT_DIR
sys.path[:0] = [str(PROJECT), str(paths.ROBOTWIN / 'scripts')]
from scripts.evaluation import comb9_id_rollout as common

from scripts.evaluation.comb9_tcp1cm_protocol import (
    CRITERION, PROTOCOL, TCP_LIMIT_M, InactiveTCPMonitor, success,
)
PROMPT = 'Pick up the drinking vessel whose side grip lets you hold it without touching the main body.'


def prepare_opposite(config, index, directory):
    import imageio.v2 as imageio
    import sapien
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import (
        configure_runtime, simulation_args,
    )
    case = config['cases'][index]
    side = case['side']
    seed = int(case['seed'])
    assert 0 <= index < 25 and side == ('left' if index % 2 == 0 else 'right')
    assert seed == 927000 + index and case['instruction'] == PROMPT
    manifest = Path(config['case_manifest'])
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == config['case_manifest_sha256']
    assert json.loads(manifest.read_text())['cases'][index] == case
    scene_config = yaml.safe_load(Path(config['scene_config']).read_text())
    scene_config['protocol'] = PROTOCOL
    configure_runtime(scene_config, directory)
    os.chdir(directory / 'runtime')
    from custom_tasks.pick_mug_bottle_prior_shift.task import (
        pick_mug_bottle_prior_shift as DualScene,
    )

    task = DualScene()
    setup = simulation_args(scene_config, directory)
    setup.update(need_plan=True, save_data=False, eval_mode=False)
    # The base task constructs both training assets and the correct side-specific Mug pose.
    task.setup_demo(now_ep_num=index, seed=seed, kind='mug', side=side,
                    instruction='pick mug', asset_root=config['asset_root'], **setup)

    # Keep the original dual-scene setup, including its settled Bottle pose,
    # original opposite-side position and velocity, exactly as constructed.
    original_training_layout_poses = dict(task.initial_object_poses)

    task.target = task.mug
    task.distractor = task.bottle
    task.kind = 'mug'
    task.side = side
    task.initial_pose = task.mug.get_pose().p.tolist() + task.mug.get_pose().q.tolist()
    task.initial_z = float(task.mug.get_pose().p[2])
    task.initial_object_poses = {
        'mug': task.mug.get_pose().p.tolist() + task.mug.get_pose().q.tolist(),
        'bottle': task.bottle.get_pose().p.tolist() + task.bottle.get_pose().q.tolist(),
    }
    task.set_instruction(PROMPT)
    task.evaluation_protocol = PROTOCOL
    task.distractor_history = dict(
        max_lift_m=0.0, finger_contact_ever=False, two_finger_contact_ever=False,
    )

    mug_pose = task.mug.get_pose().p
    bottle_pose = task.bottle.get_pose().p
    expected_sign = -1 if side == 'left' else 1
    assert expected_sign * mug_pose[0] > 0.18
    assert -expected_sign * bottle_pose[0] > .18
    assert abs(abs(bottle_pose[0]) - .20) < .01
    assert task.initial_object_poses == original_training_layout_poses
    assert abs(float(mug_pose[1]) - float(bottle_pose[1])) < 0.01
    assert np.linalg.norm(mug_pose[:2] - bottle_pose[:2]) > 0.16
    assert not task.outcome()['success']
    objects = [Path(actor.get_name()).name for actor in task.scene.get_all_actors()
               if Path(actor.get_name()).name in ('mug', 'bottle')]
    assert sorted(objects) == ['bottle', 'mug'], objects

    observations = task.get_obs()['observation']
    camera_shapes = {}
    for camera in ('head_camera', 'left_camera', 'right_camera'):
        image = observations[camera]['rgb']
        assert image.ndim == 3 and image.shape[-1] == 3
        camera_shapes[camera] = list(image.shape)
        imageio.imwrite(directory / f'{camera}_initial.png', image)

    common.save(directory / 'initialization_verified.json', dict(
        protocol=PROTOCOL, case=case, actual_objects=objects,
        mug_initial_pose=task.initial_object_poses['mug'],
        bottle_initial_pose=task.initial_object_poses['bottle'],
        bottle_original_opposite_layout_verified=True,
        original_training_layout_poses=original_training_layout_poses,
        camera_shapes=camera_shapes, expert_future_actions_used=False,
        training_seed=False, training_prompt='pick mug',
    ))

    for name in ('mug', 'bottle'):
        np.testing.assert_allclose(task.initial_object_poses[name], case['object_poses'][name], rtol=0, atol=1e-5)
    reference_dir = Path(config['reference_initials'])
    reference_dir.mkdir(parents=True, exist_ok=True)
    reference = reference_dir / f'episode_{index:04d}.json'
    identity = dict(protocol=PROTOCOL, case=case, object_poses=task.initial_object_poses,
                    robot_qpos={arm: getattr(task.robot, arm + '_entity').get_qpos().tolist()
                                for arm in ('left', 'right')},
                    camera_shapes=camera_shapes, initial_state_only=True,
                    expert_future_actions_used=False)
    with (reference_dir / f'episode_{index:04d}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if reference.exists():
            expected = json.loads(reference.read_text())
            assert expected['case'] == case and expected['protocol'] == PROTOCOL
            assert expected['camera_shapes'] == camera_shapes
            for name in ('mug', 'bottle'):
                assert np.max(np.abs(np.array(expected['object_poses'][name]) -
                                     np.array(identity['object_poses'][name]))) < 1e-5
            for arm in ('left', 'right'):
                assert np.max(np.abs(np.array(expected['robot_qpos'][arm]) -
                                     np.array(identity['robot_qpos'][arm]))) < 1e-5
        else:
            assert config.get('allow_reference_creation', False), 'Frozen initial state is missing'
            common.save(reference, identity)
    original_outcome = task.outcome
    task.pickup_event = None
    task.pickup_physics_steps = 0

    def outcome():
        result = original_outcome()
        history = task.distractor_history
        result.update(
            protocol=PROTOCOL,
            target_kind='mug',
            instruction=PROMPT,
            distractor_kind='bottle',
            distractor_lift_max_m=float(history['max_lift_m']),
            distractor_finger_contact_ever=bool(history['finger_contact_ever']),
            distractor_two_finger_contact_ever=bool(history['two_finger_contact_ever']),
            original_handle_grasp_success=result['success'],
            success=task.pickup_event is not None,
            pickup_event=task.pickup_event,
            selection_correct=bool(
                task.pickup_event is not None
                and history['max_lift_m'] < float(config['bottle_miss_tolerance_m'])
                and not history['two_finger_contact_ever']
            ),
        )
        return result

    task.outcome = outcome
    physical_step = task.scene.step

    def tracked_step():
        physical_step()
        history = task.distractor_history
        current_lift = float(task.bottle.get_pose().p[2] - task.initial_object_poses['bottle'][2])
        history['max_lift_m'] = max(history['max_lift_m'], current_lift)
        contacts = task._finger_contacts(task.bottle)
        counts = [len(contacts[arm]) for arm in ('left', 'right')]
        history['finger_contact_ever'] |= any(count > 0 for count in counts)
        history['two_finger_contact_ever'] |= any(count >= 2 for count in counts)
        task.pickup_physics_steps += 1
        if task.pickup_event is None:
            lift = float(task.mug.get_pose().p[2] - task.initial_z)
            if lift > .04:
                target_contacts = task._finger_contacts(task.mug)
                arms = [arm for arm in ('left', 'right') if len(target_contacts[arm]) >= 2]
                if arms:
                    task.pickup_event = dict(physics_step=task.pickup_physics_steps,
                        control_step=int(getattr(task, 'take_action_cnt', 0)),
                        lift_m=lift, arms=arms, target_finger_contacts=target_contacts)

    task.scene.step = tracked_step
    return task, seed, side, PROMPT, PROTOCOL, CRITERION


def prepare_tcp1cm(config, index, directory):
    task, seed, arm, prompt, _, _ = prepare_opposite(config, index, directory)
    assert config['task_protocol'] == PROTOCOL and config['success_criterion'] == CRITERION
    assert config['inactive_tcp_max_displacement_m'] == TCP_LIMIT_M
    inactive = 'right' if arm == 'left' else 'left'
    monitor = InactiveTCPMonitor(task.get_arm_pose(inactive)[:3])
    task.inactive_tcp_monitor = monitor
    task.tcp1cm_pickup_event = None
    task.tcp1cm_physics_steps = 0
    task.evaluation_protocol = PROTOCOL
    original_step, original_outcome = task.scene.step, task.outcome

    def outcome():
        result = original_outcome()
        result.update(
            protocol=PROTOCOL, success_criterion=CRITERION,
            mug_pickup_without_inactive_constraint=result['success'],
            mug_pickup_any_arm_event=result['pickup_event'],
            mug_pickup_target_arm=task.tcp1cm_pickup_event is not None,
            pickup_event=task.tcp1cm_pickup_event,
            execution_arm=arm, inactive_arm=inactive,
            inactive_tcp_initial_xyz=monitor.initial_xyz.tolist(),
            inactive_tcp_max_displacement_m=monitor.max_displacement_m,
            inactive_tcp_limit_m=TCP_LIMIT_M, inactive_tcp_limit_passed=monitor.passed,
            inactive_tcp_first_violation_physics_step=monitor.first_violation_physics_step,
            inactive_tcp_samples=len(monitor.trace),
            success=success(task.tcp1cm_pickup_event, monitor),
        )
        return result

    def step():
        original_step()
        task.tcp1cm_physics_steps += 1
        monitor.observe(task.get_arm_pose(inactive)[:3], task.tcp1cm_physics_steps)
        if task.tcp1cm_pickup_event is None:
            lift = float(task.mug.get_pose().p[2] - task.initial_z)
            if lift > .04:
                contacts = task._finger_contacts(task.mug)
                if len(contacts[arm]) >= 2:
                    task.tcp1cm_pickup_event = dict(
                        physics_step=task.tcp1cm_physics_steps,
                        control_step=int(getattr(task, 'take_action_cnt', 0)),
                        lift_m=lift, arms=[arm], target_finger_contacts=contacts,
                        inactive_tcp_max_displacement_m=monitor.max_displacement_m,
                    )

    task.scene.step, task.outcome = step, outcome
    trace_path = directory / 'inactive_tcp_trace.npz'

    def check_success():
        passed = success(task.tcp1cm_pickup_event, monitor)
        if passed:
            # Persist all physical samples before the native controller terminates.
            np.savez_compressed(trace_path, samples=np.asarray(monitor.trace, dtype=np.float64),
                                inactive_arm=inactive, limit_m=TCP_LIMIT_M)
        return passed

    task.check_success = check_success
    initial_receipt = directory / 'initialization_verified.json'
    initial = json.loads(initial_receipt.read_text())
    initial.update(protocol=PROTOCOL, success_criterion=CRITERION,
                   execution_arm=arm, inactive_arm=inactive,
                   inactive_tcp_initial_xyz=monitor.initial_xyz.tolist(),
                   inactive_tcp_limit_m=TCP_LIMIT_M,
                   scoring_only_change_same_frozen_initials=True)
    common.save(initial_receipt, initial)
    # Also write the full trace on timeout/failure when the rollout asks for its final outcome.
    original_save = common.save
    def save_with_trace(path, record):
        if Path(path).parent.name == 'episodes':
            np.savez_compressed(trace_path, samples=np.asarray(monitor.trace, dtype=np.float64),
                                inactive_arm=inactive, limit_m=TCP_LIMIT_M)
            record['inactive_tcp_trace'] = str(trace_path)
            record['outcome']['inactive_tcp_trace'] = str(trace_path)
        return original_save(path, record)
    common.save = save_with_trace
    return task, seed, arm, prompt, PROTOCOL, CRITERION


def main():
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
    task, seed, arm, prompt, protocol, criterion = prepare_tcp1cm(c, a.index, directory)
    action_type = c.get('action_type', 'ee')
    assert action_type in ('ee', 'joint')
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
    native.prepare_policy_case(client, task.__class__.__name__, seed, prompt, action_type)
    native.reset_policy(client)
    chunks = 0
    while not native.is_episode_end(task):
        obs = task.get_obs()
        xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=prompt, env_idx=0, frequency=30, task_env=task)
        client.call(func_name='update_obs', obs=xobs)
        actions = native.normalize_action_chunk(client.call(func_name='get_action'))
        assert len(actions) == c['action_chunk'] == 25
        for action in actions[:c['execution_horizon']]:
            flat, mode = native.xpolicylab_action_to_robotwin(action, action_type=action_type, current_observation=obs)
            expected_mode = 'ee' if action_type == 'ee' else 'qpos'
            assert mode == expected_mode and flat.shape == ((16,) if mode == 'ee' else (14,)) and np.isfinite(flat).all()
            task.take_action(flat, action_type=mode)
            if native.is_episode_end(task):
                break
            obs = task.get_obs()
        chunks += 1
        common.save(out / 'current_episode.json', dict(index=a.index, seed=seed, chunks=chunks,
             control_steps=task.take_action_cnt, outcome=task.outcome()))
        print('COMB_POLICY_CHUNK_EXECUTED', c['combination'], a.index, chunks, task.take_action_cnt, flush=True)
    task.scene.step = physical
    encoder.stdin.close()
    assert encoder.wait(timeout=60) == 0 and video.stat().st_size
    outcome = task.outcome()
    common.save(receipt, dict(episode_index=a.index, seed=seed, task_protocol=protocol, success_criterion=criterion,
        expected_arm=arm, prompt=prompt, success=bool(task.eval_success), outcome=outcome,
        control_steps=task.take_action_cnt, chunks=chunks, seconds=time.monotonic() - begin,
        video=str(video), expert_future_actions_used=False, action_type=action_type,
        case_manifest_sha256=c['case_manifest_sha256']))
    print('COMB_EPISODE_COMPLETED', c['combination'], a.index, bool(task.eval_success), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
