"""One frozen Comb8 ID or disposal OOD scene, native action loop and original Task8 success predicate."""
import argparse
import copy
import hashlib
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
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(paths.ROBOTWIN / 'scripts'))
from custom_tasks.ood_benchmarks.task8_lid_open_protocol import (
    LEGACY_PROTOCOL_ID, PROTOCOL_ID, install_protocol, validate_protocol,
)


def save(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
    tmp.write_text(json.dumps(row, ensure_ascii=False, indent=2, default=str) + '\n')
    tmp.replace(path)


def checked_scene(config, index, specification):
    # Match the frozen layout independently of which wording the policy sees.
    spec = dict((config.get('scenes') or config['cases'])[index])
    spec.pop('initial_scene', None)
    expected = specification(index * 2 + int(config['target'] == 'drawer'))
    expected.update(split='evaluation', index=index, seed=990000 + index)
    if config.get('prompt_protocol') or config.get('split') == 'OOD':
        if (config.get('prompt_protocol') != 'comb8_disposal_vs_storage_prompt_v1'
                or config['target'] != 'bin'):
            raise ValueError('Unknown Comb08 OOD condition')
        expected.update(split='ood_evaluation', instruction='Open the one meant for disposal rather than storage.')
    if spec != expected or spec['target'] != config['target']:
        raise ValueError('Comb08 scene or instruction does not match the requested condition')
    return spec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    c = yaml.safe_load(args.config.read_text())
    criterion = c.get('success_criterion', LEGACY_PROTOCOL_ID)
    if criterion not in (LEGACY_PROTOCOL_ID, PROTOCOL_ID):
        raise ValueError('Unknown Comb8 success criterion')
    if criterion == PROTOCOL_ID:
        validate_protocol(c['success_protocol'])
    assert 0 <= args.index < 25 and c['episodes'] == 25
    index = args.index
    from custom_tasks.task8_open_bin_drawer.protocol import specification
    from custom_tasks.task8_open_bin_drawer.run import scene_error
    spec = checked_scene(c, index, specification)
    scene_cfg = yaml.safe_load(Path(c['scene_config']).read_text())
    assert scene_cfg['scene']['asset_root'] == c['asset_root']
    assert scene_cfg['protocol'] == c['task_protocol']
    from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import configure_runtime, simulation_args
    out = Path(c['output'])
    receipt = out / 'episodes' / f'episode_{index:04d}.json'
    if receipt.exists():
        row = json.loads(receipt.read_text())
        assert row['seed'] == spec['seed'] and row['prompt'] == spec['instruction']
        assert row['success_criterion'] == criterion, 'Do not mix scoring protocols'
        assert Path(row['video']).stat().st_size > 0
        print('ALREADY_COMPLETE', index, flush=True)
        return
    directory = out / 'simulators' / f'episode_{index:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    private_curobo = os.environ.get('DREAM_ROBOTWIN_PRIVATE_CUROBO_PYTHONPATH')
    if private_curobo:
        scene_cfg = copy.deepcopy(scene_cfg)
        scene_cfg['runtime']['curobo_source'] = private_curobo
    configure_runtime(scene_cfg, directory)
    from custom_tasks.task8_open_bin_drawer.task import task8_open_bin_drawer
    import eval_policy_xpolicylab as native
    import imageio.v2 as imageio
    started = time.monotonic()
    task = task8_open_bin_drawer()
    client = encoder = physical_step = geometry_stream = None
    try:
        setup = simulation_args(scene_cfg, directory)
        setup.update(spec=copy.deepcopy(spec), eval_mode=True, eval_video_log=True,
                     collect_data=False, save_data=False, need_plan=True)
        task.setup_demo(now_ep_num=index, seed=spec['seed'], **setup)
        task.debug_directory = None
        for arm in ('left', 'right'):
            wrapped = getattr(task.robot, arm + '_plan_path')
            original = (getattr(wrapped, '__kwdefaults__', None) or {}).get('_native')
            if original is not None:
                setattr(task.robot, arm + '_plan_path', original)
        task.lid_initial = task.lid.get_pose().p.copy()
        task.max_lid_motion = 0.
        task.max_drawer_opening = 0.
        task.ever_target_contact = False
        task.finger_contacts = []
        task.bilateral_contact = False
        task.begin_policy()
        if criterion == PROTOCOL_ID:
            install_protocol(task, c['success_protocol'])
        task.set_instruction(instruction=spec['instruction'])
        task.step_lim = int(c['max_control_steps'])
        initial = task.initial_scene
        reference = Path(c['reference_initials']) / f'episode_{index:04d}.json'
        if reference.exists():
            old = json.loads(reference.read_text())
            assert old['spec'] == spec and old['task_protocol'] == scene_cfg['protocol']
            error = scene_error(old['initial_scene'], initial)
            assert error < 1e-5, ('Fixed scene mismatch', error)
        else:
            error = 0.
            save(reference, dict(spec=spec, initial_scene=initial, task_protocol=scene_cfg['protocol'],
                                 source='native Task8 setup_demo before any policy action'))
        assert task.framing_verification['verified']
        head = task.get_obs()['observation']['head_camera']['rgb']
        assert head.shape == (240, 320, 3), head.shape
        imageio.imwrite(directory / 'initial_head.png', head)
        save(directory / 'initial_verification.json', dict(spec=spec, initial_scene=initial,
            reference_error=error, framing=task.framing_verification, no_expert_actions=True))
        if args.preflight_only:
            print('TASK8_PREFLIGHT_VERIFIED', index, flush=True)
            return
        video = out / 'video' / f'episode_{index:04d}_head.mp4'
        video.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen([os.environ.get('DREAM_ROBOTWIN_FFMPEG', '/usr/bin/ffmpeg'), '-nostdin', '-y', '-loglevel', 'error',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '320x240', '-framerate', '10',
            '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-threads', '1', '-crf', '23', str(video)],
            stdin=subprocess.PIPE)
        task._set_eval_video_ffmpeg(encoder)
        task.eval_video_path = None
        geometry_trace = out / 'geometry' / f'episode_{index:04d}.jsonl'
        if criterion == PROTOCOL_ID:
            geometry_trace.parent.mkdir(parents=True, exist_ok=True)
            geometry_stream = geometry_trace.open('w')
        def write_geometry():
            if geometry_stream is not None:
                geometry_stream.write(json.dumps(dict(
                    body_pose=task.bin_body.get_pose().to_transformation_matrix().tolist(),
                    lid_pose=task.lid.get_pose().to_transformation_matrix().tolist(),
                    opening=task.outcome()['lid_opening'])) + '\n')
        write_geometry()
        physical_step = task.scene.step
        ticks = [0]
        opening_logged = [False]
        def video_step():
            physical_step()
            ticks[0] += 1
            first_open = (criterion == PROTOCOL_ID and task.lid_open_tracker.ever_opened
                          and not opening_logged[0])
            if first_open or ticks[0] % 25 == 0:
                write_geometry()
                if first_open:
                    opening_logged[0] = True
            if ticks[0] % 25 == 0:
                task._update_render()
                task.cameras.update_picture()
                encoder.stdin.write(np.ascontiguousarray(task.cameras.get_rgb()['head_camera']['rgb']).tobytes())
        task.scene.step = video_step
        encoder.stdin.write(np.ascontiguousarray(head).tobytes())
        client = native.build_policy_client(dict(protocol='ws', host='127.0.0.1', port=c['port'],
            xpolicylab_root=c['xpolicylab_root'],
            evaluation_id=c.get('evaluation_id', 'comb8-trashbin-purpose-ood25'),
            trial_id=str(index), action_case_id=spec['target']))
        native.prepare_policy_case(client, scene_cfg['task_name'], spec['seed'], spec['instruction'], 'ee')
        native.reset_policy(client)
        task.eval_success = False
        task.take_action_cnt = 0
        chunks = 0
        while not native.is_episode_end(task):
            obs = task.get_obs()
            xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=spec['instruction'], env_idx=0,
                                                       frequency=30, task_env=task)
            client.call(func_name='update_obs', obs=xobs)
            actions = native.normalize_action_chunk(client.call(func_name='get_action'))
            assert len(actions) == c['action_chunk'] == 25
            for action in actions[:c['execution_horizon']]:
                flat, mode = native.xpolicylab_action_to_robotwin(action, action_type='ee',
                                                                  current_observation=obs)
                assert mode == 'ee' and flat.shape == (16,) and np.isfinite(flat).all()
                task.take_action(flat, action_type='ee')
                if native.is_episode_end(task):
                    break
                obs = task.get_obs()
            chunks += 1
            save(out / 'current_episode.json', dict(index=index, chunks=chunks,
                 control_steps=task.take_action_cnt, outcome=task.outcome()))
            print('TASK8_POLICY_CHUNK_EXECUTED', index, chunks, task.take_action_cnt, flush=True)
        task.scene.step = physical_step
        physical_step = None
        write_geometry()
        encoder.stdin.close()
        assert encoder.wait(timeout=60) == 0 and video.stat().st_size > 0
        encoder = None
        row = dict(episode_index=index, seed=spec['seed'], target=spec['target'],
            expected_arm=spec['expected_arm'], prompt=spec['instruction'], success=bool(task.eval_success),
            outcome=task.outcome(), control_steps=task.take_action_cnt, chunks=chunks,
            video=str(video), success_criterion=criterion,
            task_protocol=scene_cfg['protocol'], reference_initial_error=error,
            expert_future_actions_used=False, seconds=time.monotonic()-started)
        if criterion == PROTOCOL_ID:
            row['geometry_trace'] = str(geometry_trace)
            row['success_protocol'] = c['success_protocol']
        if c.get('prompt_protocol'):
            row.update(prompt_protocol=c['prompt_protocol'], checkpoint_step=c['step'],
                       sampling_steps=c['calls'], training_data_version=c['training_data_version'])
        save(receipt, row)
        print('TASK8_EPISODE_COMPLETED', json.dumps(row), flush=True)
    finally:
        if geometry_stream is not None:
            geometry_stream.close()
        if physical_step is not None:
            task.scene.step = physical_step
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait(timeout=60)
        if client is not None:
            native.close_policy_client(client)
        task.close_env()


if __name__ == '__main__':
    main()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
