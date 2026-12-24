"""Frozen prior-shift OOD scenes and real Task1-Held policy rollouts.

Only the physical grasp/lift/jitter initialization is replayed. No expert
placement action, attachment, object reset, or train trajectory is evaluated.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=lambda x: x.tolist()) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config',type=Path)
    p.add_argument('--index',type=int)
    a=p.parse_args()
    plan=yaml.safe_load(a.config.read_text())
    a.initialize=os.getenv('INIT_ONLY')=='1'
    a.scene=plan['pair']+f'_{a.index:02d}'
    a.job=plan['name']
    a.port=plan['port']
    arc=Path(plan['frozen'])
    frozen = json.loads((arc/'scene_manifest.json').read_text())
    scene = next(s for s in frozen['scenes'] if s['id'] == a.scene)
    assert hashlib.sha256((arc/'scene_manifest.json').read_bytes()).hexdigest() == plan['scene_manifest_sha256']
    scene_dir = arc/'scenes'/scene['id']
    job=plan
    out=Path(plan['output'])/'simulators'/a.scene
    out.mkdir(parents=True, exist_ok=True)
    if (out/'episode.json').exists() or (a.initialize and (scene_dir/'ready.json').exists()):
        print('ALREADY_COMPLETE', str(out), flush=True)
        return
    config = yaml.safe_load((arc/'templates'/scene['template']/'scene.yaml').read_text())
    config['runtime'].update(assets=plan['assets'], curobo_source=os.environ['DREAM_CUROBO_PYTHONPATH'])
    config['scene']['asset_root'] = str(arc/'assets')
    from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import configure_runtime, simulation_args, verify_cameras
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    runtime = configure_runtime(config, out)
    sys.path.insert(0, str(Path(runtime)/'scripts'))
    from custom_tasks.task1_held_cup_bowl_plate_rack.centered_task import CenteredCollectionTask
    import imageio.v2 as imageio
    task = CenteredCollectionTask()
    if a.initialize:
        paths_file = arc/'templates'/scene['template']/'grasp_lift_only.pkl'
    else:
        ready = json.loads((scene_dir/'ready.json').read_text())
        assert ready['scene'] == scene and ready['verified']
        paths_file = scene_dir/'held_prefix.pkl'
        assert hashlib.sha256(paths_file.read_bytes()).hexdigest() == ready['prefix_sha256']
    paths = pickle.loads(paths_file.read_bytes())
    sim = simulation_args(config, out)
    sim.update(paths)
    sim.update(need_plan=False, held_jitter=scene['held_jitter'], replay_held_jitter=not a.initialize)
    task.setup_demo(now_ep_num=scene['index'], seed=scene['seed'], pair=scene['pair'].split('_'),
                    layout=scene['layout'], target=scene['target'], initialization_order=scene['initialization_order'], **sim)
    task.debug_directory = None
    if not a.initialize:scene=dict(scene,target=plan['id_target'],condition=plan['condition'])
    task.target=scene['target']
    task.execution_arm=next(k for k,v in task.assignment.items() if v==task.target)
    task.prepare_handoff()
    # Explicit evaluation-only protocol: initialization/expert collection keep
    # their historical physics gates; model actions use the approved criterion.
    if not a.initialize and plan.get('success_protocol_file'):
        from custom_tasks.ood_benchmarks.task1_held_placement_protocol import install_protocol
        protocol_path = PROJECT / plan['success_protocol_file']
        protocol = yaml.safe_load(protocol_path.read_text())
        assert protocol['id'] == plan['success_criterion']
        install_protocol(task, protocol)
        save(out/'success_protocol.json', dict(protocol=protocol,
            source=str(protocol_path), sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest()))
    cameras = verify_cameras(task, config, out)
    legal, excess = task.planned_joints_legal()
    assert legal and task.plan_success, ('Illegal initialization', excess)
    assert set(task.prefix_path_counts.values()) == {4}
    obs = task.get_obs()
    images = {}
    for name in ('head_camera', 'left_camera', 'right_camera'):
        rgb = obs['observation'][name]['rgb']
        assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
        imageio.imwrite(out/(name+'.png'), rgb)
        images[name] = hashlib.sha256(rgb.tobytes()).hexdigest()
    if a.initialize:
        physical_paths = {side+'_joint_path':getattr(task, side+'_joint_path')[:4] for side in ('left', 'right')}
        assert all(len(v) == 4 for v in physical_paths.values())
        prefix = scene_dir/'held_prefix.pkl'
        prefix.write_bytes(pickle.dumps(physical_paths))
        save(scene_dir/'ready.json', dict(verified=True, scene=scene, handoff=task.handoff,
             baseline_handoff=task.baseline_handoff, grasp_checks=task.grasp_checks,
             perturbation_checks=task.perturbation_checks, prefix_path_counts=task.prefix_path_counts,
             prefix_sha256=hashlib.sha256(prefix.read_bytes()).hexdigest(), camera_contract=cameras,
             initial_frame_sha256=images, model_actions_executed=0, frozen_at=time.time()))
        task.close_env()
        print('TASK1_HELD_SCENE_READY', scene['id'], flush=True)
        return
    error = state_error(ready['handoff'], task.handoff)
    assert error < plan['initial_state_tolerance'], ('Held initial state mismatch', error)
    # Planning filters for expert data admission must not reject model actions.
    for arm in ('left', 'right'):
        wrapped = getattr(task.robot, arm+'_plan_path')
        defaults = getattr(wrapped, '__kwdefaults__', None) or {}
        if '_native' in defaults:
            setattr(task.robot, arm+'_plan_path', defaults['_native'])
    task.need_plan = True
    task.step_lim = plan['max_control_steps']
    task.eval_success = False
    task.take_action_cnt = 0
    prompt = f"Place the {scene['target']} on the rack."
    task.set_instruction(instruction=prompt)
    save(out/'initial_state_verified.json', dict(scene=scene, handoff=task.handoff,
        reference_error=error, camera_contract=cameras, frame_sha256=images,
        reference_frame_sha256=ready['initial_frame_sha256'], initialization_only=True,
        expert_placement_executed=False, success_criterion=plan['success_criterion']))
    import eval_policy_xpolicylab as native
    client = native.build_policy_client(dict(protocol='ws', host='127.0.0.1', port=a.port,
        xpolicylab_root=plan['xpolicylab'], evaluation_id=plan['name']+'/'+a.job,
        trial_id=scene['id'], action_case_id=scene['id']))
    video = out/'head.mp4'
    encoder = subprocess.Popen([plan['ffmpeg'], '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
        '-video_size', '320x240', '-framerate', '10', '-i', '-', '-pix_fmt', 'yuv420p',
        '-c:v', 'libx264', '-crf', '23', str(video)], stdin=subprocess.PIPE)
    task._set_eval_video_ffmpeg(encoder)
    task.eval_video_path = None
    physical_step = task.scene.step
    video_steps = [0]
    def step():
        physical_step()
        video_steps[0] += 1
        if video_steps[0] % 25 == 0:
            task._update_render()
            task.cameras.update_picture()
            encoder.stdin.write(np.ascontiguousarray(task.cameras.get_rgb()['head_camera']['rgb']).tobytes())
    task.scene.step = step
    encoder.stdin.write(np.ascontiguousarray(obs['observation']['head_camera']['rgb']).tobytes())
    chunks = 0
    started = time.monotonic()
    try:
        native.prepare_policy_case(client, config['task_name'], scene['seed'], prompt, 'ee')
        native.reset_policy(client)
        while not native.is_episode_end(task):
            obs = task.get_obs()
            xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=prompt, env_idx=0, frequency=30, task_env=task)
            client.call(func_name='update_obs', obs=xobs)
            actions = native.normalize_action_chunk(client.call(func_name='get_action'))
            assert len(actions) == plan['action_chunk'] == 25
            for action in actions[:plan['execution_horizon']]:
                flat, mode = native.xpolicylab_action_to_robotwin(action, action_type='ee', current_observation=obs)
                assert mode == 'ee' and flat.shape == (16,) and np.isfinite(flat).all()
                task.take_action(flat, action_type='ee')
                if native.is_episode_end(task):
                    break
                obs = task.get_obs()
            chunks += 1
            save(out/'progress.json', dict(scene=scene['id'], job=a.job, control_steps=task.take_action_cnt,
                chunks=chunks, outcome=task.outcome(), time=time.time()))
            print('TASK1_HELD_POLICY_CHUNK_EXECUTED', json.dumps(dict(scene=scene['id'], control_steps=task.take_action_cnt,
                chunks=chunks)), flush=True)
        outcome = task.outcome()
        success = bool(task.eval_success)
        final = task.scene_record()
    finally:
        task.scene.step = physical_step
        task._del_eval_video_ffmpeg()
        code = encoder.wait(timeout=30)
        native.close_policy_client(client)
    assert code == 0 and video.stat().st_size > 0
    probe = json.loads(subprocess.check_output([plan['ffprobe'], '-v', 'error', '-count_frames',
        '-select_streams', 'v:0', '-show_entries', 'stream=width,height,nb_read_frames', '-of', 'json', str(video)], text=True))
    stream = probe['streams'][0]
    assert (stream['width'], stream['height']) == (320, 240) and int(stream['nb_read_frames']) > 0
    moved = {k:float(np.linalg.norm(np.array(final['objects'][k]['position'])-task.handoff['objects'][k]['position']))
             for k in task.pair}
    releases = {side:bool(task.is_left_gripper_open() if side == 'left' else task.is_right_gripper_open()) for side in ('left', 'right')}
    save(Path(plan['output'])/'episodes'/f'episode_{a.index:04d}.json', dict(seed=scene['seed'],task_protocol=plan['task_protocol'],episode_index=a.index,scene=scene, job=a.job, step=job['step'], model=job['model'], prompt=prompt,
        success=success, outcome=outcome, control_steps=task.take_action_cnt, chunks=chunks,
        final=final, object_displacement_m=moved, final_gripper_open=releases, seconds=time.monotonic()-started,
        initial_state_error=error, video=str(video), video_verification=probe,
        success_criterion=plan['success_criterion'], expert_placement_executed=False, ended=time.time()))
    task.close_env()
    print('TASK1_HELD_EPISODE_COMPLETE', scene['id'], success, flush=True)


if __name__ == '__main__':
    main()
