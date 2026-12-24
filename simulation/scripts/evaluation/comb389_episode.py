"""One fixed Comb3-v13 or dual-object Comb9 OOD rollout, using native tasks."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / 'RoboTwin/scripts')]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str) + '\n')
    temp.replace(path)


def prepare_three(c, index, directory):
    import sapien
    from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import configure_runtime, simulation_args, verify_cameras
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    data = Path(c['source_data'])
    source = Path(c.get('task_source', str(data / 'source')))
    expected = json.loads((data / 'evaluation/initial_states' / f'episode_{index:07d}.json').read_text())
    assert expected['verified'] and expected['initial_state_only']
    assert not expected['future_placement_planning_executed']
    assert expected['seed'] == 12730000 + index
    arm = 'left' if index % 2 == 0 else 'right'
    assert expected['arm'] == arm
    cfg = yaml.safe_load((source / 'config.yaml').read_text())
    assert cfg['protocol'] == 'comb3_held_shared_knife_spoon_grip_insert_v13'
    configure_runtime(cfg, directory)
    spec = importlib.util.spec_from_file_location('comb3_v13_frozen_task', source / 'task.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    task = module.Task3Held()
    job = dict(id=expected['id'], variant='held', split='evaluation', index=index,
               dataset_index=index, target='knife', destination='holder', arm=arm,
               target_side=arm, bowl_left=arm == 'right', seed=expected['seed'], base_seed=expected['seed'])
    setup = simulation_args(cfg, directory)
    setup.update(job=job, need_plan=True, save_data=False, eval_mode=False)
    task.setup_demo(now_ep_num=index, seed=job['seed'], **setup)
    # Restore only the accepted held scene. Never call grasp/play_once or any
    # expert placement planner; all models use the identical saved snapshot.
    for fixture in task.fixtures:
        task.scene.remove_actor(fixture)
    task.fixtures = []
    for side, robot in expected['robot_state'].items():
        entity = getattr(task.robot, side + '_entity')
        entity.set_qpos(np.asarray(robot['qpos']))
        entity.set_qvel(np.asarray(robot['qvel']))
        joints = entity.get_active_joints()
        assert len(joints) == len(robot['joint_drive_targets'])
        for joint, target in zip(joints, robot['joint_drive_targets']):
            joint.set_drive_target(target)
        setattr(task.robot, side + '_gripper_val', robot['gripper_value'])
    for name, pose in expected['handoff']['supports'].items():
        task.supports[name].actor.set_pose(sapien.Pose(pose['position'], pose['quaternion']))
        task.support_centers[name] = pose['position'][:2]
    pose = expected['handoff']['objects']['knife']
    task.tool.actor.set_pose(sapien.Pose(pose['position'], pose['quaternion']))
    rigid = task.tool.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
    rigid.linear_velocity = np.asarray(expected['tool_linear_velocity'])
    rigid.angular_velocity = np.asarray(expected['tool_angular_velocity'])
    task.ee_to_tool = np.asarray(expected['ee_to_tool'])
    actual = task.scene_record()
    comparable = copy.deepcopy(actual)
    for field in ['left_ee', 'right_ee']:
        if np.asarray(comparable[field][3:]) @ np.asarray(expected['handoff'][field][3:]) < 0:
            comparable[field][3:] = (-np.asarray(comparable[field][3:])).tolist()
    error = state_error(expected['handoff'], comparable)
    assert error < 1e-5, ('Held snapshot changed', error)
    camera = verify_cameras(task, cfg, directory)
    task.handoff_scene = actual
    task.tracking = True
    task.held_for_placement = False
    task.previous_position = task.tool.get_pose().p.copy()
    task.stable_count = 0
    task.max_support_robot_impulse = 0.
    task.plan_success = True
    task.debug_directory = None
    # The frozen expert wraps planning to retime demonstrations and reject
    # their excess motion. Policy actions use the native controller directly.
    name = arm + '_plan_path'
    wrapped = getattr(task.robot, name)
    cells = dict(zip(getattr(wrapped, '__code__').co_freevars,
                     (cell.cell_contents for cell in (wrapped.__closure__ or ()))))
    if 'original' in cells:
        setattr(task.robot, name, cells['original'])
    prompt = task.instruction
    save(directory / 'initialization_verified.json', dict(
        protocol=cfg['protocol'], job=job, reference_handoff_error=error,
        camera_contract=camera, expert_future_actions_used=False,
        initial_state_snapshot_restored=True, handoff=actual))
    return task, job['seed'], arm, prompt, cfg['protocol'], 'task3_held_original_contact_stable125_release_inside_v1'


def prepare_nine(c, index, directory):
    from custom_tasks.pick_mug_bottle_prior_shift.protocol import evaluation_cases, EVAL_PROTOCOL
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import configure_runtime, simulation_args
    cfg = yaml.safe_load(Path(c['scene_config']).read_text())
    configure_runtime(cfg, directory)
    from custom_tasks.pick_mug_bottle_prior_shift.task import pick_mug_bottle_prior_shift
    cases = evaluation_cases(c['source_data'])
    case = cases[index]
    task = pick_mug_bottle_prior_shift()
    setup = simulation_args(cfg, directory)
    setup.update(need_plan=True, save_data=False, eval_mode=False)
    task.setup_demo(now_ep_num=index, seed=case['seed'], kind='mug', side=case['side'],
                    instruction=case['instruction'], asset_root=c['asset_root'], **setup)
    assert set(task.objects) == {'mug', 'bottle'} and task.evaluation_protocol == EVAL_PROTOCOL
    assert task.mug.get_pose().p[0] * task.bottle.get_pose().p[0] < 0
    assert not task.outcome()['success']
    reference = Path(c['reference_initials']) / f'episode_{index:04d}.json'
    initial = dict(case=case, object_poses=task.initial_object_poses,
                   handle_yaw=task.handle_yaw, initial_pose=task.initial_pose)
    if reference.exists():
        old = json.loads(reference.read_text())
        assert old['case'] == case
        for kind in ['mug', 'bottle']:
            assert np.max(np.abs(np.asarray(old['object_poses'][kind]) - initial['object_poses'][kind])) < 1e-5
    else:
        save(reference, initial)
    save(directory / 'initialization_verified.json', dict(
        protocol=EVAL_PROTOCOL, **initial, expert_future_actions_used=False))
    return task, case['seed'], case['side'], case['instruction'], EVAL_PROTOCOL, 'comb9_dual_object_real_handle_grasp_lift4cm_v2'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--index', type=int, required=True)
    p.add_argument('--preflight-only', action='store_true')
    a = p.parse_args()
    c = yaml.safe_load(a.config.read_text())
    assert c['combination'] in (3, 9) and 0 <= a.index < 25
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
    setup = prepare_three if c['combination'] == 3 else prepare_nine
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


if __name__ == '__main__':
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
