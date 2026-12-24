"""Replay the original Held snapshot, with the knife inserted into Holder.

`--preflight-only` never requests a policy or creates an expert trajectory.
For model evaluation pass --port and --output; one isolated process per seed.
"""
import ssd_paths as paths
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

PROJECT = paths.PROJECT_DIR
sys.path[:0] = [str(PROJECT), str(PROJECT / 'RoboTwin'), str(PROJECT / 'RoboTwin/scripts')]
from custom_tasks.task3_held_wide_holder_ood.success_no_collision_v2 import SOURCE_PROTOCOL, CRITERION

PROMPT = None
PROTOCOL = None


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    temp.replace(p)


def prepare(config, index, directory):
    import sapien
    from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import (
        configure_runtime, simulation_args, verify_cameras)
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    source = Path(config['parent_dataset'])
    rowpath = Path(config['reference_initial_states']) / f'episode_{index:07d}.json'
    row = json.loads(rowpath.read_text())
    assert row['verified'] and row['initial_state_only']
    assert not row['expert_trajectory_generated'] and not row['future_placement_planning_executed']
    assert row['seed'] == config['seed_first'] + index
    assert row['target'] == 'knife' and row['destination'] == 'holder'
    assert row['arm'] == ('left' if index % 2 == 0 else 'right')
    assert row['target_side'] == row['arm'] and row['bowl_left'] == (row['arm'] == 'right')
    original_cfg = source / 'formal_collection/source/custom_tasks/task3_held_cutlery_bowl_holder/config.yaml'
    original_task = source / 'formal_collection/source/custom_tasks/task3_held_cutlery_bowl_holder/task.py'
    assert original_task.read_bytes() == (PROJECT/'custom_tasks/task3_held_cutlery_bowl_holder/task.py').read_bytes()
    cfg = yaml.safe_load(original_cfg.read_text())
    assert cfg['protocol'] == 'held_cutlery_upright_same_side_native_camera_v2'
    configure_runtime(cfg, directory)
    from custom_tasks.task3_held_wide_holder_ood.task_no_collision_v2 import Task3HeldWideHolderNoCollision as Task3HeldWideHolder
    task = Task3HeldWideHolder()
    try:
        task.setup_demo(now_ep_num=index, seed=row['seed'], job={
            'id': row['id'], 'variant': 'held', 'target': 'knife', 'destination': 'holder',
            'arm': row['arm'], 'target_side': row['arm'], 'bowl_left': row['bowl_left'],
            'seed': row['seed']}, **simulation_args(cfg, directory))
        assert task.instruction == 'Initially, you are holding a knife in your '+row['arm']+' gripper. Place the knife in the holder.'
        for fixture in task.fixtures:
            task.scene.remove_entity(fixture)
        task.fixtures = []
        # Advance PhysX before restoring the recorded held snapshot: entity
        # removal invalidates cached contacts, while stepping *after* restoring
        # the snapshot can move the knife several millimetres.
        task.scene.step()
        for arm, robot in row['robot_state'].items():
            entity = getattr(task.robot, arm + '_entity')
            entity.set_qpos(np.asarray(robot['qpos']))
            entity.set_qvel(np.asarray(robot['qvel']))
            joints = entity.get_active_joints()
            assert len(joints) == len(robot['joint_drive_targets'])
            for joint, value in zip(joints, robot['joint_drive_targets']):
                joint.set_drive_target(value)
            setattr(task.robot, arm + '_gripper_val', robot['gripper_value'])
        for name, pose in row['handoff']['supports'].items():
            task.supports[name].actor.set_pose(sapien.Pose(pose['position'], pose['quaternion']))
            task.support_centers[name] = pose['position'][:2]
        pose = row['handoff']['objects']['knife']
        task.tool.actor.set_pose(sapien.Pose(pose['position'], pose['quaternion']))
        rigid = task.tool.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        rigid.linear_velocity = np.asarray(row['tool_linear_velocity'])
        rigid.angular_velocity = np.asarray(row['tool_angular_velocity'])
        task.ee_to_tool = np.asarray(row['ee_to_tool'])
        handoff = task.scene_record()
        comparable = copy.deepcopy(handoff)
        for field in ('left_ee', 'right_ee'):
            q = np.asarray(comparable[field][3:])
            if q @ np.asarray(row['handoff'][field][3:]) < 0:
                comparable[field][3:] = (-q).tolist()
        error = state_error(row['handoff'], comparable)
        assert error < 1e-5, ('Original held handoff differs', error)
        camera = verify_cameras(task, cfg, directory)
        task.handoff_scene = handoff
        task.tracking = True
        task.held_for_placement = False
        task.previous_position = task.tool.get_pose().p.copy()
        task.stable_count = 0
        task.max_support_robot_impulse = 0.
        task.plan_success = True
        task.debug_directory = None
        # Original expert setup wraps planning for demo retiming. Policies
        # retain the normal action controller, as in the v13 evaluator.
        name = row['arm'] + '_plan_path'
        wrapped = getattr(task.robot, name)
        cells = dict(zip(getattr(wrapped, '__code__').co_freevars,
                         (cell.cell_contents for cell in (wrapped.__closure__ or ()))))
        if 'original' in cells:
            setattr(task.robot, name, cells['original'])
        task._update_render()
        obs = task.get_obs()['observation']
        assert set(obs) == set(config['native_cameras'])
        image_stats = {key: dict(shape=list(np.asarray(value['rgb']).shape),
                         std=float(np.asarray(value['rgb']).std())) for key, value in obs.items()}
        assert all(v['shape'] == [240, 320, 3] and v['std'] > 1 for v in image_stats.values())
        assert task.tool.get_pose().p[2] > .8
        assert abs(task.geometry['holder']['radius'] / .077 - 1.4) < .08
        assert not task.outcome()['success']
        proof = dict(verified=True, protocol=PROTOCOL, index=index, seed=row['seed'], arm=row['arm'],
            target_container='holder', bowl_empty=True, holder_horizontal_scale=1.4, prompt=PROMPT.format(arm=row['arm']),
            prompt_template=PROMPT,
            original_handoff_error=error, original_reference=str(rowpath), original_reference_sha256=digest(rowpath),
            original_config_sha256=digest(original_cfg), original_task_sha256=digest(original_task),
            held_tool=handoff['objects']['knife'],
            held_gripper=float(getattr(task.robot, 'get_'+row['arm']+'_gripper_val')()),
            cameras=image_stats, camera_contract=camera,
            original_success_criterion='task3_held_original_contact_stable125_release_inside_v1',
            v2_success_criterion=CRITERION, prompt_id=PROTOCOL,
            ood_expert_actions_generated=False, model_rollout_executed=False)
        assert proof['held_gripper'] < .8
        return task, proof, obs
    except BaseException:
        try:
            task.close_env()
        finally:
            raise


def evaluate(task, config, index, proof, output, port, first):
    import eval_policy_xpolicylab as native
    from types import SimpleNamespace
    action_type = os.environ['EVAL_ACTION_TYPE']
    expected_policy_horizon = int(os.environ['EVAL_POLICY_HORIZON'])
    plan = {'num_iter': int(os.environ['EVAL_NUM_ITER'])}
    port_arg = SimpleNamespace(port=port)
    if os.environ['EVAL_MODEL'] == 'pi05':
        import pi_client
        pi_client.install(native, plan, port_arg)
    elif os.environ['EVAL_MODEL'] == 'ddvla':
        import dd_client
        dd_client.install(native, plan, port_arg)
    else:
        assert os.environ['EVAL_MODEL'] in ('refinement', 'dream_vla_fm', 'openvla_oft', 'xpolicylab')
    task.eval_mode = True
    task.eval_video_log = True
    task.eval_success = False
    task.take_action_cnt = 0
    task.eval_video_path = None
    task.step_lim = config['max_control_steps']
    task.set_instruction(instruction=proof['prompt'])
    video = output/'video'/f'episode_{index:04d}_head.mp4'
    video.parent.mkdir(parents=True, exist_ok=True)
    head = first['head_camera']['rgb']
    h, w, c = head.shape
    assert c == 3
    encoder = subprocess.Popen([os.environ.get('DREAM_ROBOTWIN_FFMPEG', '/usr/bin/ffmpeg'), '-nostdin', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{w}x{h}',
        '-framerate', '10', '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx264',
        '-threads', '1', '-crf', '23', str(video)], stdin=subprocess.PIPE)
    physical = task.scene.step
    ticks = [0]
    def step():
        physical()
        ticks[0] += 1
        if ticks[0] % 25 == 0:
            task._update_render()
            task.cameras.update_picture()
            encoder.stdin.write(np.ascontiguousarray(task.cameras.get_rgb()['head_camera']['rgb']).tobytes())
    client = None
    try:
        task.scene.step = step
        encoder.stdin.write(np.ascontiguousarray(head).tobytes())
        client = native.build_policy_client(dict(protocol='ws', host='127.0.0.1', port=port,
            xpolicylab_root=str(paths.ROBOTWIN / "XPolicyLab"), evaluation_id=PROTOCOL,
            trial_id=str(index), action_case_id=f'knife_holder_{proof["arm"]}'))
        native.prepare_policy_case(client, 'Task3Held', proof['seed'], proof['prompt'], action_type)
        native.reset_policy(client)
        chunks = 0
        started = time.monotonic()
        while not native.is_episode_end(task):
            obs = task.get_obs()
            xobs = native.robotwin_obs_to_xpolicylab(obs, instruction=proof['prompt'],
                env_idx=0, frequency=30, task_env=task)
            client.call(func_name='update_obs', obs=xobs)
            actions = native.normalize_action_chunk(client.call(func_name='get_action'))
            assert len(actions) == expected_policy_horizon and len(actions) >= config['execution_horizon']
            for action in actions[:config['execution_horizon']]:
                flat, mode = native.xpolicylab_action_to_robotwin(action,
                    action_type=action_type, current_observation=obs)
                expected_mode, expected_dim = ('qpos', 14) if action_type == 'qpos' else ('ee', 16)
                assert mode == expected_mode and flat.shape == (expected_dim,) and np.isfinite(flat).all()
                task.take_action(flat, action_type=mode)
                if native.is_episode_end(task):
                    break
                obs = task.get_obs()
            chunks += 1
            save(output/'simulators'/f'episode_{index:04d}'/'current_episode.json', dict(index=index, seed=proof['seed'],
                chunks=chunks, control_steps=task.take_action_cnt, outcome=task.outcome()))
            print('COMB3_WIDE_HOLDER_POLICY_CHUNK', index, chunks, flush=True)
        task.scene.step = physical
        encoder.stdin.close()
        assert encoder.wait(timeout=60) == 0 and video.stat().st_size > 0
        encoder = None
        outcome = task.outcome()
        result = dict(index=index, seed=proof['seed'], success=bool(task.eval_success),
            outcome=outcome, prompt=proof['prompt'], protocol=PROTOCOL,
            success_criterion=CRITERION, expected_arm=proof['arm'],
            target_container='holder', bowl_empty=True, holder_horizontal_scale=1.4,
            initial_state_verified=str(output/'initial'/f'{index}.json'), target_side=proof['arm'], semantic_case='hand_back3',
            original_handoff_error=proof['original_handoff_error'],
            control_steps=task.take_action_cnt,
            chunks=chunks, seconds=time.monotonic()-started, video=str(video),
            ood_expert_actions_generated=False)
        result.update(model=os.environ['EVAL_MODEL'], checkpoint=os.environ['EVAL_CHECKPOINT'],
            checkpoint_step=int(os.environ['EVAL_STEP']), inference_setting=int(os.environ['EVAL_NUM_ITER']),
            prediction_horizon=expected_policy_horizon, execution_horizon=config['execution_horizon'],
            action_type=action_type, actions_file=str(Path(os.environ['EVAL_RUN_DIR'])/'actions.jsonl'))
        save(output/'episodes'/f'episode_{index:04d}.json', result)
        print('COMB3_WIDE_HOLDER_EPISODE_DONE', index, result['success'], flush=True)
    finally:
        task.scene.step = physical
        if client is not None:
            try: client.close()
            except Exception: pass
        if encoder is not None:
            try: encoder.stdin.close()
            except Exception: pass
            encoder.wait(timeout=15)
