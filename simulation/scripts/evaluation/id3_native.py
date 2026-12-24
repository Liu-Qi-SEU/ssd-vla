"""Evaluate a policy on one fixed Knife-to-Holder initial state."""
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
sys.path.insert(0, str(PROJECT))
# The native Robotwin adapter lives under RoboTwin/scripts rather than the
# project root.  Keep this import explicit so the frozen Task3 evaluator works
# in both the local bootstrap and the school mirror.
sys.path.insert(0, str(PROJECT / 'RoboTwin/scripts'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--index', type=int, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    data = Path(config['source_data'])
    source = data / 'formal_collection/source/custom_tasks/task3_held_cutlery_bowl_holder'
    for name in ['task.py', 'initial_state.py']:
        actual = PROJECT / 'custom_tasks/task3_held_cutlery_bowl_holder' / name
        if (source / name).exists():
            assert actual.read_bytes() == (source / name).read_bytes(), ('Task3 frozen source changed', name)
    from custom_tasks.task3_held_cutlery_bowl_holder.initial_state import initialize
    from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import configure_runtime
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    job=config['cases'][args.index].copy()
    orientation=job.pop('orientation')
    assert job['ood']==bool(config.get('ood')) and job['target']+'_to_'+job['destination']==config['condition']
    initial_file=Path(config['reference_initials'])/f'episode_{args.index:04d}.json'
    initial_file.parent.mkdir(exist_ok=True,parents=True)
    task_config = yaml.safe_load((source / 'config.yaml').read_text())
    out = Path(config['output'])
    directory = out / 'simulators' / f'episode_{args.index:04d}'
    directory.mkdir(parents=True, exist_ok=True)
    receipt = out / 'episodes' / f'episode_{args.index:04d}.json'
    if receipt.exists():
        print('ALREADY_COMPLETE', args.index, flush=True)
        return
    task_config['runtime']['curobo_source']=os.environ['DREAM_CUROBO_PYTHONPATH']
    configure_runtime(task_config, directory)
    from custom_tasks.task3_held_cutlery_bowl_holder.task import Task3Held
    import eval_policy_xpolicylab as native
    started = time.monotonic()
    task = Task3Held()
    client = encoder = None
    physical_step = None
    try:
        if initial_file.exists():
            from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import simulation_args, verify_cameras
            args0 = simulation_args(task_config, directory)
            args0.update(job=job, prepared_orientation_command=orientation, save_data=False)
            task.setup_demo(now_ep_num=0, seed=job['seed'], **args0)
            verify_cameras(task, task_config, directory)
            for fixture in task.fixtures:
                task.scene.remove_entity(fixture)
            task.fixtures = []
            task.record_requested = False
            task.debug_directory = None
            task.plan_success = True
            prepared = None
        else:
            prepared = initialize(task, job, task_config, directory, orientation)
        # cuRobo can choose different valid preparation paths on different GPUs.
        # Restore the accepted initial-state snapshot, which contains only the
        # already-held scene and no placement action or future expert trajectory.
        import sapien
        import fcntl
        with initial_file.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not initial_file.exists():
                robot={}
                for arm in ('left','right'):
                    entity=getattr(task.robot,arm+'_entity')
                    robot[arm]=dict(qpos=entity.get_qpos().tolist(),qvel=entity.get_qvel().tolist(),
                        joint_drive_targets=[float(j.get_drive_target()[0]) for j in entity.get_active_joints()],
                        gripper_value=float(getattr(task.robot,'get_'+arm+'_gripper_val')()))
                assert robot[job['arm']]['gripper_value']<.8
                rigid=task.tool.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                snapshot=dict(job=job,orientation=orientation,robot_state=robot,handoff=prepared,
                    ee_to_tool=task.ee_to_tool.tolist(),tool_linear_velocity=rigid.linear_velocity.tolist(),
                    tool_angular_velocity=rigid.angular_velocity.tolist(),expert_placement_planned=False)
                tmp=initial_file.with_suffix('.tmp')
                tmp.write_text(json.dumps(snapshot))
                tmp.replace(initial_file)
            expected=json.loads(initial_file.read_text())
            assert job==expected['job'] and orientation==expected['orientation']
        for arm, saved in expected['robot_state'].items():
            entity = getattr(task.robot, arm + '_entity')
            entity.set_qpos(np.asarray(saved['qpos']))
            entity.set_qvel(np.asarray(saved['qvel']))
            joints = entity.get_active_joints()
            assert len(joints) == len(saved['joint_drive_targets'])
            for joint, target in zip(joints, saved['joint_drive_targets']):
                joint.set_drive_target(target)
            setattr(task.robot, arm + '_gripper_val', saved['gripper_value'])
        for key, pose in expected['handoff']['supports'].items():
            task.supports[key].actor.set_pose(sapien.Pose(pose['position'], pose['quaternion']))
            task.support_centers[key] = pose['position'][:2]
        pose = expected['handoff']['objects'][job['target']]
        task.tool.actor.set_pose(sapien.Pose(pose['position'], pose['quaternion']))
        rigid = task.tool.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        rigid.linear_velocity = np.asarray(expected['tool_linear_velocity'])
        rigid.angular_velocity = np.asarray(expected['tool_angular_velocity'])
        task.ee_to_tool = np.asarray(expected['ee_to_tool'])
        task.handoff_scene = task.scene_record()
        handoff = task.handoff_scene
        # Native FK may serialize q or -q for the same wrist orientation.
        # Align only that representation before applying the unchanged 1e-5
        # scene tolerance; positions and physical orientations are not altered.
        comparable = copy.deepcopy(handoff)
        for field in ('left_ee', 'right_ee'):
            reference_q = np.asarray(expected['handoff'][field][3:])
            actual_q = np.asarray(comparable[field][3:])
            if float(reference_q @ actual_q) < 0:
                comparable[field][3:] = (-actual_q).tolist()
        error = state_error(expected['handoff'], comparable)
        (directory / 'handoff_comparison.json').write_text(json.dumps(dict(
            reference=expected['handoff'], actual=handoff, maximum_error=error), indent=2)+'\n')
        assert error < 1e-5, ('Fixed initial-state mismatch', error)
        task.tracking = True
        task.previous_position = task.tool.get_pose().p.copy()
        task.stable_count = 0
        task.max_support_robot_impulse = 0.
        task.eval_mode = True
        task.eval_video_log = True
        task.eval_success = False
        task.take_action_cnt = 0
        task.eval_video_path = None
        # Same native controller as comb389_episode after physical handoff.
        name = job['arm'] + '_plan_path'
        wrapped = getattr(task.robot, name)
        cells = dict(zip(wrapped.__code__.co_freevars, (v.cell_contents for v in wrapped.__closure__ or ())))
        assert 'original' in cells and callable(cells['original'])
        setattr(task.robot, name, cells['original'])
        prompt = task.instruction
        task.set_instruction(instruction=prompt)
        video = out / 'video' / f'episode{args.index}.mp4'
        video.parent.mkdir(parents=True, exist_ok=True)
        initial = dict(seed=job['seed'], job=job, reference_handoff_error=error, handoff=handoff,
                       initial_state_snapshot_restored=True, preparation_before_restore=prepared,
                       reference=str(initial_file))
        (directory / 'initialization_verified.json').write_text(json.dumps(initial, indent=2) + '\n')
        if args.preflight_only:
            print('TASK3_INITIALIZATION_VERIFIED', json.dumps(initial), flush=True)
            return
        encoder = subprocess.Popen(['/usr/bin/ffmpeg', '-y', '-loglevel', 'error', '-threads', '1',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', '320x240', '-framerate', '10',
            '-i', '-', '-pix_fmt', 'yuv420p', '-c:v', 'libx264', '-threads', '1', '-crf', '23', str(video)],
            stdin=subprocess.PIPE)
        physical_step = task.scene.step
        ticks = [0]
        def step():
            physical_step()
            ticks[0] += 1
            if ticks[0] % 25 == 0:
                task._update_render()
                task.cameras.update_picture()
                rgb = task.cameras.get_rgb()['head_camera']['rgb']
                encoder.stdin.write(np.ascontiguousarray(rgb).tobytes())
        task.scene.step = step
        encoder.stdin.write(np.ascontiguousarray(task.get_obs()['observation']['head_camera']['rgb']).tobytes())
        client = native.build_policy_client(dict(protocol='ws', host='127.0.0.1', port=config['port'],
            xpolicylab_root=str(paths.ROBOTWIN / "XPolicyLab"), evaluation_id=config['name'],
            trial_id=str(args.index), action_case_id=job['id']))
        native.prepare_policy_case(client, task_config['task_name'], job['seed'], prompt, 'ee')
        native.reset_policy(client)
        chunks = 0
        while not native.is_episode_end(task):
            observation = task.get_obs()
            xobs = native.robotwin_obs_to_xpolicylab(observation, instruction=prompt, env_idx=0, frequency=30, task_env=task)
            client.call(func_name='update_obs', obs=xobs)
            actions = native.normalize_action_chunk(client.call(func_name='get_action'))
            assert len(actions) == config['action_chunk'] == 25
            for action in actions[:config['execution_horizon']]:
                flat, mode = native.xpolicylab_action_to_robotwin(action, action_type='ee', current_observation=observation)
                assert mode == 'ee' and flat.shape == (16,) and np.isfinite(flat).all()
                task.take_action(flat, action_type='ee')
                if native.is_episode_end(task):
                    break
                observation = task.get_obs()
            chunks += 1
            value = dict(index=args.index, seed=job['seed'], control_steps=task.take_action_cnt,
                         chunks=chunks, outcome=task.outcome(), updated=time.time())
            (out / 'current_episode.json').write_text(json.dumps(value, indent=2) + '\n')
            print('TASK3_POLICY_CHUNK_EXECUTED', json.dumps(value), flush=True)
        task.scene.step = physical_step
        physical_step = None
        encoder.stdin.close()
        assert encoder.wait(timeout=30) == 0 and video.stat().st_size > 0
        encoder = None
        receipt.parent.mkdir(parents=True, exist_ok=True)
        row = dict(episode_index=args.index, seed=job['seed'], condition=config['condition'],task_protocol=config['task_protocol'],
                   success=bool(task.eval_success), outcome=task.outcome(), video=str(video),
                   execution_arm=job['arm'], prompt=prompt, control_steps=task.take_action_cnt,
                   chunks=chunks, seconds=time.monotonic()-started, reference_handoff_error=error,
                   success_criterion='task3_held_original_contact_stable125_release_inside_v1',
                   policy_controller="native_after_handoff", initial_state_only_reference=True, expert_future_actions_used=False)
        receipt.write_text(json.dumps(row, indent=2) + '\n')
        print('TASK3_EPISODE_COMPLETED', json.dumps(row), flush=True)
    finally:
        if physical_step is not None:
            task.scene.step = physical_step
        if encoder is not None:
            encoder.stdin.close()
            encoder.wait(timeout=30)
        if client is not None:
            native.close_policy_client(client)
        task.close_env()


if __name__ == '__main__':
    main()
