"""Create one physically held OOD initial state, without a placement rollout."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import traceback

import numpy as np
import yaml

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import configure_runtime,simulation_args,verify_cameras


def initialize(task,job,config,directory,orientation):
    """Shared evaluation initialization: prepare the real grasp and stop there.

    A fixed orientation per arm is chosen before these 25 initializations, so
    neither future placement planning nor placement success selects a scene.
    """
    args=simulation_args(config,directory)
    args.update(job=job,prepared_orientation_command=orientation,save_data=False)
    task.setup_demo(now_ep_num=0,seed=job['seed'],**args)
    verify_cameras(task,config,directory)
    task.debug_directory=None
    task.record_requested=False
    # Frozen grasp() uses this command directly, bypassing placement_pose().
    # A hard guard makes accidental expert placement planning fail immediately.
    def forbidden_placement(*a,**kw):
        raise RuntimeError('OOD initial state generation must not plan expert placement')
    task.placement_pose=forbidden_placement
    task.grasp()
    assert task.plan_success and not task.fixtures
    assert task.max_grasp_drift<=.004
    task.handoff_scene=task.scene_record()
    task.prefix_path_counts={arm:len(getattr(task,arm+'_joint_path')) for arm in ('left','right')}
    return task.handoff_scene


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',required=True,type=Path)
    parser.add_argument('--job',required=True,type=Path)
    parser.add_argument('--frozen-task',required=True,type=Path)
    parser.add_argument('--orientations',required=True,type=Path)
    args=parser.parse_args()
    job=json.loads(args.job.read_text())
    assert job['ood'] and job['target']=='knife' and job['destination']=='holder'
    assert job['seed']==job['base_seed'], 'OOD seed changes are forbidden'
    config=yaml.safe_load((args.frozen_task/'config.yaml').read_text())
    configure_runtime(config,args.directory)
    from custom_tasks.task3_held_cutlery_bowl_holder.task import Task3Held
    sys.path.insert(0,str(args.frozen_task))
    from finalize_pilot import visibility
    orientation=json.loads(args.orientations.read_text())['orientations'][job['arm']]
    task=Task3Held();started=time.monotonic()
    result=dict(id=job['id'],seed=job['seed'],base_seed=job['seed'],arm=job['arm'],
        target=job['target'],destination=job['destination'],bowl_left=job['bowl_left'],
        target_side=job['target_side'],initial_state_only=True,excluded_from_training=True,
        expert_trajectory_generated=False,expert_video_generated=False,
        future_placement_planning_executed=False,verified=False)
    try:
        handoff=initialize(task,job,config,args.directory,orientation)
        camera=verify_cameras(task,config,args.directory)
        result.update(handoff=handoff,source_initial=task.source_initial,camera_contract=camera,
            prepared_orientation_command=orientation,initialization_grasp_drift_metres=task.max_grasp_drift)
        result['container_frustum_check']=visibility(job,result)
        pose=task.tool.get_pose();rotation=pose.to_transformation_matrix()[:3,:3]
        assert rotation[2,2]>=np.cos(np.deg2rad(35))
        head=camera['cameras']['head_camera'];matrix=np.array(head['pose_matrix']);k=np.array(head['intrinsic_matrix'])
        local=(np.array(pose.p)-matrix[:3,3])@matrix[:3,:3]
        pixel=[k[0,2]-k[0,0]*local[1]/local[0],k[1,2]-k[1,1]*local[2]/local[0]]
        assert local[0]>0 and abs(pixel[0]-k[0,2])<12 and pose.p[2]<.91
        assert (handoff['supports']['holder']['position'][0]<0)==(job['arm']=='left')
        observation=task.get_obs()['observation'];rgb_checks={}
        for name in ('head_camera','left_camera','right_camera'):
            rgb=np.asarray(observation[name]['rgb'])
            assert rgb.shape==(240,320,3) and rgb.dtype==np.uint8 and rgb.std()>1
            rgb_checks[name]=dict(shape=list(rgb.shape),sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        robot={}
        for arm in ('left','right'):
            entity=getattr(task.robot,arm+'_entity')
            robot[arm]=dict(qpos=entity.get_qpos().tolist(),qvel=entity.get_qvel().tolist(),
                joint_drive_targets=[float(j.get_drive_target()[0]) for j in entity.get_active_joints()],
                gripper_value=float(getattr(task.robot,'get_'+arm+'_gripper_val')()))
        assert robot[job['arm']]['gripper_value']<.8
        result.update(verified=True,robot_state=robot,ee_to_tool=task.ee_to_tool.tolist(),
            tool_center_pixel=pixel,functional_axis_z=float(rotation[2,2]),native_rgb_checks=rgb_checks,
            tool_linear_velocity=task.tool.actor.find_component_by_type(__import__('sapien').physx.PhysxRigidDynamicComponent).linear_velocity.tolist(),
            tool_angular_velocity=task.tool.actor.find_component_by_type(__import__('sapien').physx.PhysxRigidDynamicComponent).angular_velocity.tolist(),
            source_config_sha256=hashlib.sha256((args.frozen_task/'config.yaml').read_bytes()).hexdigest(),
            initialization_runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    except Exception as error:
        result.update(error=repr(error),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        try:task.close_env()
        except Exception:pass
        result['seconds']=time.monotonic()-started
        (args.directory/'initial_state.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print('INITIAL_STATE_RESULT '+json.dumps({k:result.get(k) for k in ('id','seed','verified','error','seconds')}),flush=True)
    return 0 if result['verified'] else 1


if __name__=='__main__':
    raise SystemExit(main())
