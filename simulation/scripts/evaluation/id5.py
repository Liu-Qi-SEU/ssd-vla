"""One full pick-and-stack policy rollout from an untouched, fixed table scene."""
import ssd_paths as paths
from pathlib import Path
import argparse
import copy
import faulthandler
import json
import os
import signal
import subprocess
import sys
import time
import yaml

PROJECT=paths.PROJECT_DIR
sys.path.insert(0,str(Path(__file__).parent))
sys.path.insert(0,str(PROJECT))
faulthandler.enable()
faulthandler.register(signal.SIGUSR1)


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2,default=str)+'\n');temp.replace(path)



def freeze(path,new):
    import fcntl
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not path.exists():
            tmp=path.with_suffix('.tmp')
            tmp.write_text(json.dumps(new,default=lambda a:a.tolist(),allow_nan=False))
            tmp.replace(path)
        return json.loads(path.read_text())

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--condition');p.add_argument('--index',type=int,required=True)
    p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    c=yaml.safe_load(a.config.read_text());assert c['episodes']==100 and 0<=a.index<100
    condition=next(x for x in c['conditions'] if x['name']==c['condition'])
    data=Path(c['source_data']);config=yaml.safe_load((data/'source/config.yaml').read_text())
    assert c['success_criterion']=='task5_held_alignment5cm_choice_v1'
    assert c['alignment_tolerance_m']==.05 and c['held']
    config['scene']['success_xy_tolerance']=.05
    out = Path(c['output'])
    out.mkdir(parents=True,exist_ok=True);receipt=out/'episodes'/f'episode_{a.index:04d}.json'
    if receipt.exists():
        old=json.loads(receipt.read_text());assert old['success_criterion']==c['success_criterion'] and Path(old['video']).exists()
        print('ALREADY_COMPLETE',a.index,flush=True);return
    # Each simulator owns its config/cache overlay. No shared camera/planner edits.
    from custom_tasks.task5_stack_spatial_composition.run import configure_runtime,simulation_args,state_error
    runtime=configure_runtime(config,Path(c['log_root'])/'simulators'/condition['name']/f'episode_{a.index:04d}')
    sys.path.insert(0,str(Path(runtime)/'scripts'))
    if c.get('held'):
        from custom_tasks.task5_stack_spatial_composition_held.simulation.task import task5_stack_spatial_composition
    else:
        from custom_tasks.task5_stack_spatial_composition.task import task5_stack_spatial_composition
    from custom_tasks.task5_stack_spatial_composition.protocol import instruction
    import numpy as np
    import imageio.v2 as imageio
    import eval_policy_xpolicylab as native
    reference=json.loads((data/'evaluation/records'/f'episode_{a.index:07d}.json').read_text()) if a.index<25 else dict(seed=910000+a.index,layout_index=a.index)
    seed=reference['seed'];layout=reference['layout_index'];target=condition['target'];destination=condition['destination']
    args=simulation_args(config,out)
    args.update(eval_mode=True,eval_video_log=True,collect_data=False,eval_video_save_dir=str(out/'video'),
                policy_name='SSD-VLA',ckpt_setting=Path(c['checkpoint']).name if c.get('checkpoint') else 'step'+str(c.get('checkpoint_step',10000)),need_plan=True,save_data=False,layout_index=layout)
    task=task5_stack_spatial_composition();started=time.monotonic()
    task.setup_demo(now_ep_num=a.index,seed=seed,target_category=target,destination=destination,**copy.deepcopy(args))
    # Validate the table before the scripted handoff; only the held suffix is scored.
    assert not task.grasp_lift_success and task.handoff_scene is None and task.tracking
    table_initial = task.scene_record()
    if c.get('held'):
        task.prepare_handoff()
        assert task.grasp_lift_success and task.handoff_scene is not None
        assert task.max_grasp_drift < .004
        task.stable_count = 0
        task.max_inactive_displacement = 0.
        task.max_base_displacement = 0.
    initial=task.scene_record();assert initial['execution_arm']==destination
    error=None
    if target=='plate':
        expected=reference['table_initial'] if a.index<25 else freeze(Path(c['reference_initials'])/f'{a.index}.json',table_initial)
        # Both side instructions share the same physical initial scene. Only the
        # instruction/expected arm changes; compare poses, not label metadata.
        error=state_error(table_initial,expected);assert error<1e-5,('Table scene mismatch',error)
    # Expert-only motion filtering must not abort closed-loop model actions.
    for arm in ('left', 'right'):
        wrapped = getattr(task.robot, arm + '_plan_path')
        defaults = getattr(wrapped, '__kwdefaults__', None) or {}
        if '_native' in defaults:
            setattr(task.robot, arm + '_plan_path', defaults['_native'])
    # The expert sets grasp_lift_success inside its scripted grasp function.
    # During policy evaluation derive the identical >8cm lift condition from
    # observed physics, while closed; otherwise every policy success is gated off.
    from task5_stack_alignment_choice import install
    install(task,out/'physics_trace'/f'episode_{a.index:04d}.jsonl')
    native_events=task.record_events;source_z=initial['objects']['source']['position'][2]
    def events():
        open_=task.is_left_gripper_open() if task.execution_arm=='left' else task.is_right_gripper_open()
        if not open_ and task.objects['source'].get_pose().p[2]-source_z>.08:task.grasp_lift_success=True
        native_events()
    task.record_events=events
    prompt=instruction(target,destination)
    if c.get('held'):
        from custom_tasks.task5_stack_spatial_composition_held.protocol import instruction as held_instruction
        prompt=held_instruction(target,destination,task.execution_arm)
    task.set_instruction(instruction=prompt)
    obs=task.get_obs();head=obs['observation']['head_camera']['rgb'];assert head.shape==(480,640,3)
    imageio.imwrite(out/f'initial_scene_{a.index:02d}.png',head)
    save(out/'initial_states'/f'episode_{a.index:04d}.json',dict(seed=seed,layout_index=layout,condition=condition,prompt=prompt,
         table_initial=initial,policy_start=('physically_grasped_handoff' if c.get('held') else 'tabletop_open_grippers'),pregrasp_prefix_executed=bool(c.get('held')),reference_initial_error=error,
         success_criterion=c['success_criterion'],camera_intrinsics=config['scene']['head_camera_intrinsics']))
    if a.preflight_only:
        save(out/f'preflight_{a.index:02d}.json',dict(passed=True,initial=initial,reference_initial_error=error));task.close_env();return
    user=dict(protocol='ws',host='127.0.0.1',port=c['port'],xpolicylab_root=c['xpolicylab_root'],
              evaluation_id='task5-'+condition['name'],trial_id=str(a.index),action_case_id=condition['name'])
    client=native.build_policy_client(user);video=out/'video'/f'episode{a.index}.mp4';video.parent.mkdir(parents=True,exist_ok=True)
    encoder=subprocess.Popen([os.environ.get('DREAM_ROBOTWIN_FFMPEG','/usr/bin/ffmpeg'),'-y','-loglevel','error','-f','rawvideo','-pixel_format','rgb24','-video_size','640x480',
        '-framerate','10','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-crf','23',str(video)],stdin=subprocess.PIPE)
    task._set_eval_video_ffmpeg(encoder);task.eval_video_path=None;physical_step=task.scene.step;video_steps=[0]
    def video_step():
        physical_step();video_steps[0]+=1
        if video_steps[0]%25==0:
            task._update_render();task.cameras.update_picture()
            encoder.stdin.write(np.ascontiguousarray(task.cameras.get_rgb()['head_camera']['rgb']).tobytes())
    task.scene.step=video_step;encoder.stdin.write(np.ascontiguousarray(head).tobytes())
    task.eval_success=False;task.take_action_cnt=0
    native.prepare_policy_case(client,config['task_name'],seed,prompt,'ee');native.reset_policy(client,config['task_name'],seed,prompt,'ee')
    chunks=0;start_ee={arm:np.asarray(task.get_arm_pose(arm)[:3]) for arm in ('left','right')}
    try:
        while not native.is_episode_end(task):
            obs=task.get_obs();xobs=native.robotwin_obs_to_xpolicylab(obs,instruction=prompt,env_idx=0,frequency=30,task_env=task)
            client.call(func_name='update_obs',obs=xobs)
            actions=native.normalize_action_chunk(client.call(func_name='get_action'));assert len(actions)==c['action_chunk']==25
            for action in actions[:c['execution_horizon']]:
                flat,mode=native.xpolicylab_action_to_robotwin(action,action_type='ee',current_observation=obs)
                assert mode=='ee' and flat.shape==(16,) and np.isfinite(flat).all()
                task.take_action(flat,action_type='ee')
                if native.is_episode_end(task):break
                obs=task.get_obs()
            chunks+=1
            movement={arm:float(np.linalg.norm(np.asarray(task.get_arm_pose(arm)[:3])-start_ee[arm])) for arm in start_ee}
            save(out/'current_episode.json',dict(index=a.index,seed=seed,control_steps=task.take_action_cnt,chunks=chunks,
                movement_m=movement,outcome=task.outcome(),updated=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
            print('TASK5_POLICY_CHUNK_EXECUTED',json.dumps(dict(index=a.index,steps=task.take_action_cnt,chunks=chunks,movement_m=movement)),flush=True)
        success=bool(task.eval_success);outcome=task.outcome()
    finally:
        task.scene.step=physical_step;task._del_eval_video_ffmpeg();code=encoder.wait(timeout=30);native.close_policy_client(client)
    assert code==0 and video.exists() and video.stat().st_size>0
    save(receipt,dict(task_protocol=c['task_protocol'],episode_index=a.index,seed=seed,layout_index=layout,success_criterion=c['success_criterion'],condition=condition['name'],
         target=target,destination=destination,execution_arm=task.execution_arm,prompt=prompt,success=success,outcome=outcome,video=str(video),
         alignment_tolerance_m=.05,feedback_calls=c['feedback_calls'],checkpoint=c['checkpoint'],
         chunks=chunks,control_steps=task.take_action_cnt,seconds=time.monotonic()-started,reference_initial_error=error,
         policy_start=('physically_grasped_handoff' if c.get('held') else 'tabletop_open_grippers'),pregrasp_prefix_executed=bool(c.get('held')),ended=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
    task.close_env();print('TASK5_EPISODE_COMPLETED',receipt,flush=True)


if __name__=='__main__':main()
