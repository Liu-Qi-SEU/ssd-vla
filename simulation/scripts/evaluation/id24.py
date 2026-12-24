"""Paired project ID rollouts on fixed, named task2 targets and official task4 ID scenes."""
import argparse,os,sys,copy,json,time,subprocess,importlib
from pathlib import Path
import yaml,numpy as np
parser=argparse.ArgumentParser()
parser.add_argument('--config',type=Path)
parser.add_argument('--index',type=int)
cli=parser.parse_args()
c=yaml.safe_load(cli.config.read_text())
i=cli.index;spec=c['cases'][i];prompt=spec['prompt'];seed=spec['seed_base'];is2=c['combination']==2
runtime=Path(c['runtime']);out=Path(c['output']);protocols=Path(c['protocols'])
sys.path[:0]=[str(protocols),c['scene_root'],str(runtime),str(runtime/'scripts')]
os.chdir(runtime)
import warp
warp.torch=importlib.import_module('warp._src.torch')
from envs.robot.robot import Robot
from custom_planner_guard import install_planner_initialization_guard
install_planner_initialization_guard(Robot)
import eval_policy_xpolicylab as native
if is2:
 from nearest_arm_task import NearestArmTask as Task
 from task2_choice_contact_protocol import Task2ContactObserver
 import task2_success_protocol as protocol
else:
 from envs.pick_mug_benchmark_visible import pick_mug_benchmark_visible as Task
def save(f,data):
 f.parent.mkdir(parents=True,exist_ok=True)
 tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(data,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v),allow_nan=False));tmp.replace(f)
args=yaml.safe_load(Path(c['scene_config']).read_text())
args.update(task_name=f"comb{c['combination']}_id",eval_mode=True,render_freq=0,collect_data=False,save_data=False,save_path=str(out),eval_video_log=False,policy_name='DreamRoboTwin',need_plan=True,ckpt_setting='id',episode_spec=copy.deepcopy(spec))
for key in ['now_ep_num','seed','is_test']:args.pop(key,None)
task=Task()
task.setup_demo(now_ep_num=i,seed=seed,is_test=True,**args)
task.eval_video_path=None;task.step_lim=c['max_control_steps'];task.set_instruction(instruction=prompt)
assert task.required_arm==spec['required_arm'] and task.target_key==spec['target']
obs0=task.get_obs()
if is2:
 for k in task.objects:
  delta=np.abs(np.array(task.initial_poses[k])-np.array(spec['initial_object_poses'][k]))
  assert delta[:3,3].max()<.0002 and delta[:3,:3].max()<.002,(k,delta)
 assert task.HOLD_STEPS==150
 rules=yaml.safe_load((protocols/'task2_success_protocol.yaml').read_text())
 if task.target_key=='cola_bottle':
  protocol.install_protocol(task,rules)
 else:
  def plate_metrics():
   raw=Task.grasp_metrics(task)
   conditions=dict(target_lift=raw['target_lift_m']>=rules['min_target_lift_m'],
    target_contact_distance=raw['target_grasp_contact_to_tcp_m']<=.085,
    distractor_still=raw['distractor_max_displacement_m']<=.015,
    inactive_tcp_within_limit=raw['inactive_tcp_displacement_m']<=rules['max_inactive_tcp_displacement_m'],
    active_arm_moved=raw['active_joint_max_deviation_rad']>.1,active_gripper_closed=raw['gripper_command_normalized']<.8,
    inactive_gripper_open=raw['inactive_gripper_command_normalized']>.95,handle_valid=bool(raw['handle_grasp_valid']),
    two_finger_contact=raw['active_finger_contact_count']==2)
   return dict(raw,success_protocol=c['success_criterion'],physical_success_conditions=conditions,physical_success=all(conditions.values()))
  task.grasp_metrics=plate_metrics
 observer=Task2ContactObserver(task,yaml.safe_load((protocols/'task2_choice_contact_protocol.yaml').read_text()),out/'contact_timeline'/f'episode_{i:04d}.jsonl.gz')
else:
 assert (task.plate is not None)==spec['plate_present'] and set(task.objects)=={'cola_bottle'}
 assert np.linalg.norm(task.target.get_pose().p[:2]-spec['fixed_positions'][spec['position_id']])<=.001
 initial_plate=task.plate.get_pose().p.copy() if task.plate is not None else None
 observer=None
save(out/'initial_states'/f'episode_{i:04d}.json',dict(spec=spec,poses=task.initial_poses,seed=seed))
control=dict(ticks=0,hold=0,peak_hold=0,lift=0.,metrics={})
physical=task.scene.step
def observed_step():
 physical()
 r=task.grasp_metrics();control['metrics']=r;control['ticks']+=1
 if observer:observer.observe(dict(r,bottle_tilt_degrees=r.get('bottle_tilt_degrees')),control['ticks'])
 ok=r['physical_success']
 if not is2 and initial_plate is not None:ok=ok and np.linalg.norm(task.plate.get_pose().p-initial_plate)<=.001
 task.held_steps=task.held_steps+1 if ok else 0
 control.update(hold=task.held_steps,peak_hold=max(control['peak_hold'],task.held_steps),lift=max(control['lift'],r['target_lift_m']))
 if task.grasp_snapshot is None and r['active_finger_contact_count']==2 and r['handle_grasp_valid']:task.grasp_snapshot={'metrics':copy.deepcopy(r)}
def success():
 if task.held_steps<task.HOLD_STEPS:return False
 if not is2:return True
 task.final_visibility=task.measure_head_visibility()
 return bool(Task.check_success(task))
task.scene.step=observed_step;task.check_success=success
video=out/'video'/f'episode_{i:04d}.mp4';video.parent.mkdir(parents=True,exist_ok=True)
h,w,ch=obs0['observation']['head_camera']['rgb'].shape
encoder=subprocess.Popen([c['ffmpeg'],'-loglevel','error','-y','-threads','1','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-threads','1','-pix_fmt','yuv420p',str(video)],stdin=subprocess.PIPE)
client=native.build_policy_client(dict(protocol='ws',host='127.0.0.1',port=c['port'],xpolicylab_root=c['xpolicylab_root'],evaluation_id=c['name'],trial_id=str(i),action_case_id=c['condition']))
native.prepare_policy_case(client,args['task_name'],seed,prompt,'ee');native.reset_policy(client,args['task_name'],seed,prompt,'ee')
chunks=0
try:
 while not native.is_episode_end(task):
  observation=task.get_obs()
  xobs=native.robotwin_obs_to_xpolicylab(observation,instruction=prompt,env_idx=0,frequency=30,task_env=task)
  client.call(func_name='update_obs',obs=xobs)
  actions=native.normalize_action_chunk(client.call(func_name='get_action'))
  assert len(actions)==25
  for action in actions:
   encoder.stdin.write(np.ascontiguousarray(observation['observation']['head_camera']['rgb']).tobytes())
   if is2:
    labels=task.head_camera().get_picture('Segmentation')[:,:,1]
    task.frame_states.append(dict(head_visible_pixels=[int((labels==aid).sum()) for aid in task.object_actor_ids.values()],**control['metrics']))
   flat,mode=native.xpolicylab_action_to_robotwin(action,action_type='ee',current_observation=observation)
   assert mode=='ee' and flat.shape==(16,) and np.isfinite(flat).all()
   task.take_action(flat,action_type='ee')
   if native.is_episode_end(task):break
   observation=task.get_obs()
  chunks+=1;print('ID_CHUNK',chunks,task.take_action_cnt,flush=True)
 encoder.stdin.write(np.ascontiguousarray(task.get_obs()['observation']['head_camera']['rgb']).tobytes())
finally:
 task.scene.step=physical;encoder.stdin.close();assert encoder.wait(timeout=60)==0
 native.close_policy_client(client)
assert task.eval_success or task.take_action_cnt>=task.step_lim
save(out/'episodes'/f'episode_{i:04d}.json',dict(episode_index=i,seed=seed,prompt=prompt,condition=c['condition'],required_arm=task.required_arm,success=bool(task.eval_success),video=str(video),success_criterion=c['success_criterion'],task_protocol=c['task_protocol'],chunks=chunks,control_steps=task.take_action_cnt,physical=control,choice=observer.finish() if observer else None))
task.close_env()
