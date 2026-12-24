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
 from envs.pick_cola_on_plate_test import pick_cola_on_plate_test as Task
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
assert task._scene_has_valid_start() and len(task.objects)==2 and not task.check_success()
observer=None
save(out/'initial_states'/f'episode_{i:04d}.json',dict(spec=spec,poses=task.initial_poses,seed=seed))
control=dict(ticks=0,hold=0,peak_hold=0,lift=0.,metrics={})
physical=task.scene.step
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
