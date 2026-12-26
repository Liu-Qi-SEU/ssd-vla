"""Paired ID and OOD evaluation on native Comb10 scenes. No expert input in policy runs."""
from pathlib import Path
import os, http.client, json, hashlib, time
from collections import deque
import numpy as np
import sapien
import transforms3d.quaternions as quat
from comb10 import DEFAULT_LIMIT, episode
from ood_prompt import resolve
from rollout_options import PREDICTION_HORIZON, action_prefixes, execution_steps, positive_int, report_progress
from ssd_paths import RUNS
D=RUNS/'comb10'
def write(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,allow_nan=False,indent=2));t.replace(p)
def compare(a,b):
 if isinstance(a,dict): return max(compare(a[k],v) for k,v in b.items())
 if isinstance(a,list) and isinstance(a[0],dict):return max(compare(x,y) for x,y in zip(a,b,strict=True))
 return float(np.max(abs(np.asarray(a)-np.asarray(b))))
def run(task,cameras,update_wrist,out,spec,cfg):
 target=spec['target'];stack=target=='stack';pair=spec['pair'];initial=json.loads((out/'initial.json').read_text());ref=D/'ref'/f'episode_{pair:04}.json'
 import fcntl
 ref.parent.mkdir(parents=True,exist_ok=True)
 with ref.with_suffix('.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  assert initial['verified'] and initial['held_proof']['both_finger_contact_steps']==125 and not initial['expert_actions']
  if not ref.exists():write(ref,initial)
  reference=json.loads(ref.read_text())
 condition=os.environ['CONDITION']
 frozen=dict(protocol='comb10_held_language_ood_v1' if condition != 'id' else 'comb10_held_id_v1',scoring='comb10_id_native_v1_provisional')
 case=episode(condition,target,pair)
 assert compare(initial['state'],case['state'])<1e-5, 'Initial physics mismatch'
 assert dict(case['spec'],instruction=case['id_prompt'])==spec and initial['specification']==spec
 assert initial['images']==reference['images'] and initial['held_arm']==case['held_arm']
 assert spec['seed']==reference['specification']['seed'] and initial['held_proof']['both_finger_contact_steps']==125
 err=max(compare(initial['state'],reference['state']),compare(initial['camera']['cameras'],reference['camera']['cameras']));print('initial_error',err,flush=True);assert err<1e-5
 original=case['spec']['instruction']
 instruction=resolve(RUNS,'comb10',target if condition=='paraphrase' else None,pair,original)
 spec=dict(case['spec'],instruction=instruction.text)
 initial.update(specification=spec,condition=condition,id_prompt=case['id_prompt'],**instruction.metadata(original))
 write(out/'initial.json',initial)
 assert os.environ['TAG']!='test'
 tag=os.environ['TAG'];calls=int(os.environ['CALLS']);test=tag=='test';scene=task.scene;robot=task.robot;js=robot.get_active_joints();links=robot.get_links();model=robot.create_pinocchio_model();source,receiver=task.cups
 active=int(stack!=spec['cups_left']);inactive=1-active;prefix=['fl','fr'];door=task.cabinet;door.get_active_joints()[0].set_drive_property(stiffness=0,damping=2)
 indices=[[js.index(robot.find_joint_by_name(f'{p}_joint{i}')) for i in range(1,9)] for p in prefix];flange=[robot.find_link_by_name(p+'_link6') for p in prefix];wrist=[robot.find_joint_by_name(p+'_joint6') for p in prefix];link_ids=[links.index(l) for l in flange];masks=[np.isin(np.arange(robot.dof),idx[:6]).astype(np.int32) for idx in indices];rot=np.diag([1.,-1.,-1.]);base=robot.get_root_pose().inv();offset=[j.global_pose.inv()*l.get_pose() for j,l in zip(wrist,flange)];qlim=robot.get_qlimits()
 def obs():
  x=[]
  for j,idx in zip(wrist,indices):
   p=j.global_pose;x.extend([*p.p,*quat.mat2quat(quat.quat2mat(p.q)@rot),float(np.clip((js[idx[6]].get_drive_target()[0]+.01)/.055,0,1))])
  return np.asarray(x)
 def rgb(all_views):
  update_wrist();scene.update_render();frames=[]
  for name in ['head_camera','left_camera','right_camera'][:3 if all_views else 1]:
   c=cameras[name];c.take_picture();frames.append(np.clip(c.get_picture('Color')[...,:3]*255,0,255).astype(np.uint8))
  return np.stack(frames)
 def infer(chunk):
  imgs=rgb(True);state=obs();v=dict(tag=tag,prompt=spec['instruction'],seed=spec['seed'],chunk=chunk,calls=calls,state=state.tolist());body=imgs.tobytes();conn=http.client.HTTPConnection('127.0.0.1',int(os.environ['PORT']),timeout=300)
  if chunk==0:
   fp=ref.with_suffix('.first')
   proof=dict(first=hashlib.sha256(body).hexdigest(),state=v['state'])
   with ref.with_suffix('.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    if not fp.exists():write(fp,proof)
    assert json.loads(fp.read_text())==proof
   case['rgb_sha256']=proof['first']
  try:
   conn.request('POST','/',json.dumps(v).encode()+b'\n'+body);r=conn.getresponse();answer=json.loads(r.read());assert r.status==200,answer
  finally:conn.close()
  assert answer['tag']==tag and answer['request']==v and answer['sha256']==hashlib.sha256(body).hexdigest();a=np.asarray(answer['output']);assert a.shape==(25,16) and np.isfinite(a).all()
  with (out/'actions.jsonl').open('a') as f:f.write(json.dumps(answer)+'\n')
  return a
 if test:
  teacher=np.load(D/'test'/f"{spec['index']}.npy");start_teacher=np.load(D/"test"/f"start{spec['index']}.npy");xyz=[0,1,2,8,9,10];teacher[:,xyz]+=obs()[xyz]-start_teacher[xyz]
 else:(out/'actions.jsonl').write_text('')
 from episode_video import EpisodeVideo
 horizon=execution_steps(os.getenv('SSD_VLA_EXEC_STEPS', PREDICTION_HORIZON))
 limit=positive_int(os.getenv('SSD_VLA_MAX_STEPS', DEFAULT_LIMIT))
 custom=instruction.number is not None or horizon!=PREDICTION_HORIZON or limit!=DEFAULT_LIMIT or calls not in (1,2,10)
 chunks=0
 video=EpisodeVideo(out/'head.mp4')
 def frame():video.write(rgb(False)[0])
 initial_idle=wrist[inactive].global_pose.p.copy();start=source.get_pose().p.copy();side=1 if spec['cups_left'] else -1;fingers={prefix[active]+'_link7',prefix[active]+'_link8'};cupnames={source.name,receiver.name};stats=cfg['scene'];stable=deque(maxlen=stats['stable_steps']+1);idle=0.;contact=False;fail=[0,0];drift=0.;objective=False;peak=0.;n=0;trace=[];tracking=[];success=False;previous=robot.get_qpos().copy();errors=[]
 try:
  frame()
  for chunk,count in enumerate(action_prefixes(limit,horizon)):
   actions=teacher[n:n+count] if test else infer(chunk)
   if not len(actions):break
   chunks+=1
   for row in actions[:count]:
    q=previous.copy()
    for arm in (0,1):
     vec=row[8*arm:8*arm+8];idx=indices[arm][:6];goal=base*sapien.Pose(vec[:3],quat.mat2quat(quat.quat2mat(vec[3:7])@rot))*offset[arm]
     sol,ok,e=model.compute_inverse_kinematics(link_ids[arm],goal,initial_qpos=q,active_qmask=masks[arm],eps=1e-5,max_iterations=100,dt=.4,damp=1e-6)
     delta=(np.asarray(sol)[idx]-q[idx]+np.pi)%(2*np.pi)-np.pi
     if np.isfinite(delta).all() and np.max(abs(delta))<.5 and (ok or np.linalg.norm(e)<.002):q[idx]=np.clip(q[idx]+delta,*qlim[idx].T)
     else:fail[arm]+=1
     for i in indices[arm][6:]:js[i].set_drive_target(float(-.01+.055*np.clip(vec[7],0,1)))
    vel=(q-previous)*25+np.clip((previous-robot.get_qpos())*14,-.35,.35)
    for t in range(1,11):
     for group in indices:
      for i in group[:6]:
       js[i].set_drive_target(float(previous[i]+(q[i]-previous[i])*t/10));js[i].set_drive_velocity_target(float(vel[i]))
     robot.set_qf(robot.compute_passive_force(gravity=True,coriolis_and_centrifugal=True));scene.step();idle=max(idle,float(np.linalg.norm(wrist[inactive].global_pose.p-initial_idle)));opening=float(door.get_qpos()[0]);peak=max(peak,opening);p=source.get_pose();rel=p.p-receiver.get_pose().p
     if stack:
      tilt=float(np.rad2deg(np.arccos(np.clip(quat.quat2mat(p.q)[2,1],-1,1))));nested=bool(np.linalg.norm(rel[:2])<.015 and .025<rel[2]<.065 and tilt<stats['max_cup_tilt_degrees'] and any(cupnames<={b.entity.name for b in c.bodies} and c.points for c in scene.get_contacts()))
      if nested:stable.append(p.p.copy())
      else:stable.clear()
      drift=float(np.linalg.norm(p.p-stable[0])) if stable else None;goal_met=bool(len(stable)==stable.maxlen and drift<.001)
     else:
      if not contact:
       for c in scene.get_contacts():
        names={b.entity.name for b in c.bodies}
        if 'cabinet_sliding_door' in names and names&fingers:
         center=door.get_root_pose().p+np.array([side*(.214*.6-opening),-.2215*.6,.1*.6]);contact|=any(np.all(abs(np.asarray(point.position)-center)<[.014,.014,.054]) for point in c.points)
      drift=float(np.linalg.norm(p.p-start));goal_met=bool(opening>=stats['min_door_opening_m'])
     if not instruction.scored:
      goal_met=objective=success=None
      continue
     objective|=goal_met;success|=bool(goal_met and idle<stats['inactive_tcp_tolerance_m'] and (stack or (contact and drift<.004)))
     if success:break
    n+=1;previous=q;actual=obs();tracking.append([float(np.linalg.norm(actual[j:j+3]-row[j:j+3])) for j in (0,8)]);errors.append(max(float(np.max(abs((j.global_pose.inv()*l.get_pose()).to_transformation_matrix()-o.to_transformation_matrix()))) for j,l,o in zip(wrist,flange,offset)))
    trace.append(dict(step=n,state=actual.tolist(),relative=rel.tolist(),door=opening,idle=idle,contact=contact,drift=drift,tilt=tilt if stack else None,nested=nested if stack else None,goal=goal_met,success=success,ik_skips=fail.copy()))
    if n%5==0:frame()
    if success:break
   print('step',n,'goal',objective,'success',success,'IK',fail,'idle',round(idle,5),'door',round(opening,4),'rel',rel,'max_offset_error',max(errors),flush=True)
   write(out/'progress.json',trace[-1]);assert max(errors)<1e-4
   report_progress(n,limit,chunks)
   if success:break
  if n%5:frame()
 finally:
  video.close()
 video.verify()
 write(out/'trace.json',trace)
 write(out/'receipt.json',dict(spec=spec,tag=tag,calls=calls,condition=condition,
     protocol='comb10_workstation_custom_v1' if custom else frozen['protocol'],
     scoring=frozen['scoring'] if instruction.scored else None,first_rgb_sha256=case['rgb_sha256'],
     **instruction.metadata(original),
     prediction_horizon=PREDICTION_HORIZON,execution_horizon=horizon,max_steps=limit,
     chunks=chunks,frames=video.frames,success=success,objective=objective,steps=n,
     peak_opening=peak,handle=contact,ik_skips=fail,mean_position_error=np.mean(tracking,axis=0).tolist(),
     inactive_peak=idle,init_error=err,pci=initial['pci'],images_equal=initial['images']==reference['images'],test=test))
