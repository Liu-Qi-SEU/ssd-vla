"""One isolated process plans and physically replays one complete expert."""
from pathlib import Path
import argparse,copy,hashlib,importlib,json,os,pickle,sys,time,traceback
import numpy as np
import yaml
PROJECT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(PROJECT))
from custom_tasks.cup_bowl_shelf.run import write_json,snapshots
from custom_tasks.task6_cup_bowl_destination_composition_v2.run import configure_runtime,simulation_args
from custom_tasks.new_tasks_generation.protocol import specification

def scene_error(a,b):
    errors=[]
    def visit(x,y,key=''):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:visit(x[k],y[k],k)
        elif isinstance(x,list):
            p,q=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
            errors.append(float(min(np.max(np.abs(p-q)),np.max(np.abs(p+q))) if key=='quaternion' else np.max(np.abs(p-q))))
        else:assert x==y,(key,x,y)
    visit(a,b);return max(errors,default=0.)


def verify(path,text):
    import h5py
    from data.decode_image_bit import decode_image_bit,_has_rgb_marker
    with h5py.File(path) as f:
        assert json.loads(f['instructions'][()])==[text]
        n=len(f['state/right_ee_poses']);assert n>25
        for key,w in dict(left_arm_joint_states=6,right_arm_joint_states=6,left_ee_joint_states=1,right_ee_joint_states=1,left_ee_poses=7,right_ee_poses=7).items():
            a,b=f['state/'+key][:],f['action/'+key][:]
            assert a.shape==b.shape==(n,w) and np.isfinite(a).all() and np.isfinite(b).all()
            assert np.allclose(a[1:],b[:-1],atol=1e-6)
        cameras={}
        for name in ('cam_head','cam_left_wrist','cam_right_wrist'):
            node=f['vision/'+name];assert len(node['colors'])==n
            for i in (0,n//2,n-1):
                bits=node['colors'][i];assert _has_rgb_marker(bits)
                arr=decode_image_bit(bits);assert arr.shape==tuple(node['shape'][:])
            cameras[name]=list(node['shape'][:].astype(int))
        first=json.loads(f.attrs['policy_initial'])
        for arm in ('left','right'):assert np.max(np.abs(f['state/'+arm+'_ee_poses'][0]-first[arm+'_ee']))<1e-5
    return dict(verified=True,frames=n,cameras=cameras,sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);p.add_argument('--split',default='train');p.add_argument('--index',type=int,default=0);p.add_argument('--seed',type=int,default=700000);p.add_argument('--directory',type=Path,required=True);p.add_argument('--preview',action='store_true');p.add_argument('--record',action='store_true');p.add_argument('--config',type=Path);args=p.parse_args()
    name={7:'task7_drawer_relation',8:'task8_cutlery_holder_composition'}[args.task]
    cfg=yaml.safe_load((args.config or PROJECT/'custom_tasks'/name/'config.yaml').read_text());args.directory.mkdir(parents=True,exist_ok=True)
    spec=specification(args.task,args.split,args.index,include_markers=cfg['scene'].get('include_markers', True));task=None
    r=dict(spec=spec,seed=args.seed,episode_index=args.index,instruction=spec['instruction'],success=False);start=time.monotonic()
    try:
        configure_runtime(cfg,args.directory)
        mod=importlib.import_module('custom_tasks.'+name+'.task');cls=getattr(mod,name)
        task=cls();kw=simulation_args(cfg,args.directory);kw['spec']=spec
        task.setup_demo(now_ep_num=args.index,seed=args.seed,**kw);task.debug_directory=args.directory/'previews'
        snapshots(task,args.directory/'previews','table_initial')
        if args.preview:
            r.update(preview_only=True,scene=task.scene_record());return 0
        task.play_once();legal,excess=task.planned_joints_legal()
        r.update(policy_initial=copy.deepcopy(task.policy_initial),table_initial=copy.deepcopy(task.initial_scene),outcome=task.outcome(),
            execution_arm=task.execution_arm,plan_success=bool(task.plan_success),joints_legal=bool(legal),joint_excess=float(excess),framing_verification=task.framing_verification)
        r['success']=bool(legal and task.plan_success and task.check_success())
        if not r['success']:return 2
        task.save_traj_data(args.index);path=args.directory/'_traj_data'/f'episode{args.index}.pkl';r['joint_path_file']=str(path)
        paths=pickle.loads(path.read_bytes());quality=[]
        for arm in ('left','right'):
            for seg in paths[arm+'_joint_path']:
                q=np.asarray(seg['position']);assert np.isfinite(q).all()
                travel=np.max(np.abs(np.diff(q,axis=0)).sum(axis=0));assert travel<=np.pi+1e-6;quality.append(float(travel))
        r['joint_path_check']=dict(verified=True,max_segment_joint_travel_radians=max(quality),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        task.close_env()
        if args.record:
            kw.update(need_plan=False,save_data=True,**paths)
            # Native RoboTwin rebuilds scene/robot while retaining its calibrated
            # planner on reset. Reuse it rather than warming four planners.
            task.setup_demo(now_ep_num=args.index,seed=args.seed,**kw);task.debug_directory=None;task.play_once()
            # Native replay must restore the exact policy state, including both arms.
            a,b=r['policy_initial'],task.policy_initial
            error=scene_error(a,b)
            r.update(replay_initial_error=error,replay_outcome=task.outcome());r['success']=bool(error<1e-5 and task.check_success())
            if not r['success']:return 2
            task.merge_pkl_to_hdf5_video(instructions=[spec['instruction']]);r['hdf5']=str(args.directory/'data'/f'episode_{args.index:07d}.hdf5');r['video']=str(args.directory/'video'/f'episode_{args.index:07d}.mp4')
            import h5py
            with h5py.File(r['hdf5'],'a') as f:
                f.attrs['task_protocol']=cfg['protocol'];f.attrs['scene_seed']=args.seed;f.attrs['execution_arm']=task.execution_arm;f.attrs['policy_initial']=json.dumps(task.policy_initial);f.attrs['specification']=json.dumps(spec);f.attrs['pregrasp_prefix_included']=False if args.task==8 else True
            r['verification']=verify(r['hdf5'],spec['instruction'])
            import subprocess
            video=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',r['video']],text=True))['streams'][0]
            assert (video['width'],video['height'])==(640,480) and int(video['nb_read_frames'])>25
            r['video_verification']=dict(verified=True,**video)
            task.remove_data_cache()
        write_json(args.directory/'worker_complete.json',dict(complete=True,seed=args.seed,index=args.index,recorded=args.record))
        return 0
    except Exception as exc:
        r.update(success=False,error=repr(exc),traceback=traceback.format_exc());print(r['traceback'],flush=True);return 3
    finally:
        r['seconds']=time.monotonic()-start;write_json(args.directory/'record.json',r)
        print('RESULT '+json.dumps(r,default=lambda a:np.asarray(a).tolist()),flush=True)
        try:
            if task is not None:task.close_env()
        except Exception:pass

if __name__=='__main__':
    code=main();sys.stdout.flush();sys.stderr.flush();os._exit(code)
