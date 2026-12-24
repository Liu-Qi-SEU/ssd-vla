"""One isolated Task8 plan + deterministic native three-camera replay."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
import traceback
import numpy as np
import yaml

PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT))
from custom_tasks.cup_bowl_shelf.run import write_json,snapshots
from custom_tasks.task1_held_cup_bowl_plate_rack.runtime import configure_runtime,simulation_args,verify_cameras
from custom_tasks.task8_open_bin_drawer.protocol import specification


def scene_error(a,b):
    errors=[]
    def visit(x,y,key=''):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:visit(x[k],y[k],k)
        elif isinstance(x,list):
            x,y=np.asarray(x,dtype=float),np.asarray(y,dtype=float)
            errors.append(float(min(np.max(np.abs(x-y)),np.max(np.abs(x+y)))
                                if key=='quaternion' else np.max(np.abs(x-y))))
        else:assert x==y,(key,x,y)
    visit(a,b)
    return max(errors,default=0.)


def verify_hdf5(path,instruction,initial):
    import h5py
    from data.decode_image_bit import decode_image_bit,_has_rgb_marker
    with h5py.File(path) as f:
        assert json.loads(f['instructions'][()])==[instruction]
        n=len(f['state/right_ee_poses']);assert n>25
        for key,w in dict(left_arm_joint_states=6,right_arm_joint_states=6,
                          left_ee_joint_states=1,right_ee_joint_states=1,
                          left_ee_poses=7,right_ee_poses=7).items():
            state,action=f['state/'+key][:],f['action/'+key][:]
            assert state.shape==action.shape==(n,w)
            assert np.isfinite(state).all() and np.isfinite(action).all()
            assert np.allclose(state[1:],action[:-1],atol=1e-6),key
        cameras={}
        for name in ('cam_head','cam_left_wrist','cam_right_wrist'):
            node=f['vision/'+name];assert len(node['colors'])==n
            for i in (0,n//2,n-1):
                bits=node['colors'][i];assert _has_rgb_marker(bits)
                arr=decode_image_bit(bits);assert arr.shape==tuple(node['shape'][:])
            cameras[name]=list(map(int,node['shape'][:]))
        for arm in ('left','right'):
            assert np.max(np.abs(f['state/'+arm+'_ee_poses'][0]-initial[arm+'_ee']))<1e-5
    return dict(verified=True,frames=n,cameras=cameras,
        sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        state_action_alignment='state[t+1] == action[t], all arm/EEF/gripper fields')


def camera_videos(path,directory,index,frames):
    import h5py
    from data.decode_image_bit import decode_image_bit
    output={}
    for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
        dest=directory/'video'/f'episode_{index:07d}_{camera}.mp4'
        with h5py.File(path) as f:
            node=f['vision/'+camera];h,w,_=map(int,node['shape'][:])
            command=['ffmpeg','-nostdin','-v','error','-y','-f','rawvideo','-vcodec','rawvideo',
                '-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-an',
                '-c:v','libx264','-preset','fast','-crf','23','-threads','1','-pix_fmt','yuv420p',str(dest)]
            proc=subprocess.Popen(command,stdin=subprocess.PIPE)
            try:
                for bits in node['colors']:proc.stdin.write(np.ascontiguousarray(decode_image_bit(bits)).tobytes())
                proc.stdin.close();assert proc.wait(timeout=120)==0
            except BaseException:
                proc.kill();proc.wait();raise
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
            '-count_frames','-show_entries','stream=width,height,nb_read_frames','-of','json',str(dest)],text=True))['streams'][0]
        assert int(info['nb_read_frames'])==frames and (info['width'],info['height'])==(w,h)
        output[camera]=dict(path=str(dest),sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),**info)
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path(__file__).with_name('config.yaml'))
    p.add_argument('--index',type=int,required=True);p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--pilot',action='store_true');p.add_argument('--preview',action='store_true')
    p.add_argument('--record',action='store_true');args=p.parse_args()
    args.config=args.config.resolve();args.directory=args.directory.resolve();args.directory.mkdir(parents=True,exist_ok=True)
    cfg=yaml.safe_load(args.config.read_text());spec=specification(args.index,pilot=args.pilot)
    result=dict(specification=spec,episode_index=args.index,seed=spec['seed'],instruction=spec['instruction'],success=False)
    start=time.monotonic();task=None
    try:
        configure_runtime(cfg,args.directory)
        from custom_tasks.task8_open_bin_drawer.task import task8_open_bin_drawer
        task=task8_open_bin_drawer();kw=simulation_args(cfg,args.directory);kw['spec']=spec
        task.setup_demo(now_ep_num=args.index,seed=spec['seed'],**kw)
        task.debug_directory=args.directory/'previews'
        result['camera_verification']=verify_cameras(task,cfg,args.directory)
        snapshots(task,args.directory/'previews','table_initial')
        if args.preview:
            result.update(preview_only=True,table_initial=task.scene_record());return 0
        task.play_once();legal,excess=task.planned_joints_legal()
        result.update(table_initial=copy.deepcopy(task.initial_scene),policy_initial=copy.deepcopy(task.policy_initial),
            outcome=task.outcome(),plan_success=bool(task.plan_success),joints_legal=bool(legal),joint_excess=float(excess),
            framing_verification=task.framing_verification,
            expert_grasp_waypoints=copy.deepcopy(getattr(task,'grasp_waypoints',[])),
            drawer_scale=cfg['scene']['drawer_scale'],drawer_joint_limits=task.drawer_joint_limits)
        if cfg['scene'].get('lid_approach_protocol')=='inward_monotonic_v1' and spec['target']=='bin':
            result['inward_trajectory_verification']=copy.deepcopy(task.inward_trajectory_verification)
        result['success']=bool(legal and task.plan_success and task.check_success())
        snapshots(task,args.directory/'previews','planned_final')
        if not result['success']:return 2
        task.save_traj_data(args.index)
        path=args.directory/'_traj_data'/f'episode{args.index}.pkl'
        result['joint_path_file']=str(path);paths=pickle.loads(path.read_bytes());travel=[]
        for arm in ('left','right'):
            for segment in paths[arm+'_joint_path']:
                q=np.asarray(segment['position']);assert np.isfinite(q).all()
                value=float(np.max(np.abs(np.diff(q,axis=0)).sum(axis=0)))
                assert value<=np.pi+1e-6;travel.append(value)
        result['joint_path_verification']=dict(verified=True,max_segment_joint_travel_radians=max(travel),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        task.close_env()
        if args.record:
            kw.update(need_plan=False,save_data=True,**paths)
            task.setup_demo(now_ep_num=args.index,seed=spec['seed'],**kw)
            task.debug_directory=None;task.play_once()
            error=scene_error(result['policy_initial'],task.policy_initial)
            result.update(replay_initial_error=error,replay_outcome=task.outcome())
            if cfg['scene'].get('lid_approach_protocol')=='inward_monotonic_v1' and spec['target']=='bin':
                result['replay_inward_trajectory_verification']=copy.deepcopy(task.inward_trajectory_verification)
            result['success']=bool(error<1e-5 and task.check_success())
            if not result['success']:return 2
            task.merge_pkl_to_hdf5_video(instructions=[spec['instruction']])
            hdf5=args.directory/'data'/f'episode_{args.index:07d}.hdf5'
            import h5py
            with h5py.File(hdf5,'a') as f:
                f.attrs['task_protocol']=cfg['protocol'];f.attrs['scene_seed']=spec['seed']
                f.attrs['policy_initial']=json.dumps(task.policy_initial);f.attrs['specification']=json.dumps(spec)
                f.attrs['pregrasp_prefix_included']=True
                f.attrs['simulator_timestep_seconds']=float(task.scene.get_timestep())
                f.attrs['save_every_n_physics_steps']=cfg['simulation']['save_freq']
                f.attrs['sampling_note']='Native action boundaries add frames; video 30fps is playback rate.'
            result['hdf5']=str(hdf5);result['video']=str(args.directory/'video'/f'episode_{args.index:07d}.mp4')
            result['verification']=verify_hdf5(hdf5,spec['instruction'],task.policy_initial)
            result['camera_videos']=camera_videos(hdf5,args.directory,args.index,result['verification']['frames'])
            task.remove_data_cache()
        write_json(args.directory/'worker_complete.json',dict(complete=True,recorded=args.record,specification=spec))
        return 0
    except BaseException as error:
        result.update(success=False,error=repr(error),traceback=traceback.format_exc());print(result['traceback'],flush=True)
        return 3
    finally:
        result['seconds']=time.monotonic()-start;write_json(args.directory/'record.json',result)
        print('RESULT '+json.dumps(result,default=lambda a:np.asarray(a).tolist()),flush=True)
        try:
            if task is not None:task.close_env()
        except Exception:pass


if __name__=='__main__':
    code=main();sys.stdout.flush();sys.stderr.flush();os._exit(code)
