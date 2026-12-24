"""Plan/replay one physical expert; collection controller uses fresh workers."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import os
import sys
import time
import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))
from custom_tasks.cup_bowl_shelf.run import configure_runtime as configure_native_runtime, simulation_args as native_simulation_args, write_json


def prepare_runtime_files(config, root):
    """Private overlay per worker; no shared mutable simulator configuration."""
    from custom_tasks.cup_bowl_shelf.prepare_runtime import prepare
    runtime = Path(root) / 'runtime'
    prepare(runtime, PROJECT)
    camera_file = runtime/'env_cfg/task_config/_camera_config.yml'
    cameras = yaml.safe_load(camera_file.read_text())
    camera_name = config['simulation']['camera']['head_camera_type']
    expected = dict(config['scene']['head_camera_intrinsics'])
    if cameras.get(camera_name) != expected:
        cameras[camera_name] = expected
        camera_file.write_text(yaml.safe_dump(cameras, sort_keys=False))
    # Keep simulator geometry/URDF untouched. Only the private planner's URDF
    # uses the same joint bounds as Base_Task.planned_joints_legal().
    import math
    import xml.etree.ElementTree as ET
    robot_source = Path(config['runtime']['assets'])/'embodiments/aloha-agilex'
    private_robot = runtime/'planner_assets/aloha-agilex'
    (private_robot/'urdf').mkdir(parents=True,exist_ok=True)
    for name in ('meshes','srdf'):
        link=private_robot/name
        if not link.exists(): link.symlink_to(robot_source/name,target_is_directory=True)
    original=robot_source/'urdf/arx5_description_isaac.urdf'
    link=private_robot/'urdf/arx5_description_isaac.urdf'
    if not link.exists(): link.symlink_to(original)
    for directory in (robot_source/'urdf').iterdir():
        if directory.is_dir():
            link=private_robot/'urdf'/directory.name
            if not link.exists():link.symlink_to(directory,target_is_directory=True)
    tree=ET.parse(original)
    margin=config['scene']['planner_joint_margin_radians']
    names={f'{prefix}_joint{i}' for prefix in ('fl','fr') for i in range(1,7)}
    for joint in tree.getroot().findall('joint'):
        if joint.get('name') not in names: continue
        limit=joint.find('limit')
        lower,upper=float(limit.get('lower')),float(limit.get('upper'))
        if lower < -2*math.pi:lower=-math.pi
        if upper > 2*math.pi:upper=math.pi
        limit.set('lower',str(lower+margin));limit.set('upper',str(upper-margin))
    planning_urdf=private_robot/'urdf/arx5_description_planning.urdf'
    tree.write(planning_urdf,encoding='utf-8',xml_declaration=True)
    for arm in ('left','right'):
        yml=yaml.safe_load((robot_source/f'curobo_{arm}.yml').read_text())
        yml['robot_cfg']['kinematics']['urdf_path']=str(planning_urdf)
        (private_robot/f'curobo_{arm}.yml').write_text(yaml.safe_dump(yml,sort_keys=False))
    return runtime


def simulation_args(config,directory):
    args=native_simulation_args(config,directory)
    args['left_robot_file']=args['right_robot_file']='./planner_assets/aloha-agilex/'
    return args


def configure_runtime(config, directory):
    effective = copy.deepcopy(config)
    effective['runtime']['output_root'] = str(directory)
    prepare_runtime_files(effective, directory)
    root = configure_native_runtime(effective)
    import warp
    if os.environ.get('TASK6_CACHE_ROOT'):
        warp.config.kernel_cache_dir = str(Path(os.environ['TASK6_CACHE_ROOT'])/'warp')
    return root


def state_error(a, b):
    error = 0.
    for field in ('objects', 'supports'):
        for name in a[field]:
            pa, pb = a[field][name], b[field][name]
            error = max(error, float(np.max(np.abs(np.array(pa['position'])-pb['position']))))
            qa, qb = np.array(pa['quaternion']), np.array(pb['quaternion'])
            error = max(error, float(min(np.max(np.abs(qa-qb)), np.max(np.abs(qa+qb)))))
    for field in ('left_ee', 'right_ee'):
        error = max(error, float(np.max(np.abs(np.array(a[field])-b[field]))))
    return error


def verify_joint_path(path, execution_arm):
    """Both arms are legal; the selected arm must have actual planned segments."""
    import pickle
    paths = pickle.loads(Path(path).read_bytes())
    counts = {}
    quality = yaml.safe_load((HERE/'config.yaml').read_text())['scene']['expert_motion_quality']
    limit = quality['max_segment_joint_travel_radians']
    travel_checks = []
    for arm in ('left', 'right'):
        key = arm+'_joint_path'
        counts[key] = len(paths[key])
        for index, segment in enumerate(paths[key]):
            assert segment['status'] == 'Success'
            p, v = np.asarray(segment['position']), np.asarray(segment['velocity'])
            assert p.ndim == 2 and p.shape[-1] == 6 and p.shape == v.shape and len(p) > 0
            assert np.isfinite(p).all() and np.isfinite(v).all()
            travel = np.abs(np.diff(p,axis=0)).sum(axis=0)
            assert float(travel.max()) <= limit+1e-6, (arm,index,travel.tolist())
            travel_checks.append({'arm':arm,'segment':index,'joint_travel_radians':travel.tolist()})
    assert counts[execution_arm+'_joint_path'] > 0
    return {'path':str(path),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'segments':counts,'execution_arm':execution_arm,'verified':True,
            'motion_quality':{'verified':True,'max_segment_joint_travel_radians':limit,'segments':travel_checks}}


def verify(path, expected_instruction, decode_all=False):
    import h5py
    from data.decode_image_bit import decode_image_bit, _has_rgb_marker
    checks = {}
    with h5py.File(path, 'r') as f:
        text = f['instructions'][()]
        assert json.loads(text) == [expected_instruction]
        n = len(f['state/right_ee_poses'])
        assert n > 25
        widths = {'left_arm_joint_states':6, 'right_arm_joint_states':6,
                  'left_ee_joint_states':1, 'right_ee_joint_states':1,
                  'left_ee_poses':7, 'right_ee_poses':7}
        for name, width in widths.items():
            a, b = f['state/'+name][:], f['action/'+name][:]
            assert a.shape == b.shape == (n,width) and np.isfinite(a).all() and np.isfinite(b).all()
            assert np.allclose(a[1:], b[:-1], atol=1e-6)
            if name.endswith('_poses'):
                assert np.allclose(np.linalg.norm(a[:,3:],axis=1),1,atol=1e-3)
        for name in ('cam_head','cam_left_wrist','cam_right_wrist'):
            node = f['vision/'+name]; assert len(node['colors']) == n
            for i in range(n) if decode_all else (0,n//2,n-1):
                encoded = node['colors'][i]
                assert _has_rgb_marker(encoded)
                decoded=decode_image_bit(encoded)
                assert decoded.shape == tuple(node['shape'][:]) and decoded.dtype==np.uint8
            checks[name] = {'frames':n,'shape':node['shape'][:].tolist(),'decoded':n if decode_all else 3}
        # The first saved state must already be the handoff, without grasp prefix.
        handoff = json.loads(f.attrs['handoff_scene'])
        for arm in ('left', 'right'):
            assert np.max(np.abs(f[f'state/{arm}_ee_poses'][0]-handoff[arm+'_ee'])) < 1e-5
        assert f.attrs['execution_arm'] == handoff['execution_arm']
        assert handoff['execution_arm'] in expected_instruction
    return {'frames':n,'cameras':checks,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'verified':True}


def episode(config, root, seed, target, destination, idx, record, debug, shared_grasp_prefix=None, layout_index=0):
    from custom_tasks.task6_cup_bowl_destination_composition_v2.task import task6_cup_bowl_destination_composition_v2, instruction, layout_assignment
    task = task6_cup_bowl_destination_composition_v2()
    args = simulation_args(config, root)
    args['shared_grasp_prefix'] = shared_grasp_prefix
    args['layout_index'] = layout_index
    arm, side = layout_assignment(layout_index)
    result = {'seed':seed,'target':target,'destination':destination,'instruction':instruction(target,destination,arm),
              'layout_index':layout_index,'execution_arm':arm,'shelf_on_left':side,
              'episode_index':idx,'success':False,'started':time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    t0 = time.monotonic()
    try:
        task.setup_demo(now_ep_num=idx,seed=seed,target_category=target,destination=destination,**args)
        task.debug_directory = root/'previews' if debug else None
        task.play_once()
        legal, excess = task.planned_joints_legal()
        result.update(handoff=copy.deepcopy(task.handoff_scene), table_initial=task.table_initial,
                      expert_placement_goal=task.expert_placement_goal,
                      expert_placement_quaternion=task.expert_placement_quaternion,
                      prefix_path_counts=task.prefix_path_counts, outcome=task.outcome(),
                      plan_success=bool(task.plan_success),joints_legal=bool(legal),joint_excess=float(excess))
        assert set(result['handoff']['objects']) == {target}, 'Unexpected distractor in handoff scene'
        result['success'] = bool(task.plan_success and legal and task.check_success())
        if not result['success']:
            return result
        task.save_traj_data(idx)
        result['joint_path_file'] = str(root/'_traj_data'/f'episode{idx}.pkl')
        result['joint_path_check'] = verify_joint_path(result['joint_path_file'], arm)
        task.close_env()
        if not record:
            return result
        args.update(need_plan=False,save_data=True)
        args['expert_placement_goal'] = result['expert_placement_goal']
        args['expert_placement_quaternion'] = result['expert_placement_quaternion']
        args.update(task.load_tran_data(idx))
        task.setup_demo(now_ep_num=idx,seed=seed,target_category=target,destination=destination,**args)
        task.debug_directory = None
        task.play_once()
        err = state_error(result['handoff'],task.handoff_scene)
        result.update(replay_handoff_error=err,replay_outcome=task.outcome())
        result['success'] = bool(err < 1e-5 and task.check_success())
        if not result['success']:
            return result
        task.merge_pkl_to_hdf5_video(instructions=[result['instruction']])
        result['hdf5'] = str(root/'data'/f'episode_{idx:07d}.hdf5')
        result['video'] = str(root/'video'/f'episode_{idx:07d}.mp4')
        import h5py
        with h5py.File(result['hdf5'],'a') as f:
            f.attrs['task_protocol']=config['protocol']
            f.attrs['scene_seed']=seed
            f.attrs['policy_start']='physically_grasped_handoff'
            f.attrs['pregrasp_prefix_included']=False
            f.attrs['target_category']=target
            f.attrs['execution_arm']=arm
            f.attrs['layout_index']=layout_index
            f.attrs['destination']=destination
            f.attrs['handoff_scene']=json.dumps(result['handoff'])
            f.attrs['sampling_note']='Native action-boundary captures plus save_freq physics steps; legacy frequency is not measured Hz.'
        result['verification']=verify(result['hdf5'],result['instruction'])
        import subprocess
        video = subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0',
                  '-show_entries','stream=width,height,nb_read_frames','-of','json',result['video']],text=True)
        result['video_check']=json.loads(video)
        assert int(result['video_check']['streams'][0]['nb_read_frames']) > 25
        task.remove_data_cache()
        return result
    except Exception as exc:
        import traceback
        result.update(success=False,error=repr(exc),traceback=traceback.format_exc())
        result['failure_kind'] = ('physics' if isinstance(exc, RuntimeError) and str(exc) in
            ('Grasp initialization planning failed', 'Physical grasp did not lift target',
             'Grasp unstable before handoff', 'No legal placement inside safe support region') else 'infrastructure')
        if isinstance(exc, RuntimeError) and str(exc).startswith('Expert motion quality rejected:'):
            result['failure_kind'] = 'physics'
        print(result['traceback'],flush=True)
        return result
    finally:
        result['seconds']=time.monotonic()-t0
        write_json(root/'records'/f'episode_{idx:07d}.json',result)
        try:
            if hasattr(task,'_native_scene_step'):
                task.close_env()
        except Exception:
            pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=HERE/'config.yaml')
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--target',choices=['cup','bowl'])
    p.add_argument('--destination',choices=['shelf','food_tray'])
    p.add_argument('--train-layout',action='store_true')
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--layout-index',type=int,default=0)
    p.add_argument('--record',action='store_true')
    p.add_argument('--debug',action='store_true')
    p.add_argument('--probe-reachability',action='store_true')
    args=p.parse_args()
    config=yaml.safe_load(args.config.read_text())
    configure_runtime(config,args.directory)
    if args.probe_reachability:
        from custom_tasks.task6_cup_bowl_destination_composition_v2.task import task6_cup_bowl_destination_composition_v2
        task=task6_cup_bowl_destination_composition_v2()
        task.setup_demo(now_ep_num=0,seed=args.seed,layout_index=args.layout_index,target_category=args.target or 'cup',destination='shelf',**simulation_args(config,args.directory))
        task.prepare_handoff()
        current=list(task.get_arm_pose(task.execution_arm))
        candidates=[current]
        candidates += [[x,y,z]+current[3:] for z in (.96,1.03,1.08) for y in (-.20,-.10,0.) for x in (.03,.18,.38)]
        for start in range(0,len(candidates),10):
            batch=candidates[start:start+10]
            n=len(batch)
            batch += [current]*(10-n)
            planner=getattr(task.robot,task.execution_arm+'_plan_multi_path')
            result=planner(batch)
            for pose,status in zip(batch[:n],result['status'][:n]):
                print('REACHABILITY '+json.dumps({'pose':pose,'status':str(status)}),flush=True)
        task.close_env()
        return 0
    combinations = [('cup','shelf'),('cup','food_tray'),('bowl','shelf')] if args.train_layout else [(args.target,args.destination)]
    results=[]
    cup_prefix=None
    for j,(target,destination) in enumerate(combinations):
        assert target and destination
        result=episode(config,args.directory,args.seed,target,destination,args.index+j,args.record,args.debug,
                       cup_prefix if target=='cup' else None, args.layout_index)
        results.append(result)
        print('RESULT '+json.dumps(result,default=lambda a:np.asarray(a).tolist()),flush=True)
        if not result['success']:
            break
        if target=='cup' and cup_prefix is None:
            import pickle
            paths=pickle.loads(Path(result['joint_path_file']).read_bytes())
            cup_prefix={arm+'_joint_path':paths[arm+'_joint_path'][:result['prefix_path_counts'][arm]]
                        for arm in ('left','right')}
    passed=all(r['success'] for r in results) and len(results)==len(combinations)
    if passed:
        write_json(args.directory/'worker_complete.json',{
            'complete':True,'seed':args.seed,'layout_index':args.layout_index,'recorded':args.record,
            'episodes':[r['episode_index'] for r in results],
            'exit_mode':'normal_completion_skip_native_finalizers'})
    return 0 if passed else 2


if __name__=='__main__':
    code=main()
    if code in (0, 2):
        # SAPIEN/cuRobo can corrupt glibc's allocator during interpreter teardown
        # after all records/files are closed. Do not run those finalizers on a
        # normally closed worker, including a fully recorded physical failure.
        # Exceptions escaping main never get here; the exit code stays nonzero.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    raise SystemExit(code)
