"""Identical physical handoff path used by preparation and policy evaluation."""
import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
import pickle
import sys

PROJECT=Path(__file__).resolve().parents[2]


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n');tmp.replace(path)


def configure(c):
    import yaml
    cfg=yaml.safe_load(Path(c['source_config']).read_text())
    cfg['scene']['safe_half_size']['shelf']=[.24,.15]
    cfg['scene']['shelf_outward_offset']=float(c['shelf_outward_offset'])
    runtime=Path(c['runtime']);os.chdir(runtime)
    sys.path[:0]=[str(PROJECT),str(runtime),cfg['runtime']['curobo_source'],str(runtime/'scripts')]
    import warp
    warp.torch=importlib.import_module('warp._src.torch')
    warp.config.kernel_cache_dir=str(Path(c['log_root'])/'cache/warp')
    assert sha(c['shelf_geometry'])==c['shelf_geometry_sha256']
    return cfg


def build(c,cfg,case,prefix=None,grasp=None):
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import simulation_args
    from custom_tasks.task6_held_shelf_asset_replacement.task import ShelfTask
    out=Path(c['initial_states'])/case['condition']
    kw=simulation_args(cfg,out)
    kw.update(eval_mode=True,collect_data=False,save_data=False,need_plan=True,
              layout_index=case['layout_index'],eval_video_log=False,
              shared_grasp_prefix=prefix,shelf_geometry=c['shelf_geometry'])
    task=ShelfTask()
    task.setup_demo(now_ep_num=case['index'],seed=case['seed'],target_category=case['target'],
                    destination='shelf',**copy.deepcopy(kw))
    if grasp:
        grasp=copy.deepcopy(grasp)
        if grasp.pop('rebase_to_current_object',False):
            import numpy as np
            import transforms3d as t3d
            reference=grasp.pop('reference_object_pose')
            old=np.eye(4);old[:3,:3]=t3d.quaternions.quat2mat(reference['quaternion']);old[:3,3]=reference['position']
            current=task.objects[case['target']].get_pose().to_transformation_matrix()
            delta=current@np.linalg.inv(old)
            for key in ('pre','grasp'):
                pose=np.eye(4);pose[:3,:3]=t3d.quaternions.quat2mat(grasp[key][3:]);pose[:3,3]=grasp[key][:3]
                pose=delta@pose
                grasp[key]=pose[:3,3].tolist()+t3d.quaternions.mat2quat(pose[:3,:3]).tolist()
            grasp['strategy']='accepted_rim_grasp_rebased_to_same_seed_settled_object'
            grasp['object_center']=current[:3,3].tolist()
        task.replay_grasp=grasp
    try:
        task.prepare_handoff()
        assert task.plan_success and task.tracking and task.max_grasp_drift<=.004
        task.success_criterion='stable_support_v2';task.placement_stable_count=0
    except BaseException:
        task.close_env()
        raise
    return task


def restore(c,cfg,row):
    import numpy as np
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    assert sha(row['grasp_prefix_file'])==row['grasp_prefix_sha256']
    with Path(row['grasp_prefix_file']).open('rb') as f:prefix=pickle.load(f)
    task=build(c,cfg,row,prefix=prefix,grasp=row.get('grasp'))
    error=state_error(row['handoff'],task.handoff_scene)
    assert error<1e-5,('Fixed Shelf handoff mismatch',error)
    for key in ('left_ee','right_ee'):assert np.isfinite(task.handoff_scene[key]).all()
    return task,error
