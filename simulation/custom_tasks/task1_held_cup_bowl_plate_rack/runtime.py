"""Task-local runtime with unmodified native head and wrist calibration."""
from pathlib import Path
import copy
import hashlib
import json
import numpy as np
import yaml
from custom_tasks.cup_bowl_shelf.run import configure_runtime as configure_native_runtime

PROJECT = Path(__file__).resolve().parents[2]
CHANNELS = ('head_camera', 'left_camera', 'right_camera')


def configure_runtime(config, directory):
    from custom_tasks.cup_bowl_shelf.prepare_runtime import prepare
    assert not any(key.startswith('head_camera_') for key in config['scene']), 'Camera overrides forbidden'
    assert config['simulation']['camera'] == dict(head_camera_type='D435', wrist_camera_type='D435',
        collect_head_camera=True, collect_wrist_camera=True)
    runtime = Path(directory)/'runtime'
    prepare(runtime, PROJECT)
    native = PROJECT/'RoboTwin/env_cfg/task_config/_camera_config.yml'
    assert (runtime/'env_cfg/task_config/_camera_config.yml').read_bytes() == native.read_bytes()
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
    for urdf_directory in (robot_source/'urdf').iterdir():
        if urdf_directory.is_dir():
            link=private_robot/'urdf'/urdf_directory.name
            if not link.exists():link.symlink_to(urdf_directory,target_is_directory=True)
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
    effective = copy.deepcopy(config)
    effective['runtime']['output_root'] = str(directory)
    return configure_native_runtime(effective)



def simulation_args(config, directory):
    args = copy.deepcopy(config['simulation'])
    robot_source = Path(config['runtime']['assets'])/'embodiments/aloha-agilex'
    embodiment = yaml.safe_load((robot_source/'config.yml').read_text())
    args.update(task_name=config['task_name'], task_config=config['protocol'], save_path=str(directory),
        left_robot_file='./planner_assets/aloha-agilex/', right_robot_file='./planner_assets/aloha-agilex/',
        left_embodiment_config=embodiment, right_embodiment_config=copy.deepcopy(embodiment),
        dual_arm_embodied=True, scene_config=copy.deepcopy(config['scene']), need_plan=True,
        save_data=False, eval_mode=False)
    return args


def verify_cameras(task, config, directory):
    """Check instantiated cameras, not just names in the requested YAML."""
    source = Path(config['runtime']['assets'])/'embodiments/aloha-agilex/config.yml'
    intrinsic_file = PROJECT/'RoboTwin/env_cfg/task_config/_camera_config.yml'
    embodiment = yaml.safe_load(source.read_text())
    intrinsic = yaml.safe_load(intrinsic_file.read_text())['D435']
    head = next(c for c in embodiment['static_camera_list'] if c['name'] == 'head_camera')
    task._update_render()
    cameras = dict(zip(task.cameras.static_camera_name, task.cameras.static_camera_list))
    cameras.update(left_camera=task.cameras.left_camera, right_camera=task.cameras.right_camera)
    expected = np.eye(4)
    forward = np.array(head['forward'])/np.linalg.norm(head['forward'])
    left = np.array(head['left'])/np.linalg.norm(head['left'])
    expected[:3,:3] = np.stack((forward,left,np.cross(forward,left)),axis=1)
    expected[:3,3] = head['position']
    head_pose = cameras['head_camera'].entity.get_pose().to_transformation_matrix()
    assert np.allclose(head_pose, expected, atol=1e-6), 'Native head pose mismatch'
    records = {}
    for channel in CHANNELS:
        camera = cameras[channel]
        assert camera.width == intrinsic['w'] and camera.height == intrinsic['h']
        assert np.isclose(camera.fovy, np.deg2rad(intrinsic['fovy']), atol=1e-6)
        records[channel] = dict(width=camera.width, height=camera.height, fovy_degrees=float(np.rad2deg(camera.fovy)),
            intrinsic_matrix=camera.get_intrinsic_matrix().tolist(),
            pose_matrix=camera.entity.get_pose().to_transformation_matrix().tolist())
    record = dict(channels=list(CHANNELS), native_calibration_verified=True, cameras=records,
        head_native_config=head, source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                               for p in (source,intrinsic_file)})
    (Path(directory)/'camera_verification.json').write_text(json.dumps(record,indent=2)+'\n')
    return record
