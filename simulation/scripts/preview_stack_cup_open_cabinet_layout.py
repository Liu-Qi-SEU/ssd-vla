#!/usr/bin/env python3
"""Native scene layout review only: no planning, expert collection or training."""
import ssd_paths as paths
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

PROJECT = Path(__file__).resolve().parents[1]
OUT = paths.RUNS
CUP = paths.ROBOTWIN / 'assets/objects/021_cup'
CABINET = paths.OVERLAY / 'comb10/slide_cabinet.xml'
sys.path.insert(0, str(PROJECT))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--layout-style', choices=['row', 'staggered'], default='row')
    parser.add_argument('--check-nesting', action='store_true', help='Independent gravity-only fit; no expert motion.')
    parser.add_argument('--held', action='store_true', help='Physically pinch a cup before the shared initial state.')
    parser.add_argument('--episode-config', type=Path)
    parser.add_argument('--episode-index', type=int, default=0)
    parser.add_argument('--pilot', action='store_true')
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import yaml
    from PIL import Image, ImageDraw, ImageFont
    import sapien
    import sapien.core as sp
    import transforms3d as t3d
    from sapien.pysapien.render import SapienRenderer

    # Bind before Base_Task creates its renderer. CUDA_VISIBLE_DEVICES is set by
    # the caller after checking administrator admission; no planner is started.
    device = sapien.Device('cuda:0')
    sapien.render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    selected_renderer = SapienRenderer(device)
    probe = sapien.render.RenderSystem()
    assert probe.device.pci_string == device.pci_string
    print('RENDER_DEVICE', device.pci_string, probe.device.name, flush=True)

    native_intrinsics = paths.ROBOTWIN/'env_cfg/task_config/_camera_config.yml'
    embodiment_path = paths.ROBOTWIN / 'assets/embodiments/aloha-agilex/config.yml'
    embodiment = yaml.safe_load(embodiment_path.read_text())
    intrinsics = yaml.safe_load(native_intrinsics.read_text())['D435']
    upright = t3d.euler.euler2quat(np.pi/2, 0, 0)
    native_scale = np.array(json.loads((CUP/'model_data0.json').read_text())['scale'])
    # Source mesh dimensions verified by the preceding asset review and exact
    # mesh section check. SAPIEN loads the original GLB directly below.
    cup_vertices = np.array([[-.041277015447616576,-.040989035129547116,0.],
                             [.041277015447616576,.040989035129547116,.088]])
    cup_height = .088
    source_factor, target_factor = 1.0, 1.0
    cabinet_factor = .6
    source_abs_x, target_abs_x = .24, .125
    row_y = .10
    source_y = row_y if args.layout_style == 'row' else row_y-.045
    target_y = row_y if args.layout_style == 'row' else row_y+.015
    cabinet_abs_x, cabinet_y = .115, row_y
    if args.held:
        source_abs_x, target_abs_x = .14, .23
        source_y, target_y = -.08, row_y
    opening = .12
    episode_cfg = None
    if args.episode_config:
        assert args.held
        episode_cfg = yaml.safe_load(args.episode_config.read_text())
        source_abs_x = episode_cfg['scene']['held_cup_abs_x_m']
        target_abs_x = episode_cfg['scene']['receiver_abs_x_m']
        source_y = episode_cfg['scene']['held_cup_y_m']
        target_y = episode_cfg['scene']['row_y_m']
        cabinet_abs_x = episode_cfg['scene']['cabinet_abs_x_m']
        cabinet_y = target_y
        from custom_tasks.stack_cup_open_cabinet_held.expert import specification
        assert not args.pilot and 0 <= args.episode_index < 200
        spec = specification(args.episode_index)
        spec['seed'] = 1040000 + spec['pair']
        rng = np.random.default_rng(spec['seed'])
        jitter = float(episode_cfg['scene']['position_jitter_m'])
        delta_x,delta_y = map(float,rng.uniform(-jitter,jitter,2))
        source_abs_x += delta_x;target_abs_x += delta_x;cabinet_abs_x += delta_x
        source_y += delta_y;target_y += delta_y;cabinet_y += delta_y
    scene_cfg = dict(table_height_m=.74, source_cup_scale_multiplier=source_factor,
        receiving_cup_scale_multiplier=target_factor, cabinet_uniform_scale=cabinet_factor,
        source_cup_abs_x_m=source_abs_x, receiving_cup_abs_x_m=target_abs_x,
        source_cup_y_m=source_y, receiving_cup_y_m=target_y,
        cabinet_abs_x_m=cabinet_abs_x, cabinet_y_m=cabinet_y, door_opening_preview_m=opening,
        layout_style=args.layout_style, door_open_direction='towards_table_center',
        held_initial_state=args.held,
        layouts=['cups_left_cabinet_right', 'cabinet_left_cups_right'],
        id_prompts=['Stack cup.', 'Open cabinet.'],
        pairing='Identical full initial state for both prompts; equally balanced four task/layout cells.',
        stacking='Both same-size cups upright; lift outer cup and nest it into neighboring inner cup.',
        arm_rule='Use the arm on the same side as the selected task area.',
        motion='Side grasp, fixed wrist orientation, lift-short inward translate-vertical lower; slide cabinet inward.',
        stage='initial_layout_review_only', collection_started=False)
    if args.held:
        scene_cfg.update(stacking='One upright cup physically pinched at initial state; place into table cup.',
            pairing='Exact same held-cup state for both prompts; open cabinet with free opposite arm.',
            motion='Maintain cup orientation; short forward translate then lower and release. Other arm opens inward cabinet.',
            held_cup_initial_bottom_z_m=.85, held_grasp_style='same_side_upper_body_pinch')
    (out/'layout.yaml').write_text(yaml.safe_dump(scene_cfg, allow_unicode=True, sort_keys=False))
    (out/'preview_source.py').write_bytes(Path(__file__).read_bytes())

    def add_cup(task, name, xy, factor):
        builder = task.scene.create_actor_builder()
        builder.add_multiple_convex_collisions_from_file(filename=str(CUP/'collision/base0.glb'),
            scale=(native_scale*factor).tolist(), density=600,
            material=task.scene.create_physical_material(.7, .6, 0))
        builder.add_visual_from_file(filename=str(CUP/'visual/base0.glb'), scale=(native_scale*factor).tolist())
        actor = builder.build(name=name)
        if args.held:
            actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).mass = .08
        actor.set_pose(sp.Pose([*xy, .7405-float(cup_vertices[:, 2].min())*factor], upright))
        return actor

    def vec(text, default):
        return np.array(list(map(float, text.split()))) if text else np.array(default, dtype=float)

    def add_cabinet(task, side):
        """MJCF boxes/cylinders -> SAPIEN, preserving visual/collision separation.

        Reflect x for a left-side cabinet, including door axis and handle. The
        source XML is never changed. This primitive-only asset has no meshes.
        """
        # Mirror the entire cabinet, including its solid half: simply reversing
        # the joint axis would slide the door out of the cabinet rather than
        # over its closed half. The right cabinet opens -x, left cabinet +x.
        mirror = -side
        ab = task.scene.create_articulation_builder()
        base = ab.create_link_builder()
        base.set_name('cabinet_body')
        door = ab.create_link_builder(base)
        door.set_name('cabinet_sliding_door')
        door.set_joint_name('slidedoor_joint')
        # Prismatic SAPIEN joints move along the joint frame x axis.
        door.set_joint_properties('prismatic', limits=np.array([[0., .44*cabinet_factor]]),
            pose_in_parent=sp.Pose([mirror*(-.1225)*cabinet_factor, -.16*cabinet_factor, .1*cabinet_factor],
                [1, 0, 0, 0] if mirror == 1 else [0, 0, 0, 1]),
            pose_in_child=sp.Pose([0, 0, 0], [1, 0, 0, 0] if mirror == 1 else [0, 0, 0, 1]),
            friction=.2, damping=2.)
        body = ET.parse(CABINET).getroot().find('.//body[@name="object"]')
        physical = task.scene.create_physical_material(.6, .5, 0)
        def add_geoms(node, link, fixed):
            for geom in node.findall('geom'):
                position = vec(geom.get('pos'), [0, 0, 0])*cabinet_factor
                position[0] *= mirror
                if fixed:
                    position[2] += .1*cabinet_factor
                size = vec(geom.get('size'), [.01, .01, .01])*cabinet_factor
                rotation = t3d.euler.euler2mat(*vec(geom.get('euler'), [0, 0, 0]), axes='rxyz')
                if geom.get('type') == 'cylinder':
                    # MJCF cylinder length is along z; SAPIEN cylinder along x.
                    rotation = rotation @ t3d.euler.euler2mat(0, -np.pi/2, 0)
                if mirror == -1:
                    # Reflection conjugation preserves a proper rotation; all
                    # current primitive shapes are centrally symmetric.
                    reflection = np.diag([-1., 1., 1.])
                    rotation = reflection @ rotation @ reflection
                pose = sp.Pose(position, t3d.quaternions.mat2quat(rotation))
                if geom.get('class') == 'slide_collision':
                    if geom.get('type') == 'box':
                        link.add_box_collision(pose=pose, half_size=size, material=physical, density=500)
                    else:
                        link.add_cylinder_collision(pose=pose, radius=float(size[0]), half_length=float(size[1]), material=physical)
                else:
                    mat = sapien.render.RenderMaterial()
                    mat.set_base_color([.38, .43, .52, 1] if 'metal' not in geom.get('material', '') else [.42, .44, .46, 1])
                    mat.set_roughness(.6)
                    if geom.get('type') == 'box':
                        link.add_box_visual(pose=pose, half_size=size, material=mat)
                    else:
                        link.add_cylinder_visual(pose=pose, radius=float(size[0]), half_length=float(size[1]), material=mat)
        add_geoms(body, base, True)
        add_geoms(body.find('body'), door, False)
        cabinet = ab.build(fix_root_link=True)
        cabinet.set_root_pose(sp.Pose([side*cabinet_abs_x, cabinet_y, .7401]))
        cabinet.set_qpos([0.])
        joint = cabinet.get_active_joints()[0]
        joint.set_drive_property(stiffness=1500, damping=100)
        joint.set_drive_target(0.)
        return cabinet

    class Layout:
        """Static review avoids importing GPU planners or policy dependencies."""
        def __init__(self):
            self.renderer = selected_renderer
            self.engine = sp.Engine()
            self.engine.set_renderer(self.renderer)
            sapien.render.set_camera_shader_dir('rt')
            sapien.render.set_ray_tracing_samples_per_pixel(32)
            sapien.render.set_ray_tracing_path_depth(8)
            sapien.render.set_ray_tracing_denoiser('oidn')
            self.scene = self.engine.create_scene(sp.SceneConfig())
            self.scene.set_timestep(1/250)
            self.scene.add_ground(0)
            self.scene.default_physical_material = self.scene.create_physical_material(.5,.5,0)
            self.scene.set_ambient_light([.5,.5,.5])
            self.scene.add_directional_light([0,.5,-1],[.5,.5,.5],shadow=True)
            for xy in [[1,0,1.8],[-1,0,1.8]]:
                self.scene.add_point_light(xy,[1,1,1],shadow=True)
            for name, xyz, half, color in [('table',[0,0,.715],[.6,.35,.025],[1,1,1,1]),
                                         ('wall',[0,1,1.5],[3,.6,1.5],[1,.9,.9,1])]:
                builder = self.scene.create_actor_builder()
                builder.set_physx_body_type('static')
                builder.add_box_collision(half_size=half)
                builder.add_box_visual(half_size=half,material=color)
                builder.set_initial_pose(sp.Pose(xyz))
                builder.build(name=name)
            loader = self.scene.create_urdf_loader()
            loader.fix_root_link = True
            self.robot = loader.load(str(embodiment_path.parent/embodiment['urdf_path']))
            if args.held:
                for link in self.robot.get_links():
                    link.mass = 1.
            native_robot_pose = embodiment['robot_pose'][0]
            self.robot.set_root_pose(sp.Pose(native_robot_pose[:3],native_robot_pose[3:]))
            qpos = self.robot.get_qpos()
            for i,joint in enumerate(self.robot.get_active_joints()):
                is_gripper = joint.name in {'fl_joint7','fl_joint8','fr_joint7','fr_joint8'}
                qpos[i] = .045 if is_gripper else 0.
                joint.set_drive_property(stiffness=1000,damping=200)
                joint.set_drive_target(qpos[i])
            self.robot.set_qpos(qpos)
            for _ in range(250):
                self.scene.step()
            self.change_layout(1)

        def change_layout(self, cabinet_side):
            if hasattr(self, 'cups'):
                for actor in self.cups:
                    self.scene.remove_actor(actor)
                self.scene.remove_articulation(self.cabinet)
            cup_side = -cabinet_side
            self.cups = [add_cup(self, 'source_cup', [cup_side*source_abs_x, source_y], source_factor),
                         add_cup(self, 'receiving_cup', [cup_side*target_abs_x, target_y], target_factor)]
            self.cabinet = add_cabinet(self, cabinet_side)
            if args.held:
                self.prepare_held(cup_side)

        def prepare_held(self, cup_side):
            """Physical pinch on a temporary support, then remove that support.

            No welds, attachment, gravity disabling or held-object pose updates
            are used during the stability check. This initializes a held scene;
            it is not an expert placing trajectory.
            """
            arm = 'left' if cup_side == -1 else 'right'
            prefix = 'fl' if cup_side == -1 else 'fr'
            robot = self.robot
            joints = robot.get_active_joints()
            indices = [i for i,j in enumerate(joints) if j.name in {f'{prefix}_joint{k}' for k in range(1,7)}]
            fingers = [i for i,j in enumerate(joints) if j.name in {f'{prefix}_joint7',f'{prefix}_joint8'}]
            model = robot.create_pinocchio_model()
            link_index = list(robot.get_links()).index(robot.find_link_by_name(prefix+'_link6'))
            mask = np.zeros(robot.dof, dtype=np.int32); mask[indices] = 1
            home = np.zeros(robot.dof)
            for i,j in enumerate(joints):
                if j.name in {'fl_joint7','fl_joint8','fr_joint7','fr_joint8'}:
                    home[i] = .045
            old_seed_file = PROJECT/'configs/ik'/('cup_'+arm)/'episode_0000.json'
            old = json.loads(old_seed_file.read_text())
            seed = home.copy()
            seed[indices] = np.array(old['robot_state'][arm]['qpos'])[indices]
            source = self.cups[0]
            body = source.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            cup_goal = np.array([cup_side*source_abs_x, source_y, .8505])
            support_builder = self.scene.create_actor_builder()
            support_builder.set_physx_body_type('static')
            support_builder.add_box_collision(half_size=[.048,.048,.004])
            support_builder.set_initial_pose(sp.Pose([*cup_goal[:2],.846]))
            support = support_builder.build(name='temporary_initialization_support')
            attempts = []
            for approach_angle in [.25, .5, 0.]:
                approach = np.array([-cup_side*np.cos(approach_angle),np.sin(approach_angle),0.])
                closing = np.cross([0,0,1.],approach)
                for roll in [0.,np.pi]:
                    rotation = np.column_stack((approach,closing,[0.,0.,1.]))@t3d.euler.euler2mat(roll,0,0)
                    for forward_distance in [.12,.11,.13]:
                        flange = cup_goal+np.array([0,0,.06])-forward_distance*approach
                        world = sp.Pose(flange,t3d.quaternions.mat2quat(rotation))
                        goal = robot.get_root_pose().inv()*world
                        solved = None
                        for qseed in [seed,home]:
                            q,ok,error = model.compute_inverse_kinematics(link_index,goal,initial_qpos=qseed,
                                active_qmask=mask,eps=1e-5,max_iterations=800,dt=.2,damp=1e-6)
                            if ok and np.max(np.abs(np.array(q)[indices]))<np.pi-.02:
                                solved = np.array(q); break
                        if solved is None:
                            continue
                        solved[fingers] = .045
                        robot.set_qpos(solved); robot.set_qvel(np.zeros(robot.dof))
                        for i,j in enumerate(joints):
                            j.set_drive_target(float(solved[i]))
                        source.set_pose(sp.Pose(cup_goal,upright))
                        body.set_linear_velocity([0,0,0]);body.set_angular_velocity([0,0,0])
                        for _ in range(100):
                            self.scene.step()
                        for i in fingers:
                            joints[i].set_drive_target(-.01)
                        for _ in range(300):
                            self.scene.step()
                        self.scene.remove_actor(support)
                        for _ in range(250):
                            self.scene.step()
                        start = source.get_pose().p.copy()
                        finger_names = {prefix+'_link7',prefix+'_link8'}
                        both_count = 0
                        contact_names = set()
                        max_drift = 0.
                        for _ in range(125):
                            self.scene.step()
                            seen = set()
                            for contact in self.scene.get_contacts():
                                names = {b.entity.name for b in contact.bodies}
                                if source.name in names and contact.points:
                                    if any(point.separation<.0005 for point in contact.points):
                                        seen.update(names&finger_names)
                            contact_names.update(seen)
                            both_count += seen == finger_names
                            max_drift = max(max_drift,float(np.linalg.norm(source.get_pose().p-start)))
                        pose = source.get_pose()
                        up = t3d.quaternions.quat2mat(pose.q)@np.array([0.,1.,0.])
                        tilt = float(np.rad2deg(np.arccos(np.clip(up[2],-1,1))))
                        record = dict(arm=arm,approach_angle_radians=approach_angle,roll_radians=roll,
                            flange_offset_m=forward_distance,cup_position=pose.p.tolist(),cup_quaternion=pose.q.tolist(),
                            tilt_degrees=tilt,grip_contacts=sorted(contact_names),both_finger_contact_steps=both_count,
                            checked_steps=125,max_translation_over_125_steps_m=max_drift,
                            temporary_support_removed=True,no_attachment=True,gravity_enabled=True,
                            qpos=robot.get_qpos().tolist(),drive_targets=[float(j.get_drive_target()[0]) for j in joints])
                        attempts.append(record)
                        save(out/('held_attempts_'+arm+'.json'),attempts)
                        print('HELD_ATTEMPT',arm,approach_angle,roll,forward_distance,pose.p.tolist(),tilt,both_count,max_drift,flush=True)
                        if pose.p[2]>.83 and tilt<8 and max_drift<.002 and both_count>=120:
                            self.held_proof = record
                            # Failed candidate grasps can knock the receiver.
                            # It is a scene prop, so restore its requested
                            # tabletop initial pose before the final settle.
                            receiver = self.cups[1]
                            receiver.set_pose(sp.Pose([cup_side*target_abs_x,target_y,.7405],upright))
                            rd = receiver.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
                            rd.set_linear_velocity([0,0,0]);rd.set_angular_velocity([0,0,0])
                            return
                        # Recreate support only for another independent initial
                        # grasp attempt. Never leave it in the final scene.
                        support_builder = self.scene.create_actor_builder()
                        support_builder.set_physx_body_type('static')
                        support_builder.add_box_collision(half_size=[.048,.048,.004])
                        support_builder.set_initial_pose(sp.Pose([*cup_goal[:2],.846]))
                        support = support_builder.build(name='temporary_initialization_support')
            raise RuntimeError('No physically stable same-side held cup: '+arm)

    task = Layout()
    cameras = {}
    native_head = next(c for c in embodiment['static_camera_list'] if c['name']=='head_camera')
    f = np.array(native_head['forward']); f = f/np.linalg.norm(f)
    l = np.array(native_head['left']); l = l/np.linalg.norm(l)
    head_matrix = np.eye(4)
    head_matrix[:3,:3] = np.stack([f,l,np.cross(f,l)],axis=1)
    head_matrix[:3,3] = native_head['position']
    for channel in ['head_camera','left_camera','right_camera']:
        cameras[channel] = task.scene.add_camera(channel,intrinsics['w'],intrinsics['h'],np.deg2rad(intrinsics['fovy']),.1,100)
    cameras['head_camera'].set_pose(sp.Pose(head_matrix))
    def update_wrist():
        for side in ['left','right']:
            pose = task.robot.find_link_by_name(side+'_camera').get_pose()
            cameras[side+'_camera'].set_pose(pose)
    update_wrist()
    assert np.allclose(cameras['head_camera'].get_pose().to_transformation_matrix(),head_matrix,atol=1e-6)
    camera_proof = dict(native_calibration_verified=True,head_native_config=native_head,
        cameras={k:dict(width=c.width,height=c.height,fovy_degrees=float(np.rad2deg(c.fovy)),
            pose_matrix=c.get_pose().to_transformation_matrix().tolist()) for k,c in cameras.items()})
    save(out/'camera_verification.json',camera_proof)
    if episode_cfg is not None:
        if not spec['cups_left']:
            task.change_layout(-1)
        for _ in range(625):
            task.robot.set_qf(task.robot.compute_passive_force(gravity=True,coriolis_and_centrifugal=True))
            task.scene.step()
        update_wrist()
        camera_proof['cameras']={k:dict(width=c.width,height=c.height,fovy_degrees=float(np.rad2deg(c.fovy)),
            intrinsic_matrix=c.get_intrinsic_matrix().tolist(),
            pose_matrix=c.get_pose().to_transformation_matrix().tolist()) for k,c in cameras.items()}
        save(out/'camera_verification.json',camera_proof)
        robot = task.robot
        source, receiver = task.cups
        arm = 'left' if spec['cups_left'] else 'right'
        assert task.held_proof['arm'] == arm and task.held_proof['both_finger_contact_steps'] == 125
        assert abs(source.get_pose().p[0]) > abs(receiver.get_pose().p[0]) + .035
        assert source.get_pose().p[2] > .83 and abs(receiver.get_pose().p[2]-.74) < .003
        assert abs(task.cabinet.get_qpos()[0]) < .0001
        fingers = {'left': {'fl_link7','fl_link8'}, 'right': {'fr_link7','fr_link8'}}[arm]
        touching = set()
        for contact in task.scene.get_contacts():
            names = {body.entity.name for body in contact.bodies}
            if source.name in names and any(p.separation < .0005 for p in contact.points):
                touching.update(names & fingers)
        assert touching == fingers
        def pose(obj):
            return dict(position=obj.p.tolist(),quaternion=obj.q.tolist())
        state = dict(cups=[pose(a.get_pose()) for a in task.cups], qpos=robot.get_qpos().tolist(),
                     qvel=robot.get_qvel().tolist(), drive_targets=[float(j.get_drive_target()[0]) for j in robot.get_active_joints()],
                     cabinet_root=pose(task.cabinet.get_root_pose()),door_qpos=task.cabinet.get_qpos().tolist(),
                     door_qvel=task.cabinet.get_qvel().tolist())
        for a, row in zip(task.cups, state['cups']):
            body = a.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
            row.update(velocity=body.linear_velocity.tolist(),angular_velocity=body.angular_velocity.tolist())
        task.scene.update_render()
        images = {}
        for key, camera in cameras.items():
            camera.take_picture()
            rgb = np.clip(camera.get_picture('Color')[...,:3]*255,0,255).astype(np.uint8)
            assert rgb.shape == (240,320,3) and rgb.std() > 5
            path = out/(key+'.png')
            Image.fromarray(rgb).save(path)
            images[path.name] = digest(path)
        save(out/'initial.json',dict(specification=spec, held_arm=arm, state=state, camera=camera_proof,
             images=images, pci=device.pci_string, held_proof=task.held_proof, expert_actions=0, verified=True))
        from rollout import run
        run(task,cameras,update_wrist,out,spec,episode_cfg)
        return

    # Allocate the two high-resolution review cameras only for layout previews.
    head = cameras['head_camera']
    # Extra review sensor has exactly the native head extrinsics/fovy/aspect.
    # It does not alter any training sensor or its 320x240 observations.
    review = task.scene.add_camera('review_only_native_head_high_resolution', 1280, 960, head.fovy, .1, 100)
    review.set_pose(head.entity.get_pose())
    overhead = task.scene.add_camera('review_only_overhead', 1000, 700, np.deg2rad(44), .05, 100)
    top_rotation = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
    overhead.set_pose(sp.Pose([0, -.025, 1.9], t3d.quaternions.mat2quat(top_rotation)))

    def capture(cam, path):
        task.scene.update_render()
        cam.take_picture()
        arr = np.clip(cam.get_picture('Color')[..., :3]*255, 0, 255).astype(np.uint8)
        Image.fromarray(arr).save(path)

    records = []
    for side, name in [(1, 'A_cups_left_cabinet_right'), (-1, 'B_cabinet_left_cups_right')]:
        if side == -1:
            task.change_layout(side)
        for _ in range(500):
            task.scene.step()
        before = [a.get_pose().p.copy() for a in task.cups]
        for _ in range(125):
            task.scene.step()
        drift = [float(np.linalg.norm(a.get_pose().p-p)) for a, p in zip(task.cups, before)]
        assert max(drift) < .001, drift
        update_wrist()
        for channel in ('head_camera', 'left_camera', 'right_camera'):
            capture(cameras[channel],out/f'{name}_{channel}.png')
        capture(review, out/f'{name}_head_hd.png')
        capture(overhead, out/f'{name}_overhead.png')
        record = dict(layout=name, cups=[dict(name=a.name, position=a.get_pose().p.tolist(),
            quaternion=a.get_pose().q.tolist()) for a in task.cups], cup_drift_over_125_steps_m=drift,
            cabinet_root=task.cabinet.get_root_pose().p.tolist(), door_qpos=task.cabinet.get_qpos().tolist(),
            same_initial_state_for_both_tasks=True, intended_active_arms=dict(stack='left' if side==1 else 'right',
                open='right' if side==1 else 'left'))
        if args.held:
            record['held_initialization'] = dict(task.held_proof)
            record['held_initialization']['position_at_render'] = task.cups[0].get_pose().p.tolist()
            record['same_held_state_for_stack_and_open'] = True
        # Kinematic illustration only: no robot opens the door.
        door_link = next(link for link in task.cabinet.get_links() if link.name=='cabinet_sliding_door')
        closed_position = door_link.get_pose().p.copy()
        task.cabinet.set_qpos([opening])
        displacement = door_link.get_pose().p-closed_position
        assert np.allclose(displacement,[-side*opening,0,0],atol=1e-6), displacement
        record['door_geometry_check'] = dict(closed_position=closed_position.tolist(),
            opened_position=door_link.get_pose().p.tolist(), displacement_m=displacement.tolist(),
            direction='towards_table_center', robot_opening_validated=False)
        capture(review, out/f'{name}_DIRECTION_ONLY_NOT_INITIAL.png')
        task.cabinet.set_qpos([0.])
        records.append(record)
        print('INITIAL_LAYOUT_RENDERED', name, 'drift', drift, flush=True)

    # Independent gravity-only fit check. This teleports the cup over the target;
    # it is explicitly NOT an expert trajectory or robot reachability test.
    fit = None
    if args.check_nesting:
        source, target = task.cups
        source.set_pose(sp.Pose([*target.get_pose().p[:2], .74+cup_height*target_factor+.006], upright))
        dynamic = source.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        dynamic.set_linear_velocity([0, 0, 0])
        dynamic.set_angular_velocity([0, 0, 0])
        for _ in range(1000):
            task.scene.step()
        p0 = source.get_pose().p.copy()
        for _ in range(125):
            task.scene.step()
        fitted = source.get_pose()
        axis = t3d.quaternions.quat2mat(fitted.q) @ np.array([0, 1., 0])
        relative = fitted.p-target.get_pose().p
        fit = dict(kind='gravity_only_no_robot', source_position=fitted.p.tolist(), target_position=target.get_pose().p.tolist(),
            source_bottom_above_table_m=float(fitted.p[2]+cup_vertices[:,2].min()-.74),
            source_rim_above_target_rim_m=float(relative[2]+cup_height*(source_factor-target_factor)),
            horizontal_offset_m=float(np.linalg.norm(relative[:2])), tilt_degrees=float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1)))),
            drift_125_steps_m=float(np.linalg.norm(fitted.p-p0)), robot_grasp_validated=False)
        capture(review, out/'stack_gravity_fit_NOT_INITIAL_head_hd.png')
        capture(overhead, out/'stack_gravity_fit_NOT_INITIAL_overhead.png')

    font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
    font = lambda n: ImageFont.truetype(font_path, n)
    sheet = Image.new('RGB', (1600, 1390), '#edf2f7')
    draw = ImageDraw.Draw(sheet)
    title = ('Held 初始场景｜手持一杯、桌上一杯、柜门关闭' if args.held else
             '初始场景｜双杯分开、柜门关闭｜杯柜并排、门向内滑')
    draw.text((26, 14), title, font=font(32), fill='#153244')
    draw.text((26, 59), '同一初态配两指令：Stack cup. / Open cabinet.；左侧任务用左臂，右侧任务用右臂。', font=font(23), fill='#455c6b')
    for i, record in enumerate(records):
        x = i*800
        title = (['A：左臂持杯，接收杯左、柜子右','B：右臂持杯，接收杯右、柜子左'] if args.held else
                 ['A：杯子在左，柜子在右', 'B：柜子在左，杯子在右'])[i]
        draw.text((x+20, 104), title, font=font(26), fill='#153244')
        im = Image.open(out/f'{record["layout"]}_head_hd.png').resize((800, 600), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, 151))
        draw.text((x+20, 767), '原生头相机位姿 · 高清查看图', font=font(22), fill='#455c6b')
        top = Image.open(out/f'{record["layout"]}_overhead.png').resize((780, 546), Image.Resampling.LANCZOS)
        sheet.paste(top, (x+10, 810))
    sheet.save(out/'initial_layout_AB.jpg', quality=95, subsampling=0)
    save(out/'preview_receipt.json', dict(stage='initial_layout_review_only', expert_collection_started=False,
        training_started=False, robot_motion_planning=False, config=scene_cfg, initial_layouts=records,
        camera_verification=camera_proof, render_device=dict(pci=device.pci_string, name=probe.device.name),
        cup_native_extents_m=np.ptp(cup_vertices, axis=0).tolist(), gravity_fit=fit,
        source_sha256={str(p): digest(p) for p in [CUP/'visual/base0.glb', CUP/'collision/base0.glb', CUP/'model_data0.json', CABINET,
            embodiment_path, native_intrinsics, Path(__file__)]}))
    print('GRAVITY_ONLY_FIT', json.dumps(fit), flush=True)
    print('PREVIEW_COMPLETE', out/'initial_layout_AB.jpg', flush=True)


if __name__ == '__main__':
    main()
