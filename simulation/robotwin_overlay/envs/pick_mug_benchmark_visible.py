"""Handle-only mug grasping with counterbalanced orientations and positions."""
import ssd_paths as paths
from pathlib import Path
import numpy as np
import sapien
from ._base_task import Base_Task
from .utils import ArmTag, create_actor

ASSETS = paths.OVERLAY / 'scenes/task4/assets'


class pick_mug_benchmark_visible(Base_Task):
    HOLD_STEPS = 150

    def setup_scene(self, **kwargs):
        super().setup_scene(**kwargs)
        # A local task setting: deterministic raster rendering avoids the noisy,
        # overexposed native path-tracing preview while preserving physics.
        sapien.render.set_camera_shader_dir('default')
        self.scene.set_ambient_light([0.25, 0.25, 0.25])
        for light in self.point_light_lst:
            light.set_color([0.5, 0.5, 0.5])

    def _update_render(self):
        super()._update_render()
        # Fixed calibration from each physical wrist mount toward its own TCP.
        # This depends only on robot geometry, never the selected object/label.
        for arm in ['left','right']:
            mount = getattr(self.robot,f'{arm}_camera').get_pose()
            position = mount.p
            forward = np.asarray(getattr(self.robot,f'get_{arm}_tcp_pose')()[:3])-position
            forward /= np.linalg.norm(forward)
            left = mount.to_transformation_matrix()[:3,1].copy()
            left -= forward*np.dot(left,forward)
            left /= np.linalg.norm(left)
            matrix = np.eye(4)
            matrix[:3,:3] = np.stack([forward,left,np.cross(forward,left)],axis=1)
            matrix[:3,3] = position
            camera = getattr(self.cameras,f'{arm}_camera')
            camera.set_fovy(np.deg2rad(60),True)
            camera.entity.set_pose(sapien.Pose(matrix))
        self.scene.update_render()

    def setup_demo(self, **kwargs):
        self.spec = kwargs['episode_spec']
        self.scene_seed = int(kwargs['seed'])
        self.bottle_contact_cycle = bool(kwargs.get('bottle_contact_cycle',False))
        self.explicit_bottle_contact = kwargs.get('explicit_bottle_contact')
        self.initial_robot_fraction_limit = float(kwargs.get('initial_robot_fraction_limit',0.05))
        self.actual_custom_camera_calibration = kwargs.get('custom_camera_calibration',{})
        self.objects = {}
        super()._init_task_env_(**kwargs)
        calibration=kwargs.get('custom_camera_calibration',{})
        if 'head_fovy_degrees' in calibration:
            self.head_camera().set_fovy(np.deg2rad(calibration['head_fovy_degrees']),True)
        self.target_key = self.spec['target']
        self.target = self.objects[self.target_key]
        self.required_arm = self.spec.get('required_arm') or ('left' if self.target.get_pose().p[0] < 0 else 'right')
        self.inactive_arm = 'right' if self.required_arm == 'left' else 'left'
        self.arm_tag = ArmTag(self.required_arm)
        self.initial_positions = {k: v.get_pose().p.copy() for k, v in self.objects.items()}
        self.initial_poses = {k: v.get_pose().to_transformation_matrix().tolist() for k, v in self.objects.items()}
        self.target_is_mug = self.target_key.endswith('mug')
        self.finger_names = {joint.child_link.get_name() for joint, _, _ in
                             getattr(self.robot, f'{self.required_arm}_gripper')}
        self.initial_active_joints = self.real_joints(self.required_arm)
        self.initial_inactive_joints = self.real_joints(self.inactive_arm)
        self.initial_inactive_tcp = self.tcp(self.inactive_arm)
        self.held_steps = 0
        self.hold_trace = []
        self.frame_states = []
        self.motion_stages = []
        self.grasp_snapshot = None
        self.initial_head_framing = self.head_framing()
        assert not self.cluttered_objs and not self.record_cluttered_objects
        self.scene_actor_names = [a.get_name() for a in self.scene.get_all_actors()]
        expected_actor_names = set(self.objects) | {'ground', 'wall', 'table'}
        if self.plate is not None:
            expected_actor_names.add('plate')
        assert set(self.scene_actor_names) == expected_actor_names
        self.head_segmentation_frames = []
        self.object_actor_ids = {k:int(a.actor.per_scene_id) for k,a in self.objects.items()}
        self.robot_actor_ids = sorted({int(getattr(link,'entity',link).per_scene_id)
                                      for arm in ['left','right']
                                      for link in getattr(self.robot,f'{arm}_entity').get_links()})
        self.initial_visibility = self.measure_head_visibility(isolated=True)
        self.final_visibility = None
        self.initial_support_contacts = []
        if self.spec.get('scene_protocol') == 'bottle_plate_state_v1':
            for contact in self.scene.get_contacts():
                names = [body.entity.name for body in contact.bodies]
                if self.target_key in names:
                    self.initial_support_contacts.append(dict(
                        actors=names,
                        points=[dict(position=point.position.tolist(), impulse=point.impulse.tolist(),
                                     separation=float(point.separation)) for point in contact.points]))

    def head_camera(self):
        index = self.cameras.static_camera_name.index('head_camera')
        return self.cameras.static_camera_list[index]

    def measure_head_visibility(self, isolated=False):
        self.get_obs()
        camera = self.head_camera()
        labels = camera.get_picture('Segmentation')[:,:,1].copy()
        counts = {k:int((labels==actor_id).sum()) for k,actor_id in self.object_actor_ids.items()}
        result = dict(visible_pixels=counts,
                      robot_pixels=int(np.isin(labels,self.robot_actor_ids).sum()),
                      image_pixels=int(labels.size))
        if isolated:
            # Reference masks are diagnostic renders only. Restore every visual
            # body before recording RGB; physics and training images stay intact.
            bodies = [(e,c,float(c.visibility)) for e in self.scene.get_entities()
                      for c in e.get_components() if isinstance(c,sapien.render.RenderBodyComponent)]
            reference = {}
            self.initial_reference_masks = {}
            try:
                for name,actor in self.objects.items():
                    for entity,component,visibility in bodies:
                        component.visibility = visibility if entity.per_scene_id==actor.actor.per_scene_id else 0
                    self.scene.update_render()
                    camera.take_picture()
                    ref = camera.get_picture('Segmentation')[:,:,1]
                    reference[name] = int((ref==self.object_actor_ids[name]).sum())
                    self.initial_reference_masks[name] = (ref==self.object_actor_ids[name]).copy()
            finally:
                for _,component,visibility in bodies:
                    component.visibility = visibility
                self.scene.update_render()
                self.cameras.update_picture()
                # Complete every restored render before a rejected initial
                # scene may be destroyed. take_picture alone is asynchronous;
                # destroying a scene with pending wrist frames can lose Vulkan.
                cameras=list(self.cameras.static_camera_list)+[self.cameras.left_camera,self.cameras.right_camera]
                for rendered_camera in cameras:
                    rendered_camera.get_picture('Color')
            result['isolated_pixels'] = reference
            result['visible_fraction'] = {k:counts[k]/max(1,reference[k]) for k in counts}
            result['initial_visibility_passed'] = bool(
                all(counts[k]>=400 and result['visible_fraction'][k]>=0.95 for k in counts)
                and result['robot_pixels']/result['image_pixels']<=self.initial_robot_fraction_limit)
            result['initial_robot_fraction_limit']=self.initial_robot_fraction_limit
        else:
            self.final_head_labels = labels
            self.final_wrist_labels = {arm:getattr(self.cameras,f'{arm}_camera').get_picture('Segmentation')[:,:,1].copy()
                                       for arm in ['left','right']}
            result['wrist_visible_pixels'] = {arm:{k:int((mask==actor_id).sum()) for k,actor_id in self.object_actor_ids.items()}
                                              for arm,mask in self.final_wrist_labels.items()}
        return result

    def head_framing(self):
        camera = self.cameras.get_config()['head_camera']
        k = np.asarray(camera['intrinsic_cv'])
        extrinsic = np.asarray(camera['extrinsic_cv'])[:3, :]
        result = {}
        for name, actor in self.objects.items():
            data = actor.config
            center = np.asarray(data['center'])
            half = np.asarray(data['extents'])/2
            corners = np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])
            local = (center+corners*half)*np.asarray(data['scale'])
            world = np.c_[local, np.ones(8)]@actor.get_pose().to_transformation_matrix().T
            xyz = world@extrinsic.T
            uvz = xyz@k.T
            uv = uvz[:,:2]/uvz[:,2:]
            low, high = uv.min(axis=0), uv.max(axis=0)
            result[name] = dict(min_uv=low.tolist(), max_uv=high.tolist(),
                                fully_in_frame=bool((xyz[:,2]>0).all() and (low >= 3).all()
                                                    and high[0] <= 316 and high[1] <= 236))
        return result

    def real_joints(self, arm):
        return np.asarray(getattr(self.robot, f'get_{arm}_arm_real_jointState')(), dtype=float)[:-1]

    def tcp(self, arm):
        return np.asarray(getattr(self.robot, f'get_{arm}_tcp_pose')()[:3], dtype=float)

    def load_actors(self):
        keys = self.spec['objects']
        bottle_plate_state = self.spec.get('scene_protocol') == 'bottle_plate_state_v1'
        if bottle_plate_state:
            positions = [self.spec['fixed_positions'][key] for key in ('A', 'B')]
        elif self.spec['group'] == '04_initial_state':
            x = np.random.uniform(-0.13, -0.04)
            front_y = np.random.uniform(-0.24, -0.20)
            positions = [[x, front_y], [x, front_y+np.random.uniform(0.205, 0.225)]]
        elif self.spec['group'] == '03_arm_choice':
            positions = [[np.random.uniform(-0.025, 0.025), np.random.uniform(-0.16, -0.08)]]
        elif len(keys) == 1:
            positions = [[np.random.uniform(-0.24, -0.15), np.random.uniform(-0.14, -0.06)]]
        elif len(keys) == 2:
            positions = [[np.random.uniform(-0.18, -0.11), np.random.uniform(-0.15, -0.04)],
                         [np.random.uniform(0.11, 0.18), np.random.uniform(-0.15, -0.04)]]
        else:
            positions = [[np.random.uniform(-0.16, -0.12), np.random.uniform(-0.07, -0.03)],
                         [np.random.uniform(0.12, 0.16), np.random.uniform(-0.07, -0.03)],
                         [np.random.uniform(-0.015, 0.015), np.random.uniform(-0.23, -0.20)]]
        assignment = np.random.permutation(len(keys)).tolist()
        if bottle_plate_state:
            assignment = [0 if self.spec['position_id'] == 'A' else 1]
        elif self.spec['group'] == '04_initial_state':
            assignment = [0, 1]
        self.assignment = {k: assignment[i] for i, k in enumerate(keys)}
        # Counterbalance discrete position permutations within each target label,
        # while each independent seed supplies continuous position variation.
        if 'position_permutation' in self.spec:
            assignment = self.spec['position_permutation']
            self.assignment = {k: assignment[i] for i, k in enumerate(keys)}
        self.plate = None
        self.initial_yaw_degrees = {}
        if bottle_plate_state and self.spec['initial_state'] == 'on_plate':
            xy = positions[assignment[0]]
            self.plate = create_actor(self, sapien.Pose([*xy, 0.741], [0.7071068, 0.7071068, 0, 0]),
                                      modelname='003_plate', model_id=0, is_static=True, convex=True)
            self.plate.actor.set_name('plate')
        elif self.spec.get('initial_state') in ('in_plate', 'outside_plate'):
            xy = positions[assignment[0]]
            plate_xy = xy if self.spec['initial_state'] == 'in_plate' else [xy[0]+0.29, xy[1]+0.16]
            self.plate = create_actor(self, sapien.Pose([*plate_xy, 0.741], [0.7071068, 0.7071068, 0, 0]),
                                      modelname='003_plate', model_id=0, is_static=True, convex=True)
            self.plate.actor.set_name('plate')
        for i, key in enumerate(keys):
            xy = positions[assignment[i]]
            if bottle_plate_state:
                z = 0.741 + (float(self.spec['plate_surface_offset_m'])
                             if self.spec['initial_state'] == 'on_plate' else 0.0)
                asset_key = self.spec.get('bottle_asset', 'neutral_bottle')
                if asset_key not in ('neutral_bottle', 'cola_bottle'):
                    raise ValueError(f'Unsupported bottle asset: {asset_key}')
                yaw_degrees = float(self.spec['yaw_degrees']) % 360
            else:
                z = 0.741 + (0.029 if self.spec.get('initial_state') == 'in_plate' else 0)
                asset_key = 'neutral_mug' if key in ('front_mug', 'back_mug') else key
                center = self.spec['yaw_centers_degrees'][key]
                yaw_degrees = float(center+np.random.uniform(-10,10)) % 360
            self.initial_yaw_degrees[key] = yaw_degrees
            yaw = np.deg2rad(yaw_degrees)
            rotation = sapien.Pose(q=[np.cos(yaw/2),0,0,np.sin(yaw/2)]) * sapien.Pose(q=[0.7071068,0.7071068,0,0])
            actor = create_actor(self, sapien.Pose([*xy, z], rotation.q),
                                 modelname=str(ASSETS/asset_key), model_id=0, convex=True)
            actor.actor.set_name(key)
            actor.set_mass(0.06 if key.endswith('mug') else 0.05)
            self.objects[key] = actor
            self.add_prohibit_area(actor, padding=0.07)

    def physical_contact_details(self):
        inverse = np.linalg.inv(self.target.get_pose().to_transformation_matrix())
        scale = np.asarray(self.target.config['scale'])
        rows = []
        for contact in self.scene.get_contacts():
            bodies = contact.bodies
            names = [b.entity.name for b in bodies]
            if self.target_key not in names:
                continue
            other = names[1] if names[0] == self.target_key else names[0]
            if other not in self.finger_names:
                continue
            for point in contact.points:
                impulse = float(np.linalg.norm(point.impulse))
                if impulse <= 1e-8:
                    continue
                local = (inverse @ np.r_[point.position,1])[:3]/scale
                handle = bool(abs(local[0]) <= 0.25 and 0.15 <= local[1] <= 1.15 and local[2] <= -0.40)
                rows.append(dict(finger=other, local_xyz=local.tolist(), world_xyz=point.position.tolist(),
                                 impulse_norm=impulse, on_handle=handle))
        return rows

    def grasp_metrics(self):
        pos = self.target.get_pose().p
        lift = float(pos[2]-self.initial_positions[self.target_key][2])
        # Asset origins sit at the bottom; TCP distance is measured to the grasp
        # contact points as well as origin and never mistaken for object center.
        contact_dist = min(float(np.linalg.norm(np.asarray(p[:3])-self.tcp(self.required_arm)))
                           for _, p in self.target.iter_contact_points())
        drift = max([float(np.linalg.norm(v.get_pose().p-self.initial_positions[k]))
                     for k, v in self.objects.items() if k != self.target_key] or [0.0])
        inactive_joint = float(np.max(np.abs(self.real_joints(self.inactive_arm)-self.initial_inactive_joints)))
        inactive_tcp = float(np.linalg.norm(self.tcp(self.inactive_arm)-self.initial_inactive_tcp))
        motion = float(np.max(np.abs(self.real_joints(self.required_arm)-self.initial_active_joints)))
        grip = float(getattr(self.robot, f'get_{self.required_arm}_gripper_val')())
        inactive_grip = float(getattr(self.robot, f'get_{self.inactive_arm}_gripper_val')())
        contacts = self.physical_contact_details()
        handle_fingers = {c['finger'] for c in contacts if c['on_handle']}
        wall_contacts = sum(not c['on_handle'] for c in contacts)
        handle_valid = not self.target_is_mug or (len(handle_fingers) == 2 and wall_contacts == 0)
        return dict(target_lift_m=lift, target_grasp_contact_to_tcp_m=contact_dist,
                    handle_finger_contact_count=len(handle_fingers), cup_wall_contact_count=wall_contacts if self.target_is_mug else 0,
                    handle_grasp_valid=bool(handle_valid), active_finger_contact_count=len({c['finger'] for c in contacts}),
                    distractor_max_displacement_m=drift, inactive_joint_max_deviation_rad=inactive_joint,
                    inactive_tcp_displacement_m=inactive_tcp, active_joint_max_deviation_rad=motion,
                    gripper_command_normalized=grip, inactive_gripper_command_normalized=inactive_grip,
                    physical_success=bool(lift >= 0.09 and contact_dist <= 0.085 and drift <= 0.015
                                          and inactive_joint <= 0.01 and inactive_tcp <= 0.005
                                          and motion > 0.1 and grip < 0.8 and inactive_grip > 0.95 and handle_valid
                                          and len({c['finger'] for c in contacts}) == 2))

    def _take_picture(self):
        if not self.save_data:
            return
        super()._take_picture()
        labels = self.head_camera().get_picture('Segmentation')[:,:,1].copy()
        self.head_segmentation_frames.append(labels.astype(np.uint16))
        self.frame_states.append(dict(
            object_origin_xyz=[v.get_pose().p.tolist() for v in self.objects.values()],
            object_pose_wxyz=[v.get_pose().p.tolist()+v.get_pose().q.tolist() for v in self.objects.values()],
            head_visible_pixels=[int((labels==actor_id).sum()) for actor_id in self.object_actor_ids.values()],
            left_real_arm_joint_positions=self.real_joints('left').tolist(),
            right_real_arm_joint_positions=self.real_joints('right').tolist(), **self.grasp_metrics()))

    def play_once(self):
        if not all(v['fully_in_frame'] for v in self.initial_head_framing.values()) or not self.initial_visibility['initial_visibility_passed']:
            self.plan_success = False
            return self.info
        contact_id=self.explicit_bottle_contact if not self.target_is_mug else None
        if not self.target_is_mug and self.bottle_contact_cycle:
            variant=(self.scene_seed//1000)%9
            contact_id=variant-1 if variant else None
        self.selected_bottle_contact=contact_id
        self.move(self.grasp_actor(self.target, self.arm_tag, pre_grasp_dis=0.08,contact_point_id=contact_id))
        self.grasp_snapshot = dict(tcp_pose=getattr(self.robot, f'get_{self.required_arm}_tcp_pose')(),
                                   object_pose=self.target.get_pose().to_transformation_matrix().tolist(),
                                   contacts=self.physical_contact_details(), metrics=self.grasp_metrics())
        self.motion_stages.append(dict(stage='grasp', plan_success=bool(self.plan_success)))
        self.move(self.move_by_displacement(self.arm_tag, z=0.12))
        self.motion_stages.append(dict(stage='lift', plan_success=bool(self.plan_success)))
        self.held_steps = 0
        self.hold_trace = []
        for step in range(self.HOLD_STEPS):
            self.scene.step()
            metrics = self.grasp_metrics()
            self.held_steps = self.held_steps+1 if metrics['physical_success'] else 0
            self.hold_trace.append(dict(hold_step=step+1, **metrics, finger_contacts=self.physical_contact_details()))
            if self.save_data and (step+1) % self.save_freq == 0:
                self._take_picture()
        self.final_visibility = self.measure_head_visibility()
        self.info['custom_scene'] = self.scene_metadata()
        return self.info

    def check_success(self):
        closure = self.grasp_snapshot and self.grasp_snapshot['metrics']
        visible = self.final_visibility and all(self.final_visibility['visible_pixels'][k]>=max(80,0.2*self.initial_visibility['visible_pixels'][k]) for k in self.objects)
        wrist_visible = self.final_visibility and self.final_visibility['wrist_visible_pixels'][self.required_arm][self.target_key]>=200
        trajectory_visible = all(all(row['head_visible_pixels'][i]>=max(80,0.2*self.initial_visibility['visible_pixels'][k])
                                     for i,k in enumerate(self.objects)) for row in self.frame_states)
        state_valid = True
        if self.spec.get('scene_protocol') == 'bottle_plate_state_v1':
            expected_xy = np.asarray(self.spec['fixed_positions'][self.spec['position_id']])
            support_name = 'plate' if self.spec['plate_present'] else 'table'
            state_valid = bool(
                np.linalg.norm(self.initial_positions[self.target_key][:2]-expected_xy) <= 0.001
                and (self.plate is not None) == self.spec['plate_present']
                and any(support_name in row['actors'] and row['points'] for row in self.initial_support_contacts)
                and all(row['fully_in_frame'] for row in self.head_framing().values()))
        return bool(self.plan_success and self.held_steps >= self.HOLD_STEPS and self.grasp_metrics()['physical_success']
                    and closure and closure['handle_grasp_valid'] and closure['active_finger_contact_count'] == 2
                    and visible and trajectory_visible and wrist_visible and state_valid)

    def scene_metadata(self):
        return dict(episode_spec=self.spec, seed=self.scene_seed, required_arm=self.required_arm,
                    inactive_arm=self.inactive_arm, target_object=self.target_key,
                    tabletop_task_objects=list(self.objects), assignment=self.assignment,
                    initial_positions={k: v.tolist() for k, v in self.initial_positions.items()},
                    initial_poses=self.initial_poses, initial_yaw_degrees=self.initial_yaw_degrees,
                    target_is_mug=self.target_is_mug, grasp_requirement='handle_only' if self.target_is_mug else 'capped_bottle_body',
                    selected_bottle_contact=getattr(self,'selected_bottle_contact',None),
                    active_finger_names=sorted(self.finger_names), final_finger_contacts=self.physical_contact_details(),
                    final_positions={k: v.get_pose().p.tolist() for k, v in self.objects.items()},
                    plate_present=self.plate is not None,
                    plate_position=self.plate.get_pose().p.tolist() if self.plate else None,
                    condition_id=self.spec.get('condition_id'), position_id=self.spec.get('position_id'),
                    initial_support_contacts=self.initial_support_contacts,
                    final_head_framing=self.head_framing(),
                    initial_active_joints=self.initial_active_joints.tolist(),
                    initial_inactive_joints=self.initial_inactive_joints.tolist(),
                    initial_inactive_tcp=self.initial_inactive_tcp.tolist(),
                    motion_stages=self.motion_stages, plan_success=bool(self.plan_success),
                    grasp_snapshot=self.grasp_snapshot,
                    initial_head_framing=self.initial_head_framing,
                    camera_calibration=self.actual_custom_camera_calibration,
                    scene_actor_names=self.scene_actor_names, object_actor_ids=self.object_actor_ids,
                    robot_actor_ids=self.robot_actor_ids, initial_visibility=self.initial_visibility,
                    final_visibility=self.final_visibility,
                    hold_physics_steps=self.held_steps, metrics=self.grasp_metrics())
