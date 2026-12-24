"""Pick one of a cola bottle and a plate from two fixed, swappable positions."""
import copy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t3d

from .pick_mug_benchmark_visible import ASSETS, pick_mug_benchmark_visible
from ._base_task import Base_Task
from .utils import ArmTag, create_actor



@lru_cache(maxsize=1)
def plate_visual_vertices():
    import trimesh
    path = Path(__file__).resolve().parents[1] / 'assets/objects/003_plate/visual/base0.glb'
    return np.asarray(trimesh.load(str(path), force='mesh').vertices) * .025


class pick_cola_or_plate_choice_v1(pick_mug_benchmark_visible):
    BOTTLE_GRASP_VERSION = 'native_side_body_reference_task4_v2'
    ROBOT_BASE_Y = -0.80
    CAMERA_VERSION = 'reference_front_fov56_v3'
    FIXED_XY = {"A": [-0.15, -0.15], "B": [0.15, -0.15]}
    UPRIGHT = [0.5, 0.5, 0.5, 0.5]
    BOTTLE_UPRIGHT = [0.70710678, 0.70710678, 0.0, 0.0]
    MIN_BOTTLE_VISIBLE_PIXELS = 200
    MIN_PLATE_VISIBLE_PIXELS = 400

    def setup_demo(self, **kwargs):
        kwargs = copy.deepcopy(kwargs)
        for camera in kwargs["left_embodiment_config"].get("static_camera_list", []):
            if camera["name"] == "head_camera":
                camera.update(position=[0.0, -0.65, 1.05],
                             forward=[0.0, 0.9333456062030595, -0.3589790793088691],
                             left=[-1.0, 0.0, 0.0])
        self.spec = kwargs["episode_spec"]
        self.scene_seed = int(kwargs["seed"])
        self.bottle_contact_cycle = bool(kwargs.get("bottle_contact_cycle", False))
        self.explicit_bottle_contact = kwargs.get("explicit_bottle_contact")
        self.initial_robot_fraction_limit = float(kwargs.get("initial_robot_fraction_limit", 0.15))
        self.actual_custom_camera_calibration = kwargs.get("custom_camera_calibration", {})
        self.objects = {}
        self.plate = None
        self.frame_states = []
        self.head_segmentation_frames = []
        self.motion_stages = []
        self.grasp_snapshot = None
        Base_Task._init_task_env_(self, **kwargs)
        if "head_fovy_degrees" in self.actual_custom_camera_calibration:
            self.head_camera().set_fovy(
                np.deg2rad(self.actual_custom_camera_calibration["head_fovy_degrees"]), True)
        for _ in range(300):
            self.scene.step()
        self.target_key = self.spec["target"]
        self.target = self.objects[self.target_key]
        # The reference dataset uses the left arm for bottles at both positions.
        # Task 2 balances target labels, and has no left/right arm requirement.
        self.required_arm = self.spec.get("required_arm") or (
            "left" if self.target_key == 'cola_bottle' or self.target.get_pose().p[0] < 0 else "right")
        self.inactive_arm = "right" if self.required_arm == "left" else "left"
        self.arm_tag = ArmTag(self.required_arm)
        self.target_is_mug = False
        self.plate_gripper_drive_settings = None
        if self.target_key == "plate":
            self.plate_gripper_drive_settings = {
                "stiffness": float(kwargs.get("plate_gripper_stiffness", 5000)),
                "damping": float(kwargs.get("plate_gripper_damping", 450)),
                "force_limit": float(kwargs.get("plate_gripper_force_limit", 250)),
            }
            for joint, _, _ in getattr(self.robot, f"{self.required_arm}_gripper"):
                joint.set_drive_property(**self.plate_gripper_drive_settings)
        self.finger_names = {joint.child_link.get_name() for joint, _, _ in
                             getattr(self.robot, f"{self.required_arm}_gripper")}
        self.initial_positions = {k: a.get_pose().p.copy() for k, a in self.objects.items()}
        self.initial_poses = {k: a.get_pose().to_transformation_matrix().tolist()
                              for k, a in self.objects.items()}
        self.initial_slot_centers = {k: self.slot_center(k).tolist() for k in self.objects}
        self.fixed_slot_error_m = max(float(np.linalg.norm(
            np.asarray(self.initial_slot_centers[k])[:2]-self.FIXED_XY[self.spec['position_ids'][k]]))
            for k in self.objects)
        if self.fixed_slot_error_m>.003:
            raise RuntimeError(f'Task2 initial slot drift: {self.fixed_slot_error_m}')
        self.initial_active_joints = self.real_joints(self.required_arm)
        self.initial_inactive_joints = self.real_joints(self.inactive_arm)
        self.initial_inactive_tcp = self.tcp(self.inactive_arm)
        self.held_steps = 0
        self.hold_trace = []
        self.initial_yaw_degrees = {"cola_bottle": 0.0, "plate": 0.0}
        self.initial_head_framing = self.head_framing()
        self.scene_actor_names = [a.get_name() for a in self.scene.get_all_actors()]
        expected = set(self.objects) | {"ground", "wall", "table"}
        assert set(self.scene_actor_names) == expected, self.scene_actor_names
        self.object_actor_ids = {k: int(a.actor.per_scene_id) for k, a in self.objects.items()}
        self.robot_actor_ids = sorted({int(getattr(link, "entity", link).per_scene_id)
                                       for arm in ["left", "right"]
                                       for link in getattr(self.robot, f"{arm}_entity").get_links()})
        self.initial_support_contacts = []
        for contact in self.scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            if "plate" in names:
                self.initial_support_contacts.append({
                    "actors": names,
                    "points": [{"position": p.position.tolist(),
                                "separation": float(p.separation)} for p in contact.points],
                })
        self.initial_visibility = self.measure_head_visibility(isolated=True)
        self.final_visibility = None
        return self.info

    def measure_head_visibility(self, isolated=False):
        result = super().measure_head_visibility(isolated=isolated)
        if isolated:
            pixels = result["visible_pixels"]
            fractions = result["visible_fraction"]
            robot_fraction = result["robot_pixels"] / max(1, result["image_pixels"])
            result["initial_visibility_passed"] = bool(
                pixels["cola_bottle"] >= self.MIN_BOTTLE_VISIBLE_PIXELS
                and pixels["plate"] >= self.MIN_PLATE_VISIBLE_PIXELS
                and all(fractions[name] >= 0.95 for name in fractions)
                and robot_fraction <= self.initial_robot_fraction_limit)
            result["object_pixel_limits"] = {
                "cola_bottle": self.MIN_BOTTLE_VISIBLE_PIXELS,
                "plate": self.MIN_PLATE_VISIBLE_PIXELS,
            }
        return result

    def check_success(self):
        success = super().check_success()
        if self.target_key == 'cola_bottle':
            quality = self.bottle_action_quality()
            recorded_quality = [s for s in self.frame_states if 'bottle_tilt_degrees' in s]
            success = bool(success and quality['bottle_tilt_degrees'] <= 10
                and quality['gripper_approach_abs_z'] <= .35 and quality['bottle_body_contact']
                and all(s['bottle_tilt_degrees'] <= 10 for s in recorded_quality))
        final_framing = self.head_framing()
        self.info.setdefault("custom_scene", {})["final_head_framing"] = final_framing
        return bool(success and all(row["fully_in_frame"] for row in final_framing.values()))

    def head_framing(self):
        result = super().head_framing()
        if 'plate' not in self.objects:
            return result
        camera = self.cameras.get_config()['head_camera']
        local = plate_visual_vertices()
        world = np.c_[local, np.ones(len(local))] @ self.objects['plate'].get_pose().to_transformation_matrix().T
        xyz = world @ np.asarray(camera['extrinsic_cv'])[:3, :].T
        uvz = xyz @ np.asarray(camera['intrinsic_cv']).T
        uv = uvz[:, :2] / uvz[:, 2:]
        low, high = uv.min(axis=0), uv.max(axis=0)
        result['plate'] = dict(min_uv=low.tolist(), max_uv=high.tolist(),
            fully_in_frame=bool((xyz[:, 2] > 0).all() and (low >= 3).all()
                                and high[0] <= 316 and high[1] <= 236))
        return result

    def load_actors(self):
        spec=self.spec
        assert spec['scene_protocol']=='cola_plate_choice_v1'
        assert set(spec['position_ids'])=={'cola_bottle','plate'}
        assert set(spec['position_ids'].values())=={'A','B'}
        assert spec['bottle_initial_state']=='upright_on_table'
        assert spec['plate_initial_state']=='flat_on_table'
        self.assignment={k:0 if slot=='A' else 1 for k,slot in spec['position_ids'].items()}
        for name in ['cola_bottle','plate']:
            xy=self.FIXED_XY[spec['position_ids'][name]]
            if name=='cola_bottle':
                actor=create_actor(self,sapien.Pose([*xy,.741],self.BOTTLE_UPRIGHT),
                    modelname=str(ASSETS/'cola_bottle'),model_id=0,convex=True)
                actor.set_mass(.05)
            else:
                actor=create_actor(self,sapien.Pose([*xy,.741],self.UPRIGHT),
                    modelname='003_plate',model_id=0,convex=True)
                actor.set_mass(.08)
                actor.config=copy.deepcopy(actor.config)
                contacts=[]
                for z in [4.12,-4.12]:
                    contact=np.eye(4);contact[:3,3]=[0,1.58,z]
                    contacts.append(contact.tolist())
                actor.config['contact_points_pose']=contacts
            actor.set_name(name)
            self.objects[name]=actor
            self.add_prohibit_area(actor,padding=.04)

    def choose_grasp_pose(self, actor, arm_tag, pre_dis=0.1, target_dis=0,
                          contact_point_id=None):
        if actor.get_name() == 'plate':
            point=actor.get_contact_point(0 if contact_point_id is None else int(contact_point_id),'matrix')
            tool=point @ np.asarray([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1]])
            quat=t3d.quaternions.mat2quat(tool[:3,:3]).tolist()
            pre=tool[:3,3]+tool[:3,:3] @ np.asarray([-.12-pre_dis,0,0])
            grasp=tool[:3,3]+tool[:3,:3] @ np.asarray([-.12-target_dis,0,0])
            return pre.tolist()+quat,grasp.tolist()+quat
        # Exactly the native asset contact/TCP conversion used by Task 4.
        # It chooses a side grasp around the body, including the robot's TCP bias.
        return Base_Task.choose_grasp_pose(self, actor, arm_tag,
            pre_dis=pre_dis, target_dis=target_dis, contact_point_id=contact_point_id)

    def bottle_action_quality(self):
        if self.target_key != 'cola_bottle':
            return {}
        pose = self.target.get_pose().to_transformation_matrix()
        tilt = float(np.degrees(np.arccos(np.clip(pose[2, 1], -1.0, 1.0))))
        horizontal = float(np.linalg.norm(pose[:2, 3] - self.initial_positions['cola_bottle'][:2]))
        tcp_q = getattr(self.robot, f'get_{self.required_arm}_tcp_pose')()[3:]
        approach_abs_z = abs(float(t3d.quaternions.quat2mat(tcp_q)[2, 0]))
        contacts = self.physical_contact_details()
        heights = [float(c['local_xyz'][1] * self.target.config['scale'][1]) for c in contacts]
        return dict(bottle_tilt_degrees=tilt, bottle_horizontal_displacement_m=horizontal,
            gripper_approach_abs_z=approach_abs_z,
            bottle_body_contact=bool(heights and min(heights) >= .05 and max(heights) <= .12),
            bottle_contact_height_range_m=[min(heights), max(heights)] if heights else [])

    def grasp_metrics(self):
        result = super().grasp_metrics()
        result.update(self.bottle_action_quality())
        return result

    def slot_center(self,name):
        return self.objects[name].get_pose().p.copy()

    def play_once(self):
        if (not all(v["fully_in_frame"] for v in self.initial_head_framing.values())
                or not self.initial_visibility["initial_visibility_passed"]):
            self.plan_success = False
            return self.info
        if self.target_key == "plate":
            contact_id = 1 if self.required_arm=='left' else 0
        else:
            contact_id = self.explicit_bottle_contact
            if self.bottle_contact_cycle:
                variant = (self.scene_seed // 1000) % 9
                contact_id = variant - 1 if variant else None
        self.selected_bottle_contact = contact_id
        grasp_actions = self.grasp_actor(self.target, self.arm_tag, pre_grasp_dis=0.08,
                                         contact_point_id=contact_id)
        if not self.plan_success or not grasp_actions or grasp_actions[0] is None:
            return self.info
        self.move(grasp_actions)
        if not self.plan_success:
            return self.info
        self.grasp_snapshot = dict(tcp_pose=getattr(self.robot, f"get_{self.required_arm}_tcp_pose")(),
                                   object_pose=self.target.get_pose().to_transformation_matrix().tolist(),
                                   contacts=self.physical_contact_details(), metrics=self.grasp_metrics())
        self.motion_stages.append({"stage": "grasp", "plan_success": bool(self.plan_success)})
        if self.target_key == 'cola_bottle':
            quality = self.bottle_action_quality()
            if (quality['bottle_tilt_degrees'] > 10
                    or quality['bottle_horizontal_displacement_m'] > .01
                    or quality['gripper_approach_abs_z'] > .35
                    or not quality['bottle_body_contact']):
                self.plan_success = False
                return self.info
        # A rim grasp tilts the flat plate, so its centre rises less than the TCP.
        # Lift farther while keeping the physical success threshold unchanged.
        lift_distance = 0.16 if self.target_key == "plate" else 0.12
        self.move(self.move_by_displacement(self.arm_tag, z=lift_distance))
        self.motion_stages.append({"stage": "lift", "plan_success": bool(self.plan_success)})
        self.held_steps = 0
        self.hold_trace = []
        for step in range(self.HOLD_STEPS):
            self.scene.step()
            metrics = self.grasp_metrics()
            self.held_steps = self.held_steps + 1 if metrics["physical_success"] else 0
            self.hold_trace.append({"hold_step": step + 1, **metrics,
                                    "finger_contacts": self.physical_contact_details()})
            if self.save_data and (step + 1) % self.save_freq == 0:
                self._take_picture()
        self.final_visibility = self.measure_head_visibility()
        self.info["custom_scene"] = self.scene_metadata()
        return self.info

    def scene_metadata(self):
        result = super().scene_metadata()
        result.update(
            scene_protocol="cola_plate_choice_v1",
            fixed_positions=self.FIXED_XY,
            initial_slot_centers=self.initial_slot_centers,
            fixed_slot_error_m=self.fixed_slot_error_m,
            bottle_initial_state='upright_on_table',
            plate_initial_state='flat_on_table',
            bottle_slot_anchor='actor_origin_xy',
            bottle_initial_axis_abs_z=abs(float(np.asarray(self.initial_poses['cola_bottle'])[2,1])),
            position_ids=self.spec["position_ids"],
            target=self.target_key,
            instruction=self.spec["instruction_zh"],
            assets={"cola_bottle": "custom_scenes/mug_benchmark_handle_visible_v3_50/assets/cola_bottle/base0",
                    "plate": "003_plate/base0"},
            plate_pose='flat on table; no rack',
            bottle_grasp_version=self.BOTTLE_GRASP_VERSION,
            robot_base_y_m=self.ROBOT_BASE_Y,
            camera_version=self.CAMERA_VERSION,
            plate_initial_up_cosine=float(np.asarray(self.initial_poses['plate'])[2,1]),
            initial_plate_table_contact=any('table' in row['actors'] and any(
                p['separation']<=.002 for p in row['points']) for row in self.initial_support_contacts),
            grasp_requirement='plate_rim' if self.target_key=='plate' else 'capped_bottle_body',
            plate_present=True,
            plate_position=self.objects['plate'].get_pose().p.tolist(),
        )
        return result
