"""Place the physical base center of every object at the same rack center."""
from pathlib import Path
import json
import numpy as np
import trimesh
import transforms3d as t3d
from envs.utils import ArmTag
from custom_tasks.task1_held_cup_bowl_plate_rack.collection_task import CollectionTask
from custom_tasks.task1_held_cup_bowl_plate_rack.task import UPRIGHT


class CenteredCollectionTask(CollectionTask):
    def load_actors(self):
        super().load_actors()
        rack = self.geometry['rack']
        self.central_xy = self.supports['rack'].get_pose().p[:2] + (np.asarray(rack['min'])[:2]+np.asarray(rack['max'])[:2])/2
        self.base_centers = {}
        upright = t3d.quaternions.quat2mat(UPRIGHT)
        for kind in self.pair:
            directory = Path(self.scene_config['asset_root'])/kind
            data = json.loads((directory/'model_data.json').read_text())
            mesh = trimesh.load(directory/'visual.glb', force='mesh', process=False)
            vertices = mesh.vertices*np.asarray(data['scale'])
            height = (vertices@upright.T)[:,2]
            # A 5mm bottom band excludes the Cup handle. Full-mesh bounding-box
            # centers would place the asymmetric handle, rather than the body,
            # at the center of the rack.
            base = vertices[height < height.min()+.005]
            assert len(base)>20, (kind,len(base))
            self.base_centers[kind] = (base.min(0)+base.max(0))/2

    def base_center(self, kind):
        transform = self.objects[kind].get_pose().to_transformation_matrix()
        return transform[:3,3]+transform[:3,:3]@self.base_centers[kind]

    def placement_choices(self, center_xy):
        current = self.objects[self.target].get_pose().to_transformation_matrix()
        desired = self.geometry[self.target]['rotation']
        ee = np.asarray(self.get_arm_pose(self.execution_arm))
        release = self.scene_config.get('placement_clearance_by_type',{}).get(self.target,self.scene_config['placement_clearance'])
        height = self.rack_top-self.geometry[self.target]['min'][2]+release
        clearance = self.scene_config.get('above_clearance_by_type',{}).get(self.target,self.scene_config['above_clearance'])
        planner = getattr(self.robot,self.execution_arm+'_plan_multi_path')
        choices, diagnostics = [], []
        yaw_degrees = self.scene_config.get('placement_yaws_by_type',{}).get(self.target,[0,45,-45,90,-90,180,135,-135])
        for yaw in np.deg2rad(yaw_degrees):
            desired_rotation = t3d.euler.euler2mat(0,0,yaw)@desired
            correction = desired_rotation@current[:3,:3].T
            q = t3d.quaternions.mat2quat(correction@t3d.quaternions.quat2mat(ee[3:]))
            center_offset = desired_rotation@self.base_centers[self.target]
            goal = np.array([*(np.asarray(center_xy)-center_offset[:2]),height])
            approach_offset = self.scene_config.get('above_offset_by_type',{}).get(self.target,[0,0,clearance])
            high = goal+approach_offset
            offset = correction@(current[:3,3]-ee[:3])
            poses = [(high-offset).tolist()+q.tolist(),(goal-offset).tolist()+q.tolist()]
            paths = planner(poses+[ee.tolist()]*8)
            diagnostics.append(dict(yaw_degrees=float(np.rad2deg(yaw)), statuses=np.asarray(paths['status'][:2]).tolist()))
            if any(paths['status'][i]!='Success' for i in (0,1)):
                continue
            travel = [np.abs(np.diff(np.asarray(paths['position'][i]),axis=0)).sum(0) for i in (0,1)]
            if any(t.max()>np.pi for t in travel):
                continue
            choices.append((float(sum(t.sum() for t in travel)+2*abs(yaw)),q,offset,yaw,goal,high))
        return choices, diagnostics

    def play_once(self):
        arm = ArmTag(self.execution_arm)
        self.placement_xy = self.central_xy.copy()
        if self.scene_config.get('center_scan_xy'):
            self.center_scan_results = []
            for center in self.scene_config['center_scan_xy']:
                choices, diagnostic = self.placement_choices(center)
                record = dict(center_xy=center, legal_choices=len(choices), diagnostic=diagnostic)
                self.center_scan_results.append(record)
                print('CENTER_SCAN '+json.dumps(record),flush=True)
            raise RuntimeError('Diagnostic workspace scan finished; no expert episode was generated')
        choices, diagnostics = self.placement_choices(self.central_xy)
        if not choices:
            raise RuntimeError('No legal direct placement at the common rack center: '+json.dumps(diagnostics))
        _,q,offset,yaw,goal,high = min(choices,key=lambda c:c[0])
        self.placement = dict(object_goal=goal.tolist(), rack_center_xy=self.central_xy.tolist(),
                              base_center_local=self.base_centers[self.target].tolist(),
                              ee_high=(high-offset).tolist()+q.tolist(),ee_low=(goal-offset).tolist()+q.tolist(),
                              yaw_offset=yaw,centering_tolerance_m=self.scene_config['centering_tolerance_m'])
        self.move(self.move_to_pose(arm,self.placement['ee_high']))
        self.debug('above_rack')
        self.move(self.move_to_pose(arm,self.placement['ee_low']))
        for _ in range(self.scene_config.get('placement_hold_steps',0)):
            self.scene.step()
        self.debug('lowered')
        self.move(self.open_gripper(arm))
        self.move(self.move_to_pose(arm,self.placement['ee_high']))
        for _ in range(self.scene_config['settle_steps']):
            self.scene.step()
        self.debug('final')
        if not self.plan_success:
            raise RuntimeError('Centered placement planning failed')
        return self.outcome()

    def record_events(self):
        obj = self.objects[self.target]
        position = obj.get_pose().p
        other = next(k for k in self.pair if k!=self.target)
        inactive = np.linalg.norm(self.objects[other].get_pose().p-self.handoff['objects'][other]['position'])
        self.max_inactive_displacement = max(self.max_inactive_displacement,float(inactive))
        side = 'right' if self.execution_arm=='left' else 'left'
        inactive_ee = np.linalg.norm(np.array(self.get_arm_pose(side)[:3])-self.handoff[side+'_ee'][:3])
        self.max_inactive_ee_displacement = max(self.max_inactive_ee_displacement,float(inactive_ee))
        self.support_contact = bool(self.check_actors_contact(self.target,'rack'))
        self.xy_error = float(np.linalg.norm(self.base_center(self.target)[:2]-self.central_xy))
        self.upright = float(obj.get_pose().to_transformation_matrix()[2,1])
        opened = self.is_left_gripper_open() if self.execution_arm=='left' else self.is_right_gripper_open()
        good = opened and self.support_contact and self.xy_error<self.scene_config['centering_tolerance_m'] and self.upright>.94 and np.linalg.norm(position-self.previous_position)<.0002
        self.stable_count = self.stable_count+1 if good else 0
        self.previous_position = position.copy()

    def outcome(self):
        result = super().outcome()
        result.update(rack_center_xy=self.central_xy.tolist(),
                      object_base_center=self.base_center(self.target).tolist(),
                      centering_tolerance_m=self.scene_config['centering_tolerance_m'],
                      placement_reference='common_rack_center_and_object_base_center')
        return result
