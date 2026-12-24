"""Enforce the local-side arm for both bottle and plate without changing scene geometry."""
import numpy as np
import transforms3d as t3d
from envs.utils import ArmTag
from pathlib import Path
import json
from envs.pick_cola_or_plate_choice_v1 import pick_cola_or_plate_choice_v1

class NearestArmTask(pick_cola_or_plate_choice_v1):
    def setup_demo(self,**kwargs):
        spec=kwargs['episode_spec'];slot=spec['position_ids'][spec['target']]
        expected='left' if self.FIXED_XY[slot][0]<0 else 'right'
        assert spec['required_arm']==expected
        result=super().setup_demo(**kwargs)
        assert self.required_arm==expected
        assert ('left' if self.target.get_pose().p[0]<0 else 'right')==expected
        self.set_instruction(spec['instruction_en'])
        return result
    def grasp_actor(self,actor,arm_tag,pre_grasp_dis=.1,grasp_dis=0,gripper_pos=0.,contact_point_id=None):
        if actor.get_name()!='cola_bottle' or self.required_arm!='right':
            return super().grasp_actor(actor,arm_tag,pre_grasp_dis,grasp_dis,gripper_pos,contact_point_id)
        # Mirror the measured successful left-hand body grasp about the bilateral midline.
        # Execute real unconstrained pregrasp/approach paths; no object pose edits or attachment.
        record=json.loads((Path(__file__).resolve().parent/'pilot_front/episodes/episode_0000000.json').read_text())
        left=record['scene']['grasp_snapshot']
        tcp=np.asarray(left['tcp_pose'],dtype=float)
        initial=np.asarray(record['scene']['initial_positions']['cola_bottle'])
        reflect=np.diag([-1.,1.,1.])
        rotation=reflect @ t3d.quaternions.quat2mat(tcp[3:]) @ np.diag([1.,-1.,1.])
        center=self.target.get_pose().p + reflect @ (tcp[:3]-initial)
        rotations=[rotation,rotation@np.diag([1.,-1.,-1.])]
        for yaw in [np.pi/2,np.pi/4,3*np.pi/4,0.,np.pi]:
            for downward in [.10,0.,.20]:
                approach=np.array([np.cos(yaw),np.sin(yaw),-downward]);approach/=np.linalg.norm(approach)
                jaw=np.array([-np.sin(yaw),np.cos(yaw),0.])
                rot=np.column_stack([approach,jaw,np.cross(approach,jaw)])
                rotations.extend([rot,rot@np.diag([1.,-1.,-1.])])
        trial=int((self.scene_seed-self.spec['seed_base'])//10000)
        planner=self.robot.right_plan_path
        eligible=[]
        for number,rot in enumerate(rotations):
            quaternion=t3d.quaternions.mat2quat(rot).tolist()
            ee=center-.12*rot[:,0];pre=ee-pre_grasp_dis*rot[:,0]
            if not self.need_plan:
                continue
            before=planner(pre.tolist()+quaternion)
            pre_status=before.get('status');grasp_status=None
            if pre_status=='Success':
                now=self.robot.right_entity.get_qpos().copy()
                active=self.robot.right_entity.get_active_joints()
                for j,val in zip(self.robot.right_arm_joints,before['position'][-1]):now[active.index(j)]=val
                after=planner(ee.tolist()+quaternion,last_qpos=now)
                grasp_status=after.get('status')
            print('RIGHT_GRASP_OPTION',number,pre_status,grasp_status,flush=True)
            if pre_status=='Success' and grasp_status=='Success':
                eligible.append((number,pre.tolist()+quaternion,ee.tolist()+quaternion))
                if len(eligible)>trial:break
        if self.need_plan:
            if not eligible:
                self.plan_success=False
                return None,[]
            number,pre_pose,grasp_pose=eligible[min(trial,len(eligible)-1)]
            self.right_body_grasp=dict(method='checked_side_body_grasp_v2',candidate=number,
                desired_tcp_center=center.tolist(),pregrasp=pre_pose,grasp_pose=grasp_pose)
            print('RIGHT_GRASP_SELECTED',self.right_body_grasp,flush=True)
        else:
            pre_pose=grasp_pose=[0.,0.,0.,1.,0.,0.,0.]
            self.right_body_grasp=dict(method='replay_checked_side_body_grasp_v2')
        return self.move_to_pose(arm_tag,pre_pose)[0], [
            *self.move_to_pose(arm_tag,pre_pose)[1],
            *self.move_to_pose(arm_tag,grasp_pose)[1],
            *self.close_gripper(arm_tag,pos=gripper_pos)[1]]

    def scene_metadata(self):
        row=super().scene_metadata()
        row.update(arm_assignment_rule='target_x_negative_left_positive_right',
            target_slot=self.spec['position_ids'][self.target_key],
            nearest_arm_expected='left' if self.initial_positions[self.target_key][0]<0 else 'right',
            instruction_en=self.spec['instruction_en'],prompt=self.spec['instruction_en'],prompt_language='en',
            right_body_grasp=getattr(self,'right_body_grasp',None))
        return row
    def check_success(self):
        expected='left' if self.target.get_pose().p[0]<0 else 'right'
        return bool(super().check_success() and self.required_arm==expected)
