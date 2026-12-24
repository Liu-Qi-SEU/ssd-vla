"""Endpoint IK diagnostics only; no placement trajectory/action is generated."""
from itertools import product
import numpy as np
import sapien.core as sapien
import transforms3d as t3d


def verify_reachability(task):
    import torch
    from curobo.types.math import Pose
    assert not task.robot.communication_flag, 'Endpoint diagnostic requires in-process native planner'
    arm = task.execution_arm
    planner = getattr(task.robot, arm + '_planner')
    tcp = sapien.Pose(task.get_arm_pose(arm)[:3], task.get_arm_pose(arm)[3:]).to_transformation_matrix()
    obj = task.objects['plate'].get_pose().to_transformation_matrix()
    tcp_to_plate = np.linalg.inv(tcp) @ obj
    plate_q = task.table_initial['objects']['plate']['quaternion']
    plate_rotation = t3d.quaternions.quat2mat(plate_q)
    from custom_tasks.task6_held_plate_object_generalization.task import geometry
    low = float((geometry('plate')[1] @ plate_rotation.T)[:, 2].min())
    rows = {}
    for side in ['rack']:
        sign = -1 if arm == 'left' else 1
        center = task.rack_final_pose
        height = center[2] + task.rack_geometry['upper_support_height']
        attempts = []
        for y_offset, yaw, abs_x in product((0.,-.06,-.10,-.12), (0.,np.pi/2,-np.pi/2,np.pi), (.23,.18,.28,.13,.33)):
            plate = np.eye(4)
            plate[:3, :3] = t3d.euler.euler2mat(0.,0.,yaw) @ plate_rotation
            plate[:3, 3] = [sign * abs_x, center[1]+y_offset, height - low + .002]
            goal_tcp = plate @ np.linalg.inv(tcp_to_plate)
            world = sapien.Pose(goal_tcp[:3, 3], t3d.quaternions.mat2quat(goal_tcp[:3, :3]))
            end = task.robot._trans_from_gripper_to_endlink(np.r_[world.p, world.q], arm_tag=arm)
            base = np.r_[planner.robot_origion_pose.p, planner.robot_origion_pose.q]
            pos, quat = planner._trans_from_world_to_base(base, np.r_[end.p, end.q])
            target = t3d.affines.compose(pos, t3d.quaternions.quat2mat(quat), [1, 1, 1])
            bias = t3d.affines.compose(planner.frame_bias, np.eye(3), [1, 1, 1])
            rotate = np.eye(4)
            rotate[:3, :3] = t3d.axangles.axangle2mat([0, 0, 1], -.02 if arm == 'left' else -.01)
            converted = rotate @ bias @ target
            pose = Pose.from_list(np.r_[converted[:3, 3], t3d.quaternions.mat2quat(converted[:3, :3])].tolist())
            result = planner.motion_gen.ik_solver.solve_single(pose)
            success = bool(result.success.any().item())
            attempts.append(dict(plate_xyz_m=plate[:3, 3].tolist(), success=success, plate_yaw_rad=float(yaw),
                position_error_m=float(result.position_error.min().item()),
                rotation_error_rad=float(result.rotation_error.min().item())))
            if success:
                assert torch.isfinite(result.solution).all()
                break
        rows[side] = dict(reachable=any(a['success'] for a in attempts), attempts=attempts)
    assert all(a['reachable'] for a in rows.values()), ('Target endpoint not reachable', arm, rows)
    return dict(verified=True, execution_arm=arm, sides=rows,
                scope='native_endpoint_IK_only_not_full_motion_or_policy_success',
                no_expert_placement=True, no_saved_or_executed_placement_actions=True)
