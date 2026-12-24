"""Piper FK interface for V7; translation uses each arm's own fixed base.

The collection order is right/follower1 then left/follower2. The model interface
explicitly reorders to left then right to match its tape, prompt and wrist keys.
No shared-world extrinsics or finger TCP calibration are assumed.
"""
from .action_contract import ACTION_SPACE, ACTION_CONTRACT_METADATA as _BASE
ACTION_CONTRACT_ID='piper_sdk_fk_per_arm_base_adjacent_xyz_local_rotvec_v1'
SOURCE_SCHEMA_ID='piper_normalized_joint_feedback_and_command_sdk_fk_v1'
TRAINING_PROTOCOL='task4_real_piper_all52_no_holdout_v1'
DUAL_PIPER_20261129_PROTOCOL='dual_piper_20261129_all52_no_holdout_v1'
ACTION_CONTRACT_METADATA=dict(_BASE,
    id=ACTION_CONTRACT_ID,source_schema=SOURCE_SCHEMA_ID,
    representation='Piper SDK link6 pose: per-arm fixed-base translation delta and local rotation vector',
    translation_frame='each arm own fixed base; no common-world transform inferred',
    source_layout='follower1/right joints+gripper then follower2/left joints+gripper',
    model_layout='left/follower2 xyz+rpy+gripper then right/follower1 xyz+rpy+gripper',
    gripper='normalized follower gripper command/100 in [0,1]; absolute, 1=open',
    rlds_source_action='same-tick commanded absolute joints FK; wire integer truncation; no temporal shift',
    rlds_source_state='same-tick measured joint feedback FK; continuous inverse normalization',
    robotwin_target='not a simulator contract; reconstruct SDK link6 pose in each arm base; deployment requires appropriate IK',
    kinematics='capture SDK 0.6.2 C_PiperForwardKinematics dh_is_offset=1; link6, no added TCP',
    camera_mapping=dict(cam_high='cam3',cam_left_wrist='cam2',cam_right_wrist='cam1'))
