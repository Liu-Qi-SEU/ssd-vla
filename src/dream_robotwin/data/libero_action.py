"""Explicit, reversible LIBERO OSC adapter for the existing 25x14 native tape.

Panda occupies the right seven fields. The left arm is a fixed, open dummy;
it is never sent to the simulator. Physical rotation vectors use the current
EEF frame, matching the existing representation, not LIBERO's world-frame OSC.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from .action_contract import ACTION_SPACE

ACTION_CONTRACT_ID = "libero_osc_world_delta_local_rotvec_right_slot_v1"
SOURCE_SCHEMA_ID = "libero_hdf5_osc_physical_delta_right_slot_v1"
ACTION_CONTRACT_METADATA = dict(
    id=ACTION_CONTRACT_ID, action_space=ACTION_SPACE, source_schema=SOURCE_SCHEMA_ID,
    action_dim=14, environment_action_dim=7, horizon=25,
    active_arm="right_slot", inactive_arm="left_padding_not_executed",
    translation="world_delta_m=input_xyz*0.05",
    rotation="eef_local_rotvec_rad=R_current.T@(input_rotvec*0.5)",
    gripper="openness=(1-input_gripper)/2; env_minus1_open_plus1_close",
    proprio="right_xyz_rpy_finger_openness; left_zero_pose_open_gripper",
    image_convention="raw_hdf5_opengl_no_flip; runtime_raw_opengl",
    chunk_transform="identity_already_physical_deltas_no_pose_differencing",
)


def encode_actions(actions, ee_axis_angle):
    actions = np.asarray(actions, dtype=np.float64)
    rotations = Rotation.from_rotvec(np.asarray(ee_axis_angle)).as_matrix()
    if actions.shape != (len(rotations), 7) or np.max(np.abs(actions)) > 1.00001:
        raise ValueError("Expected bounded LIBERO [T,7] OSC commands and [T,3] EEF axis angles")
    result = np.zeros((len(actions), 14), dtype=np.float32)
    result[:, 6] = 1
    result[:, 7:10] = actions[:, :3] * .05
    result[:, 10:13] = np.einsum("tji,tj->ti", rotations, actions[:, 3:6] * .5)
    result[:, 13] = (1 - actions[:, 6]) / 2
    return result


def decode_actions(physical, ee_axis_angle):
    """Decode each executed action using its *current* observed EEF orientation."""
    physical = np.asarray(physical, dtype=np.float64)
    rotations = Rotation.from_rotvec(np.asarray(ee_axis_angle)).as_matrix()
    if physical.shape != (len(rotations), 14):
        raise ValueError("Expected [T,14] physical tape actions")
    result = np.empty((len(physical), 7), dtype=np.float32)
    result[:, :3] = physical[:, 7:10] / .05
    result[:, 3:6] = np.einsum("tij,tj->ti", rotations, physical[:, 10:13]) / .5
    result[:, 6] = 1 - 2 * physical[:, 13]
    return result


def encode_proprio(ee_pos, ee_axis_angle, fingers):
    result = np.zeros((len(ee_pos), 14), dtype=np.float32)
    result[:, 6] = 1
    result[:, 7:10] = ee_pos
    result[:, 10:13] = Rotation.from_rotvec(ee_axis_angle).as_euler("xyz")
    result[:, 13] = np.clip(np.sum(np.abs(fingers), axis=-1) / .08, 0, 1)
    return result


def physical_delta_chunk_transform(traj):
    """Runs after the official chunker: keep commands as commands, not poses."""
    import tensorflow as tf
    traj["action"] = tf.ensure_shape(tf.cast(traj["action"], tf.float32), [None, 25, 14])
    return traj
