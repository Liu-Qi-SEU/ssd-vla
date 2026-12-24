"""Task6-Held ablation: all H targets reference the measured chunk-start pose.

Translations stay in world axes, rotations are Log(R_start.T @ R_target), and
grippers remain absolute. Existing adjacent-action defaults are unchanged.
"""
from copy import deepcopy

import numpy as np

from .action_contract import (
    ACTION_CONTRACT_METADATA as ADJACENT_METADATA,
    decode_relative_eef_actions,
    encode_relative_eef_action_chunks,
    robotwin_aloha_eef_relative_action_transform,
)

ACTION_CONTRACT_ID = 'robotwin_aloha_recorded_eef_chunk_start_xyz_rotvec_absolute_gripper'
ACTION_SPACE = 'eef_chunk_start_xyz_rotvec_absolute_gripper_14d'
ACTION_CONTRACT_METADATA = deepcopy(ADJACENT_METADATA)
ACTION_CONTRACT_METADATA.update(
    id=ACTION_CONTRACT_ID,
    representation='bimanual fixed chunk-start local rotation vector and world translation offset',
    delta_reference='same observation.proprio at chunk start for every target in the chunk',
    rotation='shortest chunk-start local rotation vector, q_target = q_start * exp(rotvec)',
)


def encode_chunk_start_eef_action_chunks(targets, starts):
    """Encode [N,H,14] targets relative to N fixed observed start poses."""
    values = np.asarray(targets)
    initial = np.asarray(starts)
    if values.ndim != 3 or values.shape[-1] != 14 or initial.shape != (len(values), 14):
        raise ValueError('expected targets [N,H,14] and starts [N,14]')
    count, horizon, _ = values.shape
    # H separate one-target chunks reuse the exact existing rotation geometry.
    encoded = encode_relative_eef_action_chunks(
        values.reshape(count * horizon, 1, 14),
        np.repeat(initial, horizon, axis=0),
    )
    return encoded.reshape(values.shape)


def decode_chunk_start_eef_actions(actions, start):
    """Decode every target from the same start; never cumulatively integrate."""
    values = np.asarray(actions)
    initial = np.asarray(start).reshape(-1)
    if values.ndim != 2 or values.shape[-1] != 14 or initial.shape != (14,):
        raise ValueError('expected actions [H,14] and start [14]')
    if not len(values):
        return values.astype(np.float32)
    return np.stack([decode_relative_eef_actions(row[None], initial)[0] for row in values])


def robotwin_aloha_eef_chunk_start_action_transform(traj):
    """RLDS transform after chunking, before normalization; source stays absolute."""
    import tensorflow as tf

    targets = tf.cast(traj['action'], tf.float32)
    starts = tf.cast(traj['observation']['proprio'][:, -1, :], tf.float32)
    horizon = tf.shape(targets)[1]
    flattened = dict(action=tf.reshape(targets, [-1, 1, 14]),
        observation=dict(proprio=tf.repeat(starts[:, None, :], horizon, axis=0)))
    encoded = robotwin_aloha_eef_relative_action_transform(flattened)['action']
    traj['action'] = tf.reshape(encoded, tf.shape(targets))
    return traj
