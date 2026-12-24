"""Strict experiment identity, including train-only statistics and split provenance."""
import hashlib
from collections import Counter
import json
import math
import os
from pathlib import Path
import re

import numpy as np
import yaml

from dream_robotwin.data.action_contract import ACTION_CONTRACT_METADATA, ACTION_SPACE
from dream_robotwin.data.chunk_start_action import (
    ACTION_CONTRACT_METADATA as CHUNK_START_METADATA, ACTION_SPACE as CHUNK_START_SPACE,
)
from dream_robotwin.data.validation import validate_action_statistics

OBJECTIVE = "native_soft_feedback"
MARKER = "soft_feedback.json"
FIXED_PROTOCOL = "official_soft_mask_v3_fixed"
STRUCTURAL_FIXED_PROTOCOL = "structural_soft_mask_v4_fixed"
V5_PROTOCOL = "official_soft_mask_v5"
REFINEMENT_PROTOCOL = "self_refinement_v5"
CONTINUOUS_REFINEMENT_PROTOCOL = "self_refinement_v5_continuous"
TWO_FORWARD_FULLMASK_PROTOCOL = "self_refinement_v5_2f_fullmask"
TWO_FORWARD_EXPERT_PROTOCOL = "self_refinement_v5_2f_expert_init"
V7_TWO_FORWARD_FULLMASK_PROTOCOL = "self_refinement_v7_2f_fullmask"
V7_TWO_FORWARD_EXPERT_PROTOCOL = "self_refinement_v7_2f_expert_init"
DENOISING_PROTOCOL = "distribution_denoising_v6"
V7_REFINEMENT_PROTOCOL = "v7_refinement"
V7_DENOISING_PROTOCOL = "v7_denoising"
SOFT_SIMPLEX_PROTOCOL = "soft_simplex_diffusion"
GRAPH_BRIDGE_PROTOCOL = "mask_free_graph_bridge"
REFINEMENT_PROTOCOLS = (REFINEMENT_PROTOCOL, CONTINUOUS_REFINEMENT_PROTOCOL,
                        TWO_FORWARD_FULLMASK_PROTOCOL, TWO_FORWARD_EXPERT_PROTOCOL, DENOISING_PROTOCOL,
                        V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL, SOFT_SIMPLEX_PROTOCOL,
                        GRAPH_BRIDGE_PROTOCOL,
                        V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL)
FIXED_PROTOCOLS = (FIXED_PROTOCOL, STRUCTURAL_FIXED_PROTOCOL, V5_PROTOCOL)
STRUCTURAL_PROTOCOLS = ("structural_soft_mask_v4", STRUCTURAL_FIXED_PROTOCOL)
MASK_PROTOCOLS = ("official_soft_mask_v1", *STRUCTURAL_PROTOCOLS, FIXED_PROTOCOL, V5_PROTOCOL,
                  *REFINEMENT_PROTOCOLS)
V5_PROTOCOLS = (V5_PROTOCOL,)
VALIDATED_PROTOCOLS = (*FIXED_PROTOCOLS, *REFINEMENT_PROTOCOLS)


def validate_refinement(config):
    if 'training_corruption' in config:
        raise ValueError(
            'This experimental corruption requires its frozen implementation; '
            'use docs/experiments/task3_held_gt_denoising_pair_20261202.md and the archived launcher')
    if config.get('protocol') not in REFINEMENT_PROTOCOLS:
        return
    if config.get('protocol') == GRAPH_BRIDGE_PROTOCOL:
        required = dict(path='symmetric_graph_heat_bayes_bridge', calls=10,
                        spectral_gap_rate=8.0, terminal_prior='uniform_valid_field',
                        time_grid='uniform_11_inclusive', reverse='plugin_bayes_bridge',
                        loss='all_field_soft_ce_plus_normalized_action_mse')
        if (config.get('refinement') != required or config.get('feedback') != 'self_refinement'
                or config.get('full_mask_ratio') != 0.0
                or config.get('noise_condition') != dict(time_embedding='adjacent_native_digits',
                                                       time_convention='1_prior_0_clean')
                or config.get('validation') != dict(anchors_per_episode=3, calls=10, seed=912)):
            raise ValueError('GraphBridge requires its reviewed mask-free graph protocol')
        return
    if config.get('protocol') == SOFT_SIMPLEX_PROTOCOL:
        required = dict(path='dirichlet_soft_endpoint', calls=10, epsilon=4.0,
                        alpha_schedule='linear_1_minus_t', concentration='epsilon_over_t',
                        prior='uniform_valid_field', time_grid='uniform_10_positive',
                        reverse='known_clean_bridge_plugin_kappa_0',
                        loss='all_field_soft_ce_plus_normalized_action_mse')
        if (config.get('refinement') != required or config.get('feedback') != 'self_refinement'
                or config.get('full_mask_ratio') != 0.0
                or config.get('noise_condition') != dict(time_embedding='adjacent_native_digits',
                                                       time_convention='1_prior_0_clean')
                or config.get('validation') != dict(anchors_per_episode=3, calls=10, seed=912)):
            raise ValueError('Soft Simplex Diffusion requires its reviewed no-graph 10-time-grid protocol')
        return
    if config.get('protocol') in (V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL):
        expected_noise = dict(time_embedding='adjacent_native_digits', time_convention='1_mask_0_clean',
                              tau_schedule='noise_t_times_heat_time', direction_graph='exp_minus_squared_chord_over_2',
                              magnitude_graph='unit_adjacent_anchor_chain', still_graph='isolated', gripper_graph='identity')
        if config.get('noise_condition') != expected_noise:
            raise ValueError('V7 requires the explicit noise time and fixed physical graph definition')
        if any(key in config for key in ('soft_mask', 'noise_epsilon', 'max_training_calls', 'feedback_lambda')):
            raise ValueError('V7 has no token masking switch, random rollout length or 1/t weighting')
    if config.get('protocol') in (V7_TWO_FORWARD_FULLMASK_PROTOCOL, V7_TWO_FORWARD_EXPERT_PROTOCOL):
        expected_state = ('full_mask_initialization' if config.get('protocol') == V7_TWO_FORWARD_FULLMASK_PROTOCOL
                          else 'direct_expert_distribution_initialization')
        required = dict(path='physical_graph_mask_to_distribution', calls=2,
                        state_sampling=expected_state, t_distribution='uniform_0_1',
                        stop_gradient=True, temperature=1.0, training_model_calls=2,
                        kernel='physical_heat', heat_time=1.0)
        if config.get('ablation') == 'no_distance_graph':
            # Keep explicit noise-time conditioning and MASK mixing; only the
            # heat kernel becomes identity. This is not the old V5 protocol.
            required['heat_time'] = 0.0
        if (config.get('refinement') != required or config.get('feedback') != 'self_refinement'):
            raise ValueError('V7 two-forward Refinement requires the reviewed physical-graph two-call path')
        full_mask_ratio = config.get('full_mask_ratio')
        expected_ratio = (1.0 if config.get('protocol') == V7_TWO_FORWARD_FULLMASK_PROTOCOL else 0.0)
        if not isinstance(full_mask_ratio, (int, float)) or float(full_mask_ratio) != expected_ratio:
            raise ValueError('V7 two-forward full_mask_ratio must match its initialization variant')
        if config.get('validation') != dict(anchors_per_episode=3, calls=2, seed=912):
            raise ValueError('V7 two-forward validation must use its two-call trajectory')
        expected_noise = dict(time_embedding='adjacent_native_digits', time_convention='1_mask_0_clean',
                              tau_schedule='noise_t_times_heat_time', direction_graph='exp_minus_squared_chord_over_2',
                              magnitude_graph='unit_adjacent_anchor_chain', still_graph='isolated', gripper_graph='identity')
        if config.get('noise_condition') != expected_noise:
            raise ValueError('V7 two-forward requires the explicit noise-time and physical graph definition')
        return
    if config.get('protocol') in (TWO_FORWARD_FULLMASK_PROTOCOL, TWO_FORWARD_EXPERT_PROTOCOL):
        expected_state = ('full_mask_initialization' if config.get('protocol') == TWO_FORWARD_FULLMASK_PROTOCOL
                          else 'direct_expert_distribution_initialization')
        required = dict(path='linear_mask_to_distribution', calls=2,
                        state_sampling=expected_state, t_distribution='uniform_0_1',
                        stop_gradient=True, temperature=1.0, training_model_calls=2)
        if (config.get('refinement') != required or config.get('feedback') != 'self_refinement'
                or not isinstance(config.get('full_mask_ratio'), (int, float))):
            raise ValueError('V5 two-forward Refinement requires the reviewed two-call path and uniform t')
        if not 0.0 <= float(config['full_mask_ratio']) <= 1.0:
            raise ValueError('V5 two-forward full_mask_ratio must be in [0,1]')
        if config.get('validation') != dict(anchors_per_episode=3, calls=2, seed=912):
            raise ValueError('V5 two-forward validation must follow its two-call trajectory')
        return
    options = config.get('refinement', {})
    if config.get('protocol') in (DENOISING_PROTOCOL, V7_DENOISING_PROTOCOL):
        if config.get('protocol') == V7_DENOISING_PROTOCOL:
            required = dict(path='physical_graph_mask_to_distribution', calls=10,
                            state_sampling='direct_expert_distribution', t_distribution='uniform_0_1',
                            training_model_calls=1, temperature=1.0, kernel='physical_heat', heat_time=1.0)
            full_mask_ratio = config.get('full_mask_ratio')
            if (options != required or not isinstance(full_mask_ratio, (int, float))
                    or not 0.0 <= full_mask_ratio <= 1.0
                    or config.get('feedback') != 'self_refinement'):
                raise ValueError('V7 denoising requires physical graph corruption and full_mask_ratio in [0,1]')
            if config.get('validation') != dict(anchors_per_episode=3, calls=10, seed=912):
                raise ValueError('V7 denoising validation must use the fixed 10-call comparison')
            return
        required = dict(path='linear_mask_to_distribution', calls=10,
                        state_sampling='direct_expert_distribution', t_distribution='uniform_0_1',
                        training_model_calls=1, temperature=1.0)
        if (options != required or config.get('full_mask_ratio') != 0.5
                or config.get('feedback') != 'self_refinement'):
            raise ValueError('V6 requires single-pass direct distribution denoising and 50% all-MASK initialization')
        if any(key in config for key in ('soft_mask', 'noise_epsilon', 'max_training_calls', 'feedback_lambda')):
            raise ValueError('V6 has no random expert-token masking, SM switch, rollout K or 1/t weighting')
        if config.get('validation') != dict(anchors_per_episode=3, calls=10, seed=912):
            raise ValueError('V6 validation uses 10 calls by default; this is not a training trajectory length')
        return
    if config.get('protocol') == REFINEMENT_PROTOCOL:
        required = dict(path=options.get('path'), calls=4, state_sampling='self_trajectory',
                        stop_gradient=True, temperature=1.0)
        if (options not in (dict(required, path='linear_mask_mix'), dict(required, path='pure'))
                or config.get('full_mask_ratio') != 0.5 or config.get('feedback') != 'self_refinement'):
            raise ValueError('Legacy V5 refinement requires its reviewed 4-call path and 50% initialization')
        if config.get('validation') != dict(anchors_per_episode=3, calls=4, seed=912):
            raise ValueError('Legacy V5 validation must follow its 4-call trajectory')
        return
    if config.get('protocol') == V7_REFINEMENT_PROTOCOL:
        required = dict(path='physical_graph_mask_to_distribution', calls=10,
                        state_sampling='continuous_self_trajectory', t_distribution='uniform_0_1',
                        stop_gradient=True, temperature=1.0, kernel='physical_heat', heat_time=1.0)
        full_mask_ratio = config.get('full_mask_ratio')
        if (options != required or not isinstance(full_mask_ratio, (int, float))
                or not 0.0 <= full_mask_ratio <= 1.0 or config.get('feedback') != 'self_refinement'):
            raise ValueError('V7 refinement requires physical graph corruption, 10 calls and uniform self states')
        if config.get('validation') != dict(anchors_per_episode=3, calls=10, seed=912):
            raise ValueError('V7 refinement validation must follow its 10-call trajectory')
        return
    path = options.get('path')
    required = dict(path='linear_mask_to_distribution', calls=10,
                    state_sampling='continuous_self_trajectory', t_distribution='uniform_0_1',
                    stop_gradient=True, temperature=1.0)
    full_mask_ratio = config.get('full_mask_ratio')
    if (options != required
            or not isinstance(full_mask_ratio, (int, float)) or not 0.0 <= full_mask_ratio <= 1.0
            or config.get('feedback') != 'self_refinement'):
        raise ValueError('Continuous V5 requires 10-call self-refinement, t~Uniform[0,1], and full_mask_ratio in [0,1]')
    if any(key in config for key in ('soft_mask', 'noise_epsilon', 'max_training_calls', 'feedback_lambda')):
        raise ValueError('Refinement has no independent SM switch, random expert masking, or 1/t noise')
    if config.get('validation') != dict(anchors_per_episode=3, calls=10, seed=912):
        raise ValueError('Continuous V5 validation must follow its 10-call trajectory')


def validate_fixed_noise(config):
    """Reject implicit or truncated noise settings, including on checkpoint load."""
    if config.get("protocol") not in FIXED_PROTOCOLS:
        return
    params = config.get("soft_mask", {})
    if (params.get("min_prob") != 0.0 or params.get("max_prob") != 1.0
            or config.get("noise_epsilon") != 0.001):
        raise ValueError("Fixed Soft-Masking requires explicit t bounds [0,1] and noise_epsilon=0.001")
    if config.get("validation") != dict(anchors_per_episode=3, calls=4, mask_probability=0.5, seed=912):
        raise ValueError("Fixed Soft-Masking requires the reviewed fixed held-out generation/completion validation")


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def method_identity(config):
    identity = {key: value for key, value in config.items() if key not in ("name", "statistics_path", "manifest_path")}
    return digest(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode())


def validate_task3_held_manifest(manifest, components):
    rows = manifest['episodes']
    combinations = {('spoon', 'holder'), ('spoon', 'bowl'), ('knife', 'bowl')}
    if (manifest.get('task_mode') != 'alternating_single_arm'
            or len(rows) != 150 or len({r['id'] for r in rows}) != 150
            or manifest['val'] or len(components) != 3
            or set(manifest['train']) != {r['id'] for r in rows}
            or Counter((r['target'], r['destination']) for r in rows) != {c: 50 for c in combinations}
            or {tuple(c['combination']) for c in components} != combinations
            or any(len(c['train']) != 50 or len(set(c['train'])) != 50 or c['val']
                   or set(c['train']) != {r['id'] for r in rows
                       if (r['target'], r['destination']) == tuple(c['combination'])}
                   for c in components)
            or any(Counter(r['active_arm'] for r in rows
                    if (r['target'], r['destination']) == combination)
                    != {'left': 25, 'right': 25} for combination in combinations)
            or manifest.get('excluded_ood_combination') != dict(
                target='knife', destination='holder', initial_states=25, expert_episodes=0)):
        raise ValueError('Task3-Held requires three ID combinations of 50 with balanced arms; knife-to-holder OOD excluded')


def load_method(path):
    path = Path(path).resolve()
    config = yaml.safe_load(path.read_text())
    # Absence means the historical coefficient 1.0. Do not insert the default
    # into old method dicts: it participates in checkpoint identity hashes.
    action_loss_weight = config.get("action_loss_weight", 1.0)
    if (not isinstance(action_loss_weight, (int, float))
            or not math.isfinite(float(action_loss_weight)) or float(action_loss_weight) < 0):
        raise ValueError("action_loss_weight must be finite and nonnegative")
    validate_fixed_noise(config)
    validate_refinement(config)
    refinement = config.get('protocol') in REFINEMENT_PROTOCOLS
    official = config.get("protocol") in MASK_PROTOCOLS and not refinement
    structural = config.get("protocol") in STRUCTURAL_PROTOCOLS
    if config.get("protocol") not in (None, *MASK_PROTOCOLS):
        raise ValueError("Unknown training protocol")
    expected_space = CHUNK_START_SPACE if config.get('action_space') == CHUNK_START_SPACE else ACTION_SPACE
    expected = dict(objective=OBJECTIVE, action_space=expected_space, horizon=25,
                    locality_weight=0.1, epsilon=1e-6)
    if not official and not refinement:
        expected.update(feedback_lambda=0.5, temperature=1.0, max_training_calls=4)
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Soft feedback requires {key}={value!r}")
    if official:
        if config.get("feedback") not in ("masked", "soft_mask"):
            raise ValueError("Official protocol requires masked or soft_mask")
        from dream_robotwin.soft_mask.upstream import ROOT, COMMIT
        required_sm = dict(softmasking_prob=0.5, min_prob=0.2, max_prob=0.8,
                           transparency_alg="mixinputs_with_topk", mixinputs_k=1,
                           init_scale=0.0, init_centre=-0.75, init_steep=6.66)
        if config.get("protocol") in V5_PROTOCOLS:
            required_sm = dict(softmasking_prob=0.5, min_prob=0.0, max_prob=1.0,
                               transparency_alg="pure_full_field_distribution", temperature=1.0)
            if config.get("full_mask_ratio") != 0.5:
                raise ValueError("V5 requires full_mask_ratio=0.5")
        elif structural:
            required_sm = dict(softmasking_prob=0.5, min_prob=0.2, max_prob=0.8,
                               transparency_alg="full_field_distribution", temperature=1.0,
                               init_scale_logit=0.0)
        if config.get("protocol") in FIXED_PROTOCOLS:
            required_sm.update(min_prob=0.0, max_prob=1.0)
        if config.get("soft_mask") != required_sm:
            raise ValueError("Soft-Masking parameters differ from the reviewed version")
        if any(key in config for key in ("max_training_calls", "feedback_lambda")):
            raise ValueError("Official protocol has no random rollout K or fixed feedback lambda")
        config["upstream"] = dict(commit=COMMIT, source_sha256={
            name: digest((ROOT / name).read_bytes()) for name in (
                "coding/train/components/trainer.py", "coding/train/components/data_collator.py",
                "coding/train/components/transparency_head.py", "coding/train/utils.py")})
        config["clean_input"] = "direction_canonical_distribution+magnitude_linear_anchor_embedding+gripper_distribution"
        config["inference"] = "native_dream_entropy_sampler+official_transparency+distribution_at_commit"
        if config.get("protocol") in V5_PROTOCOLS:
            config["inference"] = "full_field_distribution_feedback_every_call+no_reveal_or_freeze"
            config["refinement"] = "all_250_fields_recomputed_each_call"
        elif structural:
            config["inference"] = "dream_linear_schedule+ascending_structural_ambiguity+arm_group_distribution_commit"
            config["gate"] = "sigmoid_shared_scalar_times_one_minus_max_direction_ambiguity"
            config["uncertainty"] = "still_move_and_within_axis_sign_entropy_divided_by_ln3"
    elif refinement:
        config['clean_input'] = 'none_expert_future_actions_are_loss_targets_only'
        config['inference'] = 'continuous_mask_anchor_to_full_field_distribution_feedback_no_reveal_or_freeze'
        config['training_state'] = (
            f'{config["full_mask_ratio"]:.6g}_all_mask_initialization_'
            f'{1.0 - config["full_mask_ratio"]:.6g}_uniform_t_self_trajectory_endpoint'
        )
        config['loss_weighting'] = 'all_fields_unit_weight_no_1_over_t'
        if config.get('protocol') in (SOFT_SIMPLEX_PROTOCOL, GRAPH_BRIDGE_PROTOCOL):
            config['clean_input'] = 'canonical_soft_action_distribution_all_five_fields'
            if config['protocol'] == SOFT_SIMPLEX_PROTOCOL:
                config['training_state'] = 'dirichlet_forward_soft_endpoint_10_positive_times'
                config['inference'] = 'dirichlet_prior_state+plugin_known_clean_bridge+soft_readout'
            else:
                config['training_state'] = 'symmetric_graph_heat_11_times_including_endpoints'
                config['inference'] = 'uniform_graph_prior+plugin_bayes_bridge+soft_readout'
            config['noise_convention'] = 't_is_dirichlet_noise_0_soft_clean_1_prior'
            config['loss_weighting'] = 'five_field_soft_ce_plus_normalized_action_mse'
        if config.get('protocol') == TWO_FORWARD_FULLMASK_PROTOCOL:
            config['clean_input'] = 'full_mask_first_pass_then_self_prediction_recorrupted'
            config['training_state'] = 'full_mask_first_pass_uniform_t_self_prediction_second_pass'
            config['inference'] = 'full_mask_to_self_prediction_recorruption_two_forward_calls'
        elif config.get('protocol') == TWO_FORWARD_EXPERT_PROTOCOL:
            config['clean_input'] = 'expert_distribution_first_pass_then_self_prediction_recorrupted'
            config['training_state'] = 'expert_distribution_uniform_t_first_pass_self_prediction_second_pass'
            config['inference'] = 'full_mask_to_self_prediction_recorruption_two_forward_calls'
        if config.get('protocol') in (DENOISING_PROTOCOL, V7_DENOISING_PROTOCOL):
            config['clean_input'] = 'direction_canonical_distribution+magnitude_linear_anchor_embedding+gripper_distribution'
            config['training_state'] = 'half_all_mask_half_uniform_noise_t_direct_expert_distribution_mix'
            config['noise_convention'] = 't_is_mask_weight_0_clean_1_all_mask'
        if config.get('protocol') == V7_DENOISING_PROTOCOL:
            config['clean_input'] += '+physical_field_heat_kernel_before_mask_mix'
            config['training_state'] = (
                f'{config["full_mask_ratio"]:.6g}_all_mask_initialization_'
                f'{1.0 - config["full_mask_ratio"]:.6g}_uniform_graph_corruption_t_direct_expert_distribution_mix'
            )
        if config.get('protocol') in (V7_REFINEMENT_PROTOCOL, V7_DENOISING_PROTOCOL):
            config['inference'] = 'explicit_noise_time+physical_field_heat_corruption_of_self_prediction+mask_mix+all_fields_revisable'
            config['noise_convention'] = 't_is_mask_weight_0_clean_1_all_mask'
        if config.get('protocol') == V7_REFINEMENT_PROTOCOL:
            config['training_state'] = (
                f'{config["full_mask_ratio"]:.6g}_all_mask_initialization_'
                f'{1.0 - config["full_mask_ratio"]:.6g}_uniform_lambda_graph_corrupted_stop_gradient_self_trajectory_endpoint'
            )
    elif config.get("feedback") not in ("direct", "hard", "soft"):
        raise ValueError("feedback must be direct/hard/soft")
    root = path.parents[2]
    for key in ("statistics_path", "manifest_path"):
        raw_location = os.path.expandvars(str(config[key]))
        unresolved = re.search(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", raw_location)
        if unresolved:
            raise ValueError(f"Required environment variable is not set: {unresolved.group(1)}")
        location = Path(raw_location).expanduser()
        if not location.is_absolute():
            location = root / location
        config[key] = str(location)
    statistics_bytes = Path(config["statistics_path"]).read_bytes()
    manifest_bytes = Path(config["manifest_path"]).read_bytes()
    statistics, manifest = json.loads(statistics_bytes), json.loads(manifest_bytes)
    validate_action_statistics(statistics)
    if config.get('action_space') == CHUNK_START_SPACE:
        if statistics.get('action_contract') != CHUNK_START_METADATA:
            raise ValueError('Chunk-start action space requires matching chunk-start statistics')
    elif statistics.get('action_contract') == CHUNK_START_METADATA:
        raise ValueError('Chunk-start statistics cannot be used by an adjacent-action method')
    components = manifest.get('components', [])
    libero_goal10 = manifest.get('training_protocol') in (
        'libero_goal10_all50_no_holdout_v1', 'libero_suite_all50_no_holdout_v1')
    task5_held = (manifest.get('training_protocol') ==
                  'task5_held_three_combinations_all150_no_holdout_v1')
    task5_all150 = task5_held or (manifest.get('training_protocol') ==
                               'task5_three_combinations_all150_no_holdout_v1')
    task6_all150 = manifest.get('training_protocol') == 'task6_three_combinations_all150_no_holdout_v1'
    task3_all150 = manifest.get('training_protocol') == 'task3_held_three_combinations_all150_no_holdout_v1'
    task8_versions = {
        'task8_steel_graphite_amber_v5_all100_no_holdout_v1': ('steel_graphite_amber_v5', 'compact_drawer_side_top_steel_graphite_amber_v5'),
        'task8_inward_steel_graphite_amber_v6_all100_no_holdout_v1': ('inward_steel_graphite_amber_v6', 'compact_drawer_inward_steel_graphite_amber_v6'),
    }
    task8_all100 = manifest.get('training_protocol') in task8_versions
    from dream_robotwin.data.pick_mug_bottle_manifest import PROTOCOL as pick_protocol, validate_manifest as validate_pick_manifest
    pick_mug_bottle_all300 = manifest.get('training_protocol') == pick_protocol
    from dream_robotwin.data.comb10_manifest import PROTOCOL as comb10_protocol, validate_manifest as validate_comb10_manifest
    comb10_all100 = manifest.get('training_protocol') == comb10_protocol
    cotrain_all50 = (manifest.get('task_mode') == 'single_arm_cotrain'
                     and len(manifest['train']) == 300 and manifest['val'] == [])
    task1_held = manifest.get('training_protocol') == (
        'task1_held_centered_v2_equal_pairs_equal_layouts_target90_10_all120_no_holdout_v1')
    if task1_held:
        pairs = dict(cup_bowl=('cup', 'bowl'), cup_plate=('cup', 'plate'), bowl_plate=('bowl', 'plate'))
        conditions = {(pair, layout, target) for pair, targets in pairs.items()
                      for layout in (0, 1) for target in targets}
        episodes = manifest['episodes']
        if (manifest.get('dataset_revision') != 'centered_v2'
                or manifest.get('task_mode') != 'alternating_single_arm'
                or manifest.get('sampling_unit') != 'valid_action_window'
                or manifest.get('balance_weights') is not False
                or len(episodes) != 120 or len({r['id'] for r in episodes}) != 120
                or len(components) != 12
                or {(r['pair'], r['layout'], r['target']) for r in components} != conditions
                or set(manifest['train']) != {r['id'] for r in episodes}
                or set(manifest['train']) != {i for c in components for i in c['train']}
                or any(len(c['train']) != 10 or len(set(c['train'])) != 10 or c['val']
                       or {r['id'] for r in episodes
                           if (r['pair'], r['layout'], r['target']) == (c['pair'], c['layout'], c['target'])}
                       != set(c['train'])
                       or abs(c['probability'] - (.9 if c['target'] == pairs[c['pair']][0] else .1)/6) > 1e-12
                       or abs(c['weight'] - (1.0 if c['target'] == pairs[c['pair']][0] else 1/9)) > 1e-12
                       for c in components)
                or any('/task1_held_cup_bowl_plate_rack/train/data/' not in r['hdf5']
                       or r['instruction'] != f"Place the {r['target']} on the rack."
                       for r in episodes)):
            raise ValueError('Task1-Held requires centered-v2 all120 and 12 explicit equal-pair/equal-layout 90/10 components')
        for pair in pairs:
            for target in pairs[pair]:
                if sorted(r['active_arm'] for r in episodes if (r['pair'], r['target']) == (pair, target)) != ['left']*10+['right']*10:
                    raise ValueError('Task1-Held each pair/target must cover both arms equally')
    elif pick_mug_bottle_all300:
        validate_pick_manifest(manifest)
    elif comb10_all100:
        validate_comb10_manifest(manifest)
    elif task8_all100:
        task8_version, task8_directory = task8_versions[manifest['training_protocol']]
        rows = manifest['episodes']
        expected = {(target, side): 25 for target in ('bin', 'drawer') for side in (True, False)}
        if (len(rows) != 100 or components or manifest.get('source_version') != task8_version
                or manifest.get('task_mode') != 'alternating_single_arm' or manifest['val']
                or len(set(manifest['train'])) != 100 or set(manifest['train']) != {row['id'] for row in rows}
                or Counter((row['target'], row['bin_left']) for row in rows) != expected
                or Counter(row['active_arm'] for row in rows) != {'left': 50, 'right': 50}
                or manifest.get('excluded_evaluation_reference_episodes') != 0
                or any(row['active_arm'] != ('left' if row['bin_left'] == (row['target'] == 'bin') else 'right')
                       or row['instruction'] != ('Open the trash bin.' if row['target'] == 'bin' else 'Open the drawer.')
                       or f'/{task8_directory}/train/data/' not in row['hdf5']
                       for row in rows)):
            raise ValueError('Task8 requires the declared verified version/all100, balanced bin/drawer and layouts')
    elif task3_all150:
        validate_task3_held_manifest(manifest, components)
    elif task6_all150:
        rows = manifest['episodes']
        combinations = {('cup', 'shelf'), ('cup', 'food_tray'), ('bowl', 'shelf')}
        if (len(rows) != 150 or manifest['val'] or len(components) != 3
                or manifest.get('task_mode') != 'alternating_single_arm'
                or Counter((r['target'], r['destination']) for r in rows) != {c: 50 for c in combinations}
                or Counter(r['active_arm'] for r in rows) != {'left': 75, 'right': 75}
                or set(manifest['train']) != {r['id'] for r in rows}
                or any(len(c['train']) != 50 or len(set(c['train'])) != 50 or c['val'] for c in components)
                or {tuple(c['combination']) for c in components} != combinations
                or any(set(c['train']) != {r['id'] for r in rows
                    if (r['target'], r['destination']) == tuple(c['combination'])} for c in components)):
            raise ValueError('Task6 requires exactly three seen combinations, 50 each; bowl-to-tray excluded')
    elif task5_all150:
        combinations = {('bowl', 'left'), ('bowl', 'right'), ('plate', 'left')}
        episodes = manifest['episodes']
        if (manifest.get('task_mode') != 'alternating_single_arm'
                or len(episodes) != 150 or len({row['id'] for row in episodes}) != 150
                or len(components) != 3
                or {tuple(row['combination']) for row in components} != combinations
                or manifest.get('excluded_ood_combination') != dict(
                    target='plate', destination='right', reference_episodes=25)
                or any(len(row['train']) != 50 or len(set(row['train'])) != 50
                       or row['val'] for row in components)
                or set(manifest['train']) != {row['id'] for row in episodes}
                or set(manifest['train']) != {i for row in components for i in row['train']}
                or any({row['id'] for row in episodes
                        if [row['target'], row['destination']] == component['combination']}
                       != set(component['train']) for component in components)
                or any(row['active_arm'] != row['destination'] for row in episodes)):
            raise ValueError('Task5 requires three disjoint all50 combinations; Plate Right must be excluded')
        if task5_held and any(
                '/task5_stack_spatial_composition_held/train/data/' not in row['hdf5']
                or row['instruction'] != (
                    f"Initially, you are holding a {row['target']} in your {row['active_arm']} gripper. "
                    f"Stack the {row['target']} onto the {row['destination']} {row['target']}.")
                for row in episodes):
            raise ValueError('Task5-Held requires held-only source suffixes and explicit already-held instructions')
    elif libero_goal10:
        from dream_robotwin.data.libero_action import ACTION_CONTRACT_METADATA as libero_contract
        if (statistics.get('action_contract') != libero_contract
                or manifest.get('task_mode') != 'single_arm' or len(components) != 10
                or len({row['task'] for row in components}) != 10
                or any(len(row['train']) != 50 or len(set(row['train'])) != 50 or row['val']
                       for row in components)
                or set(manifest['train']) != {i for row in components for i in row['train']}
                or len(manifest['episodes']) != 500
                or set(manifest['train']) != {row['id'] for row in manifest['episodes']}):
            raise ValueError('LIBERO Goal10 requires ten complete, disjoint all50 task splits')
    elif components:
        component_train, component_val = (50, 0) if cotrain_all50 else (45, 5)
        if (manifest.get('task_mode') != 'single_arm_cotrain' or len(components) != 6
                or len({row['task'] for row in components}) != 6
                or any(len(set(row['train'])) != component_train or len(row['train']) != component_train
                       or len(set(row['val'])) != component_val or len(row['val']) != component_val
                       or set(row['train']) & set(row['val']) for row in components)
                or set(manifest['train']) != {i for row in components for i in row['train']}
                or set(manifest['val']) != {i for row in components for i in row['val']}
                or (cotrain_all50 and (
                    len(manifest['episodes']) != 300
                    or set(manifest['train']) != {row['id'] for row in manifest['episodes']}
                    or any({row['id'] for row in manifest['episodes'] if row.get('task') == component['task']}
                           != set(component['train']) for component in components)))):
            raise ValueError('Co-train requires six independently audited 45/5 or all50/0 task splits')
    from dream_robotwin.data.piper_action import DUAL_PIPER_20261129_PROTOCOL
    piper_new_batch = manifest.get('training_protocol') == DUAL_PIPER_20261129_PROTOCOL
    piper_all52 = piper_new_batch or manifest.get('training_protocol') == 'task4_real_piper_all52_no_holdout_v1'
    if piper_all52:
        from dream_robotwin.data.piper_action import ACTION_CONTRACT_METADATA as piper_contract
        if (components or len(manifest['episodes']) != 52
                or set(manifest['train']) != {row['id'] for row in manifest['episodes']}
                or statistics.get('action_contract') != piper_contract
                or manifest.get('task_mode') != ('bimanual' if piper_new_batch else 'alternating_single_arm')):
            raise ValueError('Piper requires all52 verified real episodes and the explicit FK action contract')
        if piper_new_batch:
            capture = manifest.get('source_capture_metadata', {})
            episodes = manifest['episodes']
            if (manifest.get('dataset_name') != 'native_piper_pick_bottle_20261129_all52_aloha'
                    or set(manifest['train']) != {f'episode_{i:06d}' for i in range(1, 53)}
                    or sum(row['frames'] for row in episodes) != 10637
                    or sum(row['windows'] for row in episodes) != 9389
                    or any(row['frames'] < 25 or row['windows'] != row['frames'] - 24 for row in episodes)
                    or statistics.get('num_transitions') != 9389
                    or capture.get('follower_gripper_range_raw') != {'follower1': 100000, 'follower2': 100000}
                    or capture.get('camera_serials') != {'cam1': '254522071559', 'cam2': '339222071876', 'cam3': '254322073730'}
                    or (capture.get('fps'), capture.get('width'), capture.get('height')) != (15, 640, 480)
                    or len(capture.get('source_input_manifest_sha256', '')) != 64):
                raise ValueError('New Piper batch requires its exact 52-episode, three-camera, reviewed capture contract')
    all50 = manifest.get('training_protocol') == 'all50_no_holdout_v1'
    if all50 and (components or len(manifest['episodes']) != 50
                  or set(manifest['train']) != {row['id'] for row in manifest['episodes']}):
        raise ValueError('all50 requires exactly the complete 50-episode union and no components')
    expected_train, expected_val = ((300, 0) if pick_mug_bottle_all300 else (100, 0) if task8_all100 or comb10_all100 else (120, 0) if task1_held else (52, 0) if piper_all52 else (150, 0) if task3_all150 or task5_all150 or task6_all150 else (500, 0) if libero_goal10 else (300, 0) if cotrain_all50 else (50, 0) if all50 else
                                   (45 * max(1, len(components)), 5 * max(1, len(components))))
    if manifest.get('training_protocol') == 'task7_empty_top_all60_no_holdout_v1':
        rows = manifest['episodes']
        quotas = {f'{color}_{arm}': 15 for color in ('red', 'blue') for arm in ('left', 'right')}
        if (components or manifest.get('empty_top') is not True or len(rows) != 60
                or manifest.get('task_mode') != 'alternating_single_arm'
                or manifest.get('target_arm_quotas') != quotas
                or set(manifest['train']) != {row['id'] for row in rows}
                or Counter(f"{row['target']}_{row['active_arm']}" for row in rows) != quotas):
            raise ValueError('Comb07 requires 15 empty-top demonstrations per color and arm')
        expected_train, expected_val = 60, 0
    if (len(set(manifest["train"])) != expected_train or len(set(manifest["val"])) != expected_val
            or len(manifest["train"]) != expected_train or len(manifest["val"]) != expected_val
            or set(manifest["train"]) & set(manifest["val"])
            or statistics.get("num_trajectories") != expected_train
            or statistics.get("split_sha256") != digest(manifest_bytes)):
        raise ValueError("Expected the declared disjoint episode split and matching train-only statistics")
    audit = manifest.get("still_threshold_audit", {})
    bimanual = manifest.get('task_mode') == 'bimanual'
    expected_audit = ('train_float32_coordinate_precision_floor_v1' if bimanual else
                      'geometric_midpoint_between_train_inactive_max_and_active_min_nonzero')
    accepted_audits = {expected_audit}
    if not bimanual:
        # Some single-arm tasks contain recorded inactive-arm jitter that
        # overlaps the first nonzero active sample.  Their manifest may use
        # the explicit inactive-max upper-bound calibration instead of a
        # geometric midpoint.
        accepted_audits.add('train_inactive_max_jitter_upper_bound_v1')
    if audit.get("method") not in accepted_audits:
        raise ValueError("Still thresholds must use a fixed train-only calibration audit")
    if bimanual:
        train_ids = set(manifest['train'])
        spacing = np.max([row['coordinate_spacing'] for row in manifest['episodes']
                          if row['id'] in train_ids], axis=0)
        expected_thresholds = dict(
            translation_m=float(2 * max(np.linalg.norm(spacing[:3]), np.linalg.norm(spacing[7:10]))),
            rotation_rad=float(2 * max(spacing[3:6].sum(), spacing[10:13].sum())))
        if (spacing.shape != (14,) or not np.isfinite(spacing).all() or np.any(spacing <= 0)
                or audit.get('calibration') != dict(max_coordinate_spacing=spacing.tolist(), ulp_multiplier=2)
                or audit.get('thresholds') != expected_thresholds):
            raise ValueError('Bimanual still calibration must match the train-only storage precision floor')
    for config_key, audit_key in (
        ("translation_still_threshold_m", "translation_m"),
        ("rotation_still_threshold_rad", "rotation_rad"),
    ):
        if config[config_key] != audit.get("thresholds", {}).get(audit_key):
            raise ValueError(f"Method {config_key} does not match the prepared train-set calibration")
    slots = statistics.get("num_transitions", 0) * 25
    train_audit = audit.get("train", {})
    for group in (("both_arms",) if bimanual else ("active", "inactive")):
        counts = train_audit.get(group, {})
        if counts.get("target_slots") != slots * (2 if bimanual else 1):
            raise ValueError("Still audit target-slot count does not match training windows")
    inactive_counts = train_audit.get("inactive", {})
    if not bimanual and (inactive_counts.get("translation_still") != slots
            or inactive_counts.get("rotation_still") != slots):
        raise ValueError("Calibrated still thresholds must label every training inactive-arm target still")
    config.update(statistics_sha256=digest(statistics_bytes), split_sha256=digest(manifest_bytes),
                  action_contract=statistics["action_contract"], action_bounds=statistics["action"],
                  dataset_name=manifest["dataset_name"])
    bounds = np.maximum(np.maximum(np.abs(statistics["action"]["min"]),
                                   np.abs(statistics["action"]["max"])), 1e-6)
    config["radii"] = {
        "translation_radius": float(max(np.linalg.norm(bounds[:3]), np.linalg.norm(bounds[7:10]))),
        "rotation_radius": float(max(np.linalg.norm(bounds[3:6]), np.linalg.norm(bounds[10:13]))),
    }
    config["loss"] = (
        "mean_direction_gripper_softce+mean_magnitude_expectation_mse+"
        "0.1_locality+normalized_action_mse+train_calibrated_no_motion_deadzone"
    )
    if float(action_loss_weight) != 1.0:
        config["loss"] = config["loss"].replace(
            "+normalized_action_mse+",
            f"+{float(action_loss_weight):g}_weighted_normalized_action_mse+")
    config["decoder"] = "net_l1_direction_mass_v3_train_calibrated_deadzone"
    if official:
        config["loss"] = "masked_fields_" + config["loss"] + "_upstream_1_over_t_weighted"
    return config
