"""Validate the accepted held Stack Cup / direct-handle-push Cabinet split."""
from collections import Counter

PROTOCOL = 'comb10_held_direct_handle_push_v5_all100_no_holdout_v1'
DATASET_NAME = 'native_robotwin_comb10_held_stack_cup_open_cabinet_direct_push_all100_aloha'
STACK_SOURCE = 'held_outer_cup_inward_stack_and_inward_slide_cabinet_v4'
OPEN_SOURCE = 'comb10_held_outer_to_inner_direct_closed_handle_push_v5'


def validate_manifest(manifest):
    rows = manifest['episodes']
    expected = {(target, left): 25 for target in ('stack', 'open') for left in (True, False)}
    if (manifest.get('training_protocol') != PROTOCOL or manifest.get('dataset_name') != DATASET_NAME
            or manifest.get('source_version') != 'held_direct_handle_push_v5'
            or manifest.get('task_mode') != 'alternating_single_arm'
            or manifest.get('components') or manifest['val']
            or manifest.get('excluded_evaluation_reference_episodes') != 0
            or len(rows) != 100 or len(manifest['train']) != 100
            or len(set(manifest['train'])) != 100
            or set(manifest['train']) != {row['id'] for row in rows}
            or len({row['numeric_id'] for row in rows}) != 100
            or Counter((row['target'], row['cups_left']) for row in rows) != expected
            or Counter(row['active_arm'] for row in rows) != {'left': 50, 'right': 50}):
        raise ValueError('Comb10 requires accepted held/direct-push all100, four balanced cells and zero holdout/OOD experts')
    for row in rows:
        if (row['active_arm'] != ('left' if row['cups_left'] == (row['target'] == 'stack') else 'right')
                or row['instruction'] != ('Stack cup.' if row['target'] == 'stack' else 'Open cabinet.')
                or row['source_protocol'] != (STACK_SOURCE if row['target'] == 'stack' else OPEN_SOURCE)
                or '/stack_cup_open_cabinet_held/direct_handle_push_v5/train/data/' not in row['hdf5']
                or row['windows'] != row['frames']-24 or row['windows'] <= 0):
            raise ValueError('Comb10 entry has an incorrect arm, prompt, source version or H25 window')
