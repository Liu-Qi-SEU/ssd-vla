"""Validate the explicit 60-demonstration, 300-entry prior-shift protocol."""
from collections import Counter, defaultdict

PROTOCOL = 'pick_mug_bottle_minor_mug_1to9_project_prompt_v2'
DATASET_NAME = 'native_robotwin_pick_mug_bottle_prior_shift_all300_aloha'


def validate_manifest(manifest):
    rows = manifest['episodes']
    expected = {('mug', 'left'): 15, ('mug', 'right'): 15,
                ('bottle', 'left'): 135, ('bottle', 'right'): 135}
    if (manifest.get('training_protocol') != PROTOCOL
            or manifest.get('dataset_name') != DATASET_NAME
            or manifest.get('task_mode') != 'alternating_single_arm'
            or manifest.get('sampling_unit') != 'valid_action_window'
            or manifest.get('balance_weights') is not False
            or manifest.get('distinct_demonstrations') != 60
            or manifest.get('components') or manifest['val']
            or len(rows) != 300 or len(manifest['train']) != 300
            or len(set(manifest['train'])) != 300
            or {r['id'] for r in rows} != set(manifest['train'])
            or Counter((r['category'], r['side']) for r in rows) != expected
            or sum(r['windows'] for r in rows) != 21071
            or sum(r['windows'] for r in rows if r['category'] == 'mug') != 2126):
        raise ValueError('Pick Mug/Bottle requires all300 weighted entries from 60 demonstrations, 30:270 and no holdout')
    groups = defaultdict(list)
    for row in rows:
        if (row['active_arm'] != row['side']
                or row['instruction'] != 'pick ' + row['category']
                or row['windows'] != row['frames'] - 24
                or row['windows'] <= 0
                or '/pick_mug_bottle_prior_shift/accepted_20261207/train/data/' not in row['hdf5']):
            raise ValueError('Pick Mug/Bottle entry has an incorrect arm, prompt, H25 window or source')
        groups[row['numeric_id']].append(row)
    if len(groups) != 60:
        raise ValueError('Pick Mug/Bottle requires 60 distinct numeric demonstrations')
    sources = Counter()
    for group in groups.values():
        row = group[0]
        count = 1 if row['category'] == 'mug' else 9
        if (len(group) != count or sorted(r['repeat_index'] for r in group) != list(range(count))
                or any(any(r[k] != row[k] for k in (
                    'category', 'side', 'seed', 'normalized_file', 'hdf5_sha256',
                    'source_hdf5_sha256', 'instruction', 'frames', 'windows')) for r in group)):
            raise ValueError('Mug sources must occur once and Bottle sources nine times with identical content')
        sources[row['category'], row['side']] += 1
    if sources != {(category, side): 15 for category in ('mug', 'bottle') for side in ('left', 'right')}:
        raise ValueError('Each category/side must contain 15 independent demonstrations')
    ood = manifest.get('excluded_ood', {})
    if (ood != dict(condition='mug_only', seeds=list(range(923000, 923025)),
                    initial_states=25, expert_episodes=0)
            or {r['seed'] for r in rows} & set(ood['seeds'])):
        raise ValueError('The fixed 25 Mug-only OOD seeds must remain outside training')
