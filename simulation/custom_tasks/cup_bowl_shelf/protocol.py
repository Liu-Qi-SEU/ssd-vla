"""Deterministic paired-scene selection; independent of the simulator/GPU."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def instruction(target):
    if target not in ('cup', 'bowl'):
        raise ValueError(target)
    return f'Place the {target} on the shelf.'


def paired_initial_error(a, b):
    """Maximum pose error, treating q and -q as the same rotation."""
    import numpy as np
    errors = []
    for name in ('cup', 'bowl'):
        for field in ('position', 'quaternion'):
            x = np.asarray(a['objects'][name][field])
            y = np.asarray(b['objects'][name][field])
            error = np.max(np.abs(x - y))
            if field == 'quaternion':
                error = min(error, np.max(np.abs(x + y)))
            errors.append(float(error))
    for arm in ('left_ee', 'right_ee'):
        x, y = np.asarray(a[arm]), np.asarray(b[arm])
        errors.extend([float(np.max(np.abs(x[:3] - y[:3]))),
                       float(min(np.max(np.abs(x[3:] - y[3:])), np.max(np.abs(x[3:] + y[3:]))))])
    return max(errors)


def select_condition(pairs, cup_count, seed):
    """One trajectory per scene; category and position are stratified."""
    ordered = sorted(pairs, key=lambda p: p['seed'])
    if len({p['seed'] for p in ordered}) != len(ordered):
        raise ValueError('Duplicate scene seeds')
    if not 0 <= cup_count <= len(ordered):
        raise ValueError('Invalid Cup quota')
    groups = [[p for p in ordered if p['cup_on_left'] == side] for side in (True, False)]
    if len(groups[0]) != len(groups[1]):
        raise ValueError('Initial left/right strata must be balanced')
    rng = random.Random(seed)
    cup_seeds = set()
    for group, quota in zip(groups, [cup_count // 2, cup_count - cup_count // 2]):
        rng.shuffle(group)
        cup_seeds.update(p['seed'] for p in group[:quota])
    selected = []
    for index, pair in enumerate(ordered):
        target = 'cup' if pair['seed'] in cup_seeds else 'bowl'
        record = dict(pair['targets'][target])
        record.update(episode_index=index, seed=pair['seed'], cup_on_left=pair['cup_on_left'],
                      target=target, instruction=instruction(target))
        selected.append(record)
    counts = Counter(row['target'] for row in selected)
    assert counts['cup'] == cup_count and counts['bowl'] == len(pairs) - cup_count
    return selected


def build_manifests(root, config, pairs_by_split, identity):
    """Publish only complete, validated sets. Never turn partial data into 50 episodes."""
    from custom_tasks.cup_bowl_shelf.run import write_json
    root = Path(root)
    train, evaluation = pairs_by_split['train'], pairs_by_split['eval']
    assert len(train) == config['collection']['train_scenes']
    assert len(evaluation) == config['collection']['eval_scenes']
    assert not ({p['seed'] for p in train} & {p['seed'] for p in evaluation})
    manifests = {}
    for name, quota in config['datasets'].items():
        assert sum(quota.values()) == len(train)
        rows = select_condition(train, quota['cup'], config['collection']['seed'])
        target_dir = root / 'datasets' / name
        target_dir.mkdir(parents=True, exist_ok=True)
        for row in rows:
            source = Path(row['hdf5'])
            if not source.is_file():
                raise FileNotFoundError(source)
            link = target_dir / 'data' / f"episode_{row['episode_index']:07d}.hdf5"
            link.parent.mkdir(exist_ok=True)
            if link.is_symlink():
                if link.resolve() != source.resolve():
                    raise RuntimeError(f'Refusing to replace {link}')
            elif link.exists():
                raise RuntimeError(f'Refusing to replace {link}')
            else:
                link.symlink_to(source)
            row['dataset_hdf5'] = str(link)
        manifest = {'protocol': config['protocol'], 'identity': identity,
                    'condition': name, 'episode_count': len(rows), 'validation_count': 0,
                    'counts': dict(Counter(r['target'] for r in rows)), 'episodes': rows}
        write_json(target_dir / 'manifest.json', manifest)
        manifests[name] = manifest
    eval_rows = []
    for pair in sorted(evaluation, key=lambda p: p['seed']):
        for target in ('cup', 'bowl'):
            eval_rows.append(dict(pair['targets'][target], seed=pair['seed'], target=target,
                                  instruction=instruction(target), cup_on_left=pair['cup_on_left']))
    write_json(root / 'evaluation' / 'manifest.json', {
        'protocol': config['protocol'], 'identity': identity, 'scene_count': len(evaluation),
        'rollout_count': len(eval_rows), 'excluded_from_training': True, 'episodes': eval_rows})
    return {name: m['counts'] for name, m in manifests.items()}
