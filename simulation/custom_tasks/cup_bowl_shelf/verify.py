"""Read back native HDF5, image codec, joint paths and paired scene manifests."""
import json
from pathlib import Path
import pickle
import sys

import h5py
import numpy as np

from custom_tasks.cup_bowl_shelf.protocol import instruction, paired_initial_error, sha256_file


def verify_hdf5(path, target, decode_all=True):
    runtime = Path(__file__).resolve().parents[2] / 'RoboTwin'
    sys.path.insert(0, str(runtime))
    from data.decode_image_bit import decode_image_bit, _has_rgb_marker
    path = Path(path)
    with h5py.File(path, 'r') as f:
        text = f['instructions'][()]
        if isinstance(text, bytes):
            text = text.decode()
        assert json.loads(text) == [instruction(target)], (path, text)
        required = {'left_arm_joint_states': 6, 'right_arm_joint_states': 6,
                    'left_ee_joint_states': 1, 'right_ee_joint_states': 1,
                    'left_ee_poses': 7, 'right_ee_poses': 7}
        frames = len(f['state/right_ee_poses'])
        assert frames > 25, (path, frames)
        for group in ('state', 'action'):
            for field, width in required.items():
                a = f[f'{group}/{field}'][:]
                assert a.shape == (frames, width), (path, group, field, a.shape)
                assert np.isfinite(a).all(), (path, group, field)
                if field.endswith('_poses'):
                    assert np.allclose(np.linalg.norm(a[:, 3:], axis=1), 1, atol=1e-3)
                if field.endswith('ee_joint_states'):
                    assert a.min() >= -0.05 and a.max() <= 1.05
        for field in required:
            assert np.allclose(f[f'state/{field}'][1:], f[f'action/{field}'][:-1], atol=1e-6)
        cameras = {}
        for name in ('cam_head', 'cam_left_wrist', 'cam_right_wrist'):
            node = f[f'vision/{name}']
            colors = node['colors']
            assert len(colors) == frames
            expected = tuple(node['shape'][:])
            ids = range(frames) if decode_all else sorted({0, frames // 2, frames - 1})
            for i in ids:
                encoded = colors[i]
                assert _has_rgb_marker(encoded), (path, name, i, 'missing RGB marker')
                decoded = decode_image_bit(encoded)
                assert decoded.shape == expected and decoded.dtype == np.uint8
            cameras[name] = {'shape': expected, 'frames': frames, 'decoded': len(ids)}
    return {'path': str(path), 'sha256': sha256_file(path), 'frames': frames, 'cameras': cameras,
            'instruction': instruction(target), 'verified': True}


def verify_joint_path(path):
    with Path(path).open('rb') as f:
        paths = pickle.load(f)
    counts = {}
    for key in ('left_joint_path', 'right_joint_path'):
        assert key in paths
        counts[key] = len(paths[key])
        for segment in paths[key]:
            assert segment['status'] == 'Success'
            p, v = np.asarray(segment['position']), np.asarray(segment['velocity'])
            assert p.ndim == 2 and p.shape[-1] == 6 and p.shape == v.shape and len(p) > 0
            assert np.isfinite(p).all() and np.isfinite(v).all()
    assert counts['right_joint_path'] > 0
    return {'path': str(path), 'sha256': sha256_file(path), 'segments': counts, 'verified': True}


def verify_complete(root, config, identity):
    from custom_tasks.cup_bowl_shelf.run import write_json
    root = Path(root)
    results = {'identity': identity, 'splits': {}, 'errors': []}
    seeds_by_split = {}
    for split in ('train', 'eval'):
        index = json.loads((root / 'expert_pool' / split / 'index.json').read_text())
        pairs = index['pairs']
        assert len(pairs) == config['collection'][split + '_scenes']
        assert index['identity'] == identity
        assert sum(p['cup_on_left'] for p in pairs) * 2 == len(pairs)
        seeds_by_split[split] = {p['seed'] for p in pairs}
        assert len(seeds_by_split[split]) == len(pairs)
        checks = []
        for pair in pairs:
            a, b = [pair['targets'][name] for name in ('cup', 'bowl')]
            assert paired_initial_error(a['initial_scene'], b['initial_scene']) < 1e-5
            for target, record in pair['targets'].items():
                assert record['success'] and record['target'] == target
                assert record['outcome']['success']
                joint = verify_joint_path(record['joint_path_file'])
                check = {'seed': pair['seed'], 'target': target, 'joint_path': joint}
                if split == 'train':
                    assert record['replay_outcome']['success']
                    assert record['replay_initial_error'] < 1e-5
                    check['hdf5'] = verify_hdf5(record['hdf5'], target)
                checks.append(check)
        results['splits'][split] = {'scene_count': len(pairs), 'experts': len(checks), 'checks': checks}
    assert not seeds_by_split['train'].intersection(seeds_by_split['eval'])
    for name, quota in config['datasets'].items():
        manifest = json.loads((root / 'datasets' / name / 'manifest.json').read_text())
        rows = manifest['episodes']
        assert len(rows) == sum(quota.values()) == 50
        assert {r['seed'] for r in rows} == seeds_by_split['train']
        assert manifest['counts'] == quota
        assert manifest['validation_count'] == 0 and manifest['identity'] == identity
        assert len(list((root / 'datasets' / name / 'data').glob('*.hdf5'))) == 50
        for row in rows:
            assert Path(row['dataset_hdf5']).resolve() == Path(row['hdf5']).resolve()
            assert row['instruction'] == instruction(row['target'])
    evaluation = json.loads((root / 'evaluation' / 'manifest.json').read_text())
    assert len(evaluation['episodes']) == 200 and evaluation['excluded_from_training']
    results['verified'] = True
    write_json(root / 'verification.json', results)
    return {'verified': True, 'train_experts': 100, 'eval_reference_experts': 200,
            'conditions': {name: dict(quota) for name, quota in config['datasets'].items()}}
