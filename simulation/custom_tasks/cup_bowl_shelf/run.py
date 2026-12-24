"""Isolated expert runner: preview, pilot, paired collection and verification."""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib
import json
import os
import pickle
import shutil
import sys
import time

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=json_default) + '\n')
    temp.replace(path)


def configure_runtime(config):
    root = Path(config['runtime']['output_root']) / 'runtime'
    from custom_tasks.cup_bowl_shelf.prepare_runtime import prepare
    prepare(root, PROJECT)
    os.chdir(root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, config['runtime']['curobo_source'])
    import warp
    warp.torch = importlib.import_module('warp._src.torch')
    warp.config.kernel_cache_dir = str(root.parent / 'cache' / 'warp')
    import torch
    print(json.dumps({'runtime': str(root), 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES'),
                      'gpu': torch.cuda.get_device_name(0)}, ensure_ascii=False), flush=True)
    return root


def simulation_args(config, directory):
    args = copy.deepcopy(config['simulation'])
    robot_file = './assets/embodiments/aloha-agilex/'
    embodiment = yaml.safe_load(Path(robot_file, 'config.yml').read_text())
    for camera in embodiment['static_camera_list']:
        if camera['name'] == 'head_camera':
            camera['position'] = list(config['scene']['head_camera_position'])
            camera['forward'] = list(config['scene']['head_camera_forward'])
            camera['left'] = list(config['scene']['head_camera_left'])
    args.update(task_name=config['task_name'], task_config=config['protocol'],
                save_path=str(directory), left_robot_file=robot_file, right_robot_file=robot_file,
                left_embodiment_config=embodiment, right_embodiment_config=copy.deepcopy(embodiment),
                dual_arm_embodied=True, scene_config=copy.deepcopy(config['scene']),
                need_plan=True, save_data=False, eval_mode=False)
    return args


def snapshots(task, directory, prefix):
    import imageio.v2 as imageio
    obs = task.get_obs()
    directory.mkdir(parents=True, exist_ok=True)
    for name, camera in obs['observation'].items():
        if 'rgb' in camera:
            imageio.imwrite(directory / f'{prefix}_{name}.png', camera['rgb'])


def run_episode(task, config, directory, seed, target, episode_idx=0, record=False, preview=False, heartbeat=None):
    from custom_tasks.cup_bowl_shelf.protocol import paired_initial_error, instruction
    args = simulation_args(config, directory)
    started = time.monotonic()
    debug = 'pilot' in directory.parts
    if heartbeat:
        heartbeat('plan', seed, target)
    task.setup_demo(now_ep_num=episode_idx, seed=seed, target_category=target, **args)
    task.debug_directory = directory / 'preview' if debug else None
    initial = copy.deepcopy(task.initial_scene)
    if debug and not preview:
        snapshots(task, directory / 'preview', f'seed_{seed}_{target}_initial')
    if preview:
        snapshots(task, directory / 'preview', f'seed_{seed}_{target}_initial')
        result = {'seed': seed, 'target': target, 'initial_scene': initial, 'preview_only': True}
        write_json(directory / f'preview_{seed}_{target}.json', result)
        task.close_env()
        return result
    info = task.play_once()
    legal, excess = task.planned_joints_legal()
    result = {'seed': seed, 'target': target, 'episode_index': episode_idx,
              'initial_scene': initial, 'outcome': task.outcome(), 'plan_success': bool(task.plan_success),
              'joints_legal': bool(legal), 'joint_excess': float(excess),
              'seconds': time.monotonic() - started,
              'success': bool(task.plan_success and legal and task.check_success())}
    directory.mkdir(parents=True, exist_ok=True)
    if result['success']:
        task.save_traj_data(episode_idx)
        result['joint_path_file'] = str(directory / '_traj_data' / f'episode{episode_idx}.pkl')
    if debug:
        snapshots(task, directory / 'preview', f'seed_{seed}_{target}_final')
    task.close_env()
    if record and result['success']:
        if heartbeat:
            heartbeat('replay_rgb', seed, target)
        args.update(need_plan=False, save_data=True)
        task.setup_demo(now_ep_num=episode_idx, seed=seed, target_category=target, **args)
        replay_initial = copy.deepcopy(task.initial_scene)
        paths = task.load_tran_data(episode_idx)
        args.update(paths)
        task.set_path_lst(args)
        replay_info = task.play_once()
        replay_outcome = task.outcome()
        initial_error = paired_initial_error(initial, replay_initial)
        result['replay_initial_error'] = initial_error
        result['replay_outcome'] = replay_outcome
        result['success'] = bool(replay_outcome['success'] and initial_error < 1e-5)
        if result['success']:
            if heartbeat:
                heartbeat('encode_hdf5_video', seed, target)
            task.merge_pkl_to_hdf5_video(instructions=[instruction(target)])
            task.remove_data_cache()
            result['hdf5'] = str(directory / 'data' / f'episode_{episode_idx:07d}.hdf5')
            result['video'] = str(directory / 'video' / f'episode_{episode_idx:07d}.mp4')
            import h5py
            with h5py.File(result['hdf5'], 'a') as f:
                f.attrs['task_protocol'] = config['protocol']
                f.attrs['scene_seed'] = seed
                f.attrs['target_category'] = target
                f.attrs['simulator_timestep_seconds'] = float(task.scene.get_timestep())
                f.attrs['save_every_n_physics_steps'] = config['simulation']['save_freq']
                f.attrs['sampling_note'] = 'Native action boundaries add frames; frequency is a legacy field, not measured Hz.'
        task.close_env()
        if result['success']:
            from custom_tasks.cup_bowl_shelf.verify import verify_hdf5
            result['hdf5_check'] = verify_hdf5(result['hdf5'], target, decode_all=False)
    result['seconds'] = time.monotonic() - started
    write_json(directory / 'records' / f'episode_{episode_idx:07d}.json', result)
    print('EPISODE_RESULT ' + json.dumps(result, default=json_default), flush=True)
    return result


def source_identity(config):
    from custom_tasks.cup_bowl_shelf.protocol import sha256_file
    files = {str(p.relative_to(PROJECT)): sha256_file(p) for p in sorted(HERE.glob('*.py'))
             if not p.name.startswith('test_')}
    files['config.yaml'] = sha256_file(HERE / 'config.yaml')
    root = Path(config['runtime']['output_root'])
    native = json.loads((root / 'runtime' / 'source_manifest.json').read_text())
    assets = {}
    for category, model_id in [('021_cup', config['scene']['cup_model_id']), ('002_bowl', config['scene']['bowl_model_id'])]:
        base = Path(config['runtime']['assets']) / 'objects' / category
        for name in [f'model_data{model_id}.json', f'visual/base{model_id}.glb', f'collision/base{model_id}.glb']:
            path = base / name
            if path.is_file():
                assets[str(path)] = sha256_file(path)
    payload = {'config': config, 'task_sources': files, 'native_sources': native, 'assets': assets}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return digest, payload


def collect(task, config, identity, split='all', max_new_scenes=None):
    from custom_tasks.cup_bowl_shelf.protocol import paired_initial_error, build_manifests
    root = Path(config['runtime']['output_root'])
    state_path = root / 'collection_state.json'
    pairs_by_split = {}
    def heartbeat(phase, seed=None, target=None):
        write_json(state_path, {'status': 'running', 'phase': phase, 'split': current_split,
                               'seed': seed, 'target': target, 'worker_pid': os.getpid(),
                               'updated_unix': time.time(), 'identity': identity,
                               'accepted_scenes': {s: len(p) for s, p in pairs_by_split.items()}})
    new_count = 0
    for current_split in ('train', 'eval'):
        folder = root / 'expert_pool' / current_split
        index_path = folder / 'index.json'
        index = json.loads(index_path.read_text()) if index_path.is_file() else {'identity': identity, 'pairs': []}
        if index['identity'] != identity:
            raise RuntimeError('Source/config changed since accepted data; use a new version directory')
        pairs = index['pairs']
        pairs_by_split[current_split] = pairs
        goal = int(config['collection'][current_split + '_scenes'])
        assert len(pairs) <= goal and goal % 2 == 0
        if split not in ('all', current_split):
            continue
        for offset in range(config['collection']['max_attempts_per_split']):
            if len(pairs) == goal:
                break
            seed = config['collection'][current_split + '_seed_start'] + offset
            cup_left = seed % 2 == 0
            if sum(p['cup_on_left'] == cup_left for p in pairs) >= goal // 2:
                continue
            pair_path = folder / f'seed_{seed}' / 'pair.json'
            if pair_path.is_file():
                # Completed attempts, including rejected ones, are never retried.
                prior = json.loads(pair_path.read_text())
                if prior['identity'] != identity:
                    raise RuntimeError(f'Identity drift in {pair_path}')
                if prior['accepted'] and not any(p['seed'] == seed for p in pairs):
                    pairs.append(prior)
                    write_json(index_path, {'identity': identity, 'pairs': pairs})
                continue
            targets = {}
            for target in ('cup', 'bowl'):
                directory = pair_path.parent / target
                record_path = directory / 'records' / 'episode_0000000.json'
                if record_path.is_file():
                    result = json.loads(record_path.read_text())
                else:
                    record_rgb = bool(config['collection']['save_' + current_split + '_rgb'])
                    result = run_episode(task, config, directory, seed, target,
                                         record=record_rgb, heartbeat=heartbeat)
                targets[target] = result
            error = paired_initial_error(targets['cup']['initial_scene'], targets['bowl']['initial_scene'])
            accepted = all(t['success'] for t in targets.values()) and error < 1e-5
            pair = {'seed': seed, 'cup_on_left': cup_left, 'identity': identity,
                    'paired_initial_error': error, 'accepted': bool(accepted), 'targets': targets}
            write_json(pair_path, pair)
            if accepted:
                pairs.append(pair)
                write_json(index_path, {'identity': identity, 'pairs': pairs})
                new_count += 1
            heartbeat('pair_finished', seed)
            print(f'PAIR_PROGRESS {current_split} {len(pairs)}/{goal} seed={seed} accepted={accepted}', flush=True)
            if max_new_scenes is not None and new_count >= max_new_scenes:
                write_json(state_path, {'status': 'partial', 'identity': identity,
                                       'updated_unix': time.time(), 'accepted_scenes': {s: len(p) for s, p in pairs_by_split.items()}})
                return
        if len(pairs) != goal:
            raise RuntimeError(f'{current_split}: only {len(pairs)}/{goal} paired scenes after bounded attempts')
    if all(len(pairs_by_split[s]) == config['collection'][s + '_scenes'] for s in ('train', 'eval')):
        manifests = build_manifests(root, config, pairs_by_split, identity)
        write_json(state_path, {'status': 'collected_pending_full_verification', 'identity': identity,
                               'accepted_scenes': {s: len(p) for s, p in pairs_by_split.items()},
                               'updated_unix': time.time(), 'conditions': manifests})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['preview', 'pilot', 'collect', 'verify'])
    parser.add_argument('--config', type=Path, default=HERE / 'config.yaml')
    parser.add_argument('--seed', type=int, default=1000)
    parser.add_argument('--target', choices=['cup', 'bowl', 'both'], default='both')
    parser.add_argument('--split', choices=['train', 'eval', 'all'], default='all')
    parser.add_argument('--max-new-scenes', type=int)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    root = Path(config['runtime']['output_root'])
    root.mkdir(parents=True, exist_ok=True)
    if args.stage == 'verify':
        from custom_tasks.cup_bowl_shelf.verify import verify_complete
        identity, payload = source_identity(config)
        print(json.dumps(verify_complete(root, config, identity), indent=2))
        return
    configure_runtime(config)
    identity, payload = source_identity(config)
    from custom_tasks.cup_bowl_shelf.task import cup_bowl_shelf
    task = cup_bowl_shelf()
    if args.stage in ('preview', 'pilot'):
        seeds = [args.seed, args.seed + 1] if args.stage == 'pilot' and args.target == 'both' else [args.seed]
        for seed in seeds:
            results = []
            for i, target in enumerate(('cup', 'bowl') if args.target == 'both' else [args.target]):
                results.append(run_episode(task, config, root / 'pilot' / f'seed_{seed}', seed, target,
                                           episode_idx=i, record=args.stage == 'pilot', preview=args.stage == 'preview'))
            write_json(root / 'pilot' / f'{args.stage}_seed_{seed}.json', {'identity': identity, 'results': results})
            if args.stage == 'pilot' and not all(r['success'] for r in results):
                raise SystemExit('Pilot failed; inspect records before collection.')
    elif args.stage == 'collect':
        for seed in (config['collection']['pilot_seed_start'], config['collection']['pilot_seed_start'] + 1):
            pilot = json.loads((root / 'pilot' / f'pilot_seed_{seed}.json').read_text())
            if pilot['identity'] != identity or len(pilot['results']) != 2 or not all(r['success'] for r in pilot['results']):
                raise RuntimeError('Both left/right pilot pairs must pass with current sources/config before collection')
        frozen = root / 'frozen_sources' / 'identity.json'
        if frozen.exists():
            if json.loads(frozen.read_text())['identity'] != identity:
                raise RuntimeError('Refusing to mix data from different code/config versions')
        else:
            write_json(frozen, {'identity': identity, 'payload': payload})
            for p in HERE.iterdir():
                if p.suffix in ('.py', '.yaml', '.sh'):
                    shutil.copy2(p, frozen.parent / p.name)
        collect(task, config, identity, split=args.split, max_new_scenes=args.max_new_scenes)


if __name__ == '__main__':
    main()
