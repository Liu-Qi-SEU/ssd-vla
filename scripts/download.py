#!/usr/bin/env python3
"""Download and verify SSD-VLA files without loading model tensors."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

LOCKS = Path(__file__).resolve().parents[1] / 'configs/distribution'
BASE_REV = 'd7f77982f5511ff8abffd90e436b2813a4feb414'
TASKS = [f'comb{i:02d}' for i in range(1, 11)]


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def checked(path, expected):
    if not path.is_file() or sha256(path) != expected:
        raise ValueError(f'Missing or wrong SHA-256: {path}')


def restore_lfs(root, key, offline):
    """A completed Git checkout can still contain small LFS pointer files."""
    path = root / key
    if not (root / '.git').exists():
        return
    if path.is_file():
        if path.stat().st_size > 1024 or not path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1'):
            return
    elif not subprocess.run(['git', '-C', str(root), 'ls-files', '--', key], capture_output=True).stdout:
        return
    print(f'正在补齐 Git LFS 文件：{key}', flush=True)
    cmd = ['git', '-C', str(root), 'lfs']
    args = ['checkout', '--', key] if offline else ['pull', '--include=' + key, '--exclude=']
    result = subprocess.run(cmd + args, capture_output=True)
    if result.returncode or not path.is_file() or (
            path.stat().st_size <= 1024 and path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1')):
        raise ValueError(f'{path} 尚未下载完整。请检查 Git LFS、网络或离线文件。')


def fetch(root, repo, tasks, args):
    name = repo.split('/')[-1]
    dataset = name in ('SSD-VLA-RoboTwin', 'SSD-VLA-Trajectories')
    suffix = '.5000' if name == 'SSD-VLA-Comb' and args.step == 5000 else ''
    for line in (LOCKS / (name + suffix + '.sha256')).read_text().splitlines():
        expected, key = line.split('  ', 1)
        top = key.split('/')[0]
        if top in TASKS and top not in tasks:
            continue
        if name == 'SSD-VLA-Trajectories' and key.endswith('raw.tar') and not args.raw:
            continue
        path = root / key
        restore_lfs(root, key, args.offline)
        refresh = (args.refresh_scenes and name == 'SSD-VLA-RoboTwin' and
                   path.is_file() and sha256(path) != expected)
        if (refresh or not path.is_file()) and not args.offline:
            from modelscope.hub.file_download import dataset_file_download, model_file_download
            download = dataset_file_download if dataset else model_file_download
            revision = BASE_REV if name == 'Dream-VL-7B' else 'master'
            if refresh:
                # Verify before replacing a stale scene, including SDK-cached files.
                with tempfile.TemporaryDirectory(dir=root) as tmp:
                    download(repo, key, revision=revision, local_dir=tmp)
                    checked(Path(tmp) / key, expected)
                    os.replace(Path(tmp) / key, path)
            else:
                download(repo, key, revision=revision, local_dir=str(root))
        if path.is_file() and path.stat().st_size > 1024 ** 3:
            print(f'校验 {path.name} …', flush=True)
        checked(path, expected)
    if name == 'SSD-VLA-Comb':
        index = 'supplement_index.json' if suffix else 'model_index.json'
        manifest = json.loads((root / index).read_text())
        if manifest['revision'] != BASE_REV:
            raise ValueError('Wrong backbone revision')
        for task in tasks:
            row, = [r for r in manifest['models'] if r['task'] == task]
            if row['step'] != args.step or row['checkpoint'] != f'{task}/step{args.step}':
                raise ValueError(f'Wrong checkpoint for {task}')
    print(f'Checks passed: {root}', flush=True)


def materialize(folder, base, backend):
    deps = json.loads((folder / 'dependencies.json').read_text())
    for kind, root in [('base', base), ('dream_vlx', backend)]:
        for name, expected in deps[kind].items():
            src = root / name
            checked(src, expected)
            dst = folder / src.name
            if not dst.exists():
                shutil.copyfile(src, dst)
            checked(dst, expected)
    print(f'Checkpoint ready: {folder}')


def unpack(root):
    files = json.loads((root / 'overlay.json').read_text())
    with tarfile.open(root / 'overlay.tar', 'r:') as tar:
        for member in tar:
            path = root / member.name
            if not member.isfile() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(member.name)
            expected = files.pop(member.name)
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, path.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
            checked(path, expected)
    if files:
        raise ValueError('Incomplete overlay')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS + ['all'], default='all')
    parser.add_argument('--step', type=int, choices=(5000, 10000), default=10000,
                        help='Checkpoint step. Step 5000 is available for comb08 and comb10 only.')
    parser.add_argument('--refresh-scenes', action='store_true',
                        help='Replace mismatched indexed scene files after checking the new hashes')
    parser.add_argument('--root', type=Path, default=Path('data'))
    parser.add_argument('--base', type=Path, help='Existing base model or download destination')
    parser.add_argument('--backend', type=Path, default=os.getenv('DREAM_VLX_ROOT'))
    parser.add_argument('--offline', action='store_true', help='Verify existing files without networking')
    for flag in ['models', 'simulation', 'training', 'raw', 'all']:
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    tasks = TASKS if args.task == 'all' else [args.task]
    if args.refresh_scenes and (args.offline or not (args.simulation or args.all)):
        parser.error('--refresh-scenes requires an online --simulation or --all download')
    if args.step == 5000 and (not (args.models or args.all) or args.task not in ('comb08', 'comb10')):
        parser.error('--step 5000 requires --models or --all and --task comb08 or comb10')
    if not any((args.models, args.simulation, args.training, args.raw, args.all)):
        parser.error('Select --models, --simulation, --training, --raw or --all')
    if args.all or args.models:
        if not args.backend:
            parser.error('Set DREAM_VLX_ROOT or --backend to the Dream-VLX checkout')
        base = args.base or args.root / 'Dream-VL-7B'
        fetch(base, 'Dream-org/Dream-VL-7B', tasks, args)
        root = args.root / 'SSD-VLA-Comb'
        fetch(root, 'Shuqiliu/SSD-VLA-Comb', tasks, args)
        for task in tasks:
            materialize(root / task / f'step{args.step}', base, args.backend)
    if args.simulation or args.all:
        root = args.root / 'SSD-VLA-RoboTwin'
        fetch(root, 'Shuqiliu/SSD-VLA-RoboTwin', tasks, args)
        unpack(root)
    if args.raw or args.training or args.all:
        args.raw = args.raw or args.all
        fetch(args.root / 'SSD-VLA-Trajectories', 'Shuqiliu/SSD-VLA-Trajectories', tasks, args)


if __name__ == '__main__':
    main()
