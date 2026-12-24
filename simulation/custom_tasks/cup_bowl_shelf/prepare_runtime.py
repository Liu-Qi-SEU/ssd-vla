"""Create a private source overlay without editing shared RoboTwin/assets."""
import ssd_paths as paths
from pathlib import Path
import argparse
import hashlib
import json
import shutil


def prepare(root: Path, project: Path):
    root.mkdir(parents=True, exist_ok=True)
    existing = root / 'source_manifest.json'
    if existing.is_file():
        manifest = json.loads(existing.read_text())
        for name, digest in manifest.items():
            path = root / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'Private runtime changed: {path}; refusing mixed-source collection')
        return {'runtime': str(root), 'source_files': len(manifest), 'reused_frozen_overlay': True}
    source = project / 'RoboTwin'
    for name in ['envs', 'env_cfg']:
        shutil.copytree(source / name, root / name, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns('curobo', '__pycache__', '*.pyc', '.git'))
    # The native HDF5 writer imports data.decode_image_bit as a Python package.
    # Copy code only; never link this writable directory to an existing dataset.
    (root / 'data').mkdir(exist_ok=True)
    (root / 'data' / '__init__.py').touch()
    for p in (source / 'data').glob('*.py'):
        shutil.copy2(p, root / 'data' / p.name)
    links = {'assets': paths.ROBOTWIN / 'assets',
             'envs/curobo': paths.ROBOTWIN / 'envs/curobo',
             'description': source / 'description', 'scripts': source / 'scripts'}
    for name, target in links.items():
        p = root / name
        if p.is_symlink():
            if p.resolve() != target.resolve():
                raise RuntimeError(f'Unexpected existing link: {p}')
        elif p.exists():
            raise RuntimeError(f'Refusing to replace existing path: {p}')
        else:
            p.symlink_to(target, target_is_directory=True)
    manifest = {}
    for p in sorted((root / 'envs').rglob('*.py')):
        if 'curobo' not in p.relative_to(root).parts:
            manifest[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    (root / 'source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return {'runtime': str(root), 'source_files': len(manifest), 'assets': str(links['assets'])}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, Path(__file__).resolve().parents[2]), indent=2))
