"""Load only the state at policy handoff, without expert controls or pickle files."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tarfile

from ssd_paths import REPO, SCENES

HERE = Path(__file__).parent
CUTLERY = 'assets/custom_tasks/task3_held_cutlery_bowl_holder/assets'


@lru_cache(maxsize=1)
def knife_root():
    """Use the user's own verified files or import the nine members of an offline kit."""
    expected = json.loads((SCENES / 'sources.json').read_text())['knife_external']['processed_files']
    names = ['knife.glb', *(f'knife_collision_{i}.ply' for i in range(8))]
    digests = {name: expected[f'{CUTLERY}/{name}'] for name in names}
    dest = REPO / 'third_party/comb03-knife'
    for root in (SCENES / CUTLERY, dest):
        if all((root / n).is_file() and hashlib.sha256((root / n).read_bytes()).hexdigest() == sha
               for n, sha in digests.items()):
            return root
    kit = REPO / 'comb03-knife.tar.gz'
    if not kit.is_file():
        raise ValueError(f'Comb03 exclude_blue 需要独立餐刀资产。请将 comb03-knife.tar.gz 放在 {REPO}，'
                         '详见 deployment/WORKSTATION.md。')
    with tarfile.open(kit, 'r:gz') as archive:
        files = {}
        for member in archive:
            if (not member.isfile() or member.name not in digests or member.size > 2_000_000
                    or member.name in files):
                raise ValueError(f'Unexpected file in {kit}')
            data = archive.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != digests[member.name]:
                raise ValueError(f'Invalid Comb03 asset: {member.name}')
            files[member.name] = data
    if files.keys() != digests.keys():
        raise ValueError(f'Incomplete asset kit: {kit}')
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (dest / name).write_bytes(data)
    return dest


@lru_cache(maxsize=1)
def handoffs():
    return json.loads((HERE / 'handoffs.json').read_text())


def reference(number, doc, row, index, seed):
    defaults = json.loads((HERE / 'initial.json').read_text())
    ref = defaults.get(str(number), {})
    if doc['split'] == 'OOD':
        if number == 3 and row['target'] == 'knife':
            knife_root()
            ref = dict(geometry=ref['geometry'], seed=row['seed'], robot={'qpos': row['initial_qpos']},
                       objects=row['actual']['objects'], supports=row['actual']['supports'])
            holder = ref['geometry']['holder']
            factor = row['holder_horizontal_scale']
            holder['scale'] = [x * m for x, m in zip(holder['scale'], (factor, 1, factor))]
            holder['offset'] = [x * m for x, m in zip(holder['offset'], (factor, factor, 1))]
        elif number in (1, 3, 5, 6):
            ref = {**ref, **handoffs()[doc['name']][index]}
            if number in (5, 6):
                ref['geometry']['plate'] = defaults['2']['geometry']['plate']
            if number == 1 and set(ref['objects']) != set(row['pair'].split('_')):
                raise ValueError('Mismatched held pair')
        elif number == 2:
            ref = dict(seed=seed, poses=row['initial_object_poses'], geometry=ref['geometry'])
        elif number == 4:
            ref = dict(seed=seed, geometry=defaults['2']['geometry'])
    if ref and ref['seed'] != seed:
        raise ValueError(f'Initial state and release seeds differ for {doc["name"]} index {index}')
    return ref
