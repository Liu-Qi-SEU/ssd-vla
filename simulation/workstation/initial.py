"""Load only the state at policy handoff, without expert controls or pickle files."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import tarfile

from catalog import OOD
from ssd_paths import REPO, SCENES

HERE = Path(__file__).parent
CUTLERY = 'assets/custom_tasks/task3_held_cutlery_bowl_holder/assets'


@lru_cache(maxsize=1)
def knife_root():
    """Verify the bundled meshes against the scene release, with legacy offline fallbacks."""
    names = ['knife.glb', *(f'knife_collision_{i}.ply' for i in range(8))]
    manifest = SCENES / 'sources.json'
    try:
        expected = json.loads(manifest.read_text())['knife_external']['processed_files']
        digests = {name: expected[f'{CUTLERY}/{name}'] for name in names}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f'无法读取 Comb03 餐刀校验清单 {manifest}，请检查 SSD-VLA-RoboTwin 场景数据。') from exc

    def invalid_files(root):
        return [name for name, sha in digests.items() if not (root / name).is_file()
                or hashlib.sha256((root / name).read_bytes()).hexdigest() != sha]

    bundled = REPO / 'simulation/workstation/comb03-knife'
    problems = invalid_files(bundled)
    if not problems:
        return bundled
    dest = REPO / 'third_party/comb03-knife'
    for root in (SCENES / CUTLERY, dest):
        if not invalid_files(root):
            return root
    kit = REPO / 'comb03-knife.tar.gz'
    if not kit.is_file():
        raise ValueError(f'Comb03 餐刀文件缺失或校验失败（{bundled}）{", ".join(problems)}。'
                         '请在仓库根目录执行 git pull --ff-only，仍有问题请查看 deployment/WORKSTATION.md。')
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


@lru_cache(maxsize=1)
def id_initials():
    return json.loads((HERE / 'id_initials.json').read_text())


def reference(number, doc, row, index, seed):
    defaults = json.loads((HERE / 'initial.json').read_text())
    ref = defaults.get(str(number), {})
    ood = doc['split'] == 'OOD'
    if number == 3 and row['target'] == 'knife':
        knife_root()
    if number == 1:
        # The paired ID and OOD cases have identical layouts and change which object is placed.
        key = OOD['comb01'][row['pair']]
        ref = {**ref, **handoffs()[key][index]}
        if set(ref['objects']) != set(row['pair'].split('_')):
            raise ValueError('Mismatched held pair')
    elif number == 2:
        ref = dict(seed=seed, poses=row['initial_object_poses'], geometry=ref['geometry'])
    elif number == 3 and ood and row['target'] == 'knife':
        ref = dict(geometry=ref['geometry'], seed=row['seed'], robot={'qpos': row['initial_qpos']},
                   objects=row['actual']['objects'], supports=row['actual']['supports'])
        holder = ref['geometry']['holder']
        factor = row['holder_horizontal_scale']
        holder['scale'] = [x * m for x, m in zip(holder['scale'], (factor, 1, factor))]
        holder['offset'] = [x * m for x, m in zip(holder['offset'], (factor, factor, 1))]
    elif number == 4 and ood:
        ref = dict(seed=seed, geometry=defaults['2']['geometry'])
    elif number in (3, 4, 5, 6):
        scenes = handoffs() if ood else id_initials()
        ref = {**ref, **scenes[doc['name']][index]}
        if number in (5, 6):
            ref['geometry']['plate'] = defaults['2']['geometry']['plate']
    if ref and ref['seed'] != seed:
        raise ValueError(f'Initial state and release seeds differ for {doc["name"]} index {index}')
    return ref
