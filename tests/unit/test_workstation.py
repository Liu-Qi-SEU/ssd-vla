"""Exercise the workstation CLI and observation loop without GPU or model files."""
import hashlib
from contextlib import contextmanager
import io
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_workstation_menu_and_batch(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    parse = runpy.run_path(str(ROOT / 'scripts/workstation.py'))['parse_args']
    monkeypatch.setattr(sys, 'stdin', io.StringIO('5\n'))
    menu = parse(['run', '-c', '4', '-e', '8', '-m', '20'])
    direct = parse(['run', '--task', 'comb05', '--inference-steps', '4',
                    '--exec-steps', '8', '--max-steps', '20'])
    for args in (menu, direct):
        assert args.tasks == ['comb05']
        assert (args.calls, args.execution_horizon, args.max_steps) == (4, 8, 20)
    batch = parse(['run', '--all'])
    assert batch.tasks == [f'comb{i:02d}' for i in range(1, 11)]
    assert (batch.calls, batch.execution_horizon, batch.max_steps) == (2, 25, None)
    for invalid in [['--step','5000'], ['-c','251'], ['-e','26'], ['-m','0'], ['-t','2']]:
        with pytest.raises(SystemExit) as error:
            parse(['run', '--all', *invalid])
        assert error.value.code == 2


def test_comb10_ood_batch_and_interruption(monkeypatch, tmp_path):
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    parse, run = launcher['parse_args'], launcher['run_batch']
    for invalid in (['--all', '--ood', 'both'], ['-t', '1', '--ood', 'open'],
                    ['-t', '10', '-n', '25'], ['-t', '10', '--ood', 'stack', '-n', '0'],
                    ['-t', '10', '--ood', 'stack', '-n', '101']):
        with pytest.raises(SystemExit):
            parse(['run', *invalid])
    started, cases = [], []

    @contextmanager
    def service(task, folder, args):
        started.append(task)
        yield None

    def simulate(task, folder, args, session, *, target, pair):
        if pair == 2 and target == 'open':
            raise RuntimeError('sim stopped')
        cases.append((target, pair))
        return folder / target / str(pair) / 'head.mp4', dict(steps=50, success=pair == 0)

    monkeypatch.setitem(run.__globals__, 'policy', service)
    monkeypatch.setitem(run.__globals__, 'episode', simulate)
    with pytest.raises(RuntimeError, match='sim stopped'):
        run(tmp_path, parse(['run', '-t', '10', '--ood', 'both', '--episodes', '25']))
    assert started == ['comb10']
    assert cases == [('stack', 0), ('open', 0), ('stack', 1), ('open', 1), ('stack', 2)]
    result = (tmp_path / 'README.md').read_text()
    assert 'stack · 完成 3/25 场 · 成功 1/3' in result
    assert 'open · 完成 2/25 场 · 成功 1/2' in result
    assert '[视频](stack/2/head.mp4)' in result


@pytest.mark.parametrize('mode', ['id', 'custom-scored', 'custom-observe'])
@pytest.mark.parametrize('horizon,limit,success_at,observations,frames', [
    (7, 17, None, [0, 7, 14], [0, 5, 10, 15, 17]),
    (1, 5, None, [0, 1, 2, 3, 4], [0, 5]),
    (25, 3, None, [0], [0, 3]),
    (7, 100, 10, [0, 7], [0, 5, 10, 10, 10, 10]),
    (7, 100, 7, [0], [0, 5, 7, 7, 7, 7]),
    (7, 9, 9, [0, 7], [0, 5, 9, 9, 9, 9]),
])
def test_replan_from_current_state_and_keep_video_clock(monkeypatch, tmp_path, mode, horizon, limit, success_at,
                                                        observations, frames):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    import workstation_rollout as sim

    controls, requests, recorded = [], [], []
    options = {}
    scoring = mode != 'custom-observe'
    monkeypatch.delenv('SSD_VLA_PROMPT_ID', raising=False)
    if mode != 'id':
        options = dict(ood_target='right_plate', index=4)
        plan = dict(conditions={'comb05': ['right_plate']}, indices={'comb05': [4]},
                    scored=scoring, prompts=['请把盘子放下。'])
        (tmp_path / 'plan.json').write_text(json.dumps(plan))
        monkeypatch.setenv('SSD_VLA_WORKSTATION', '1')
        monkeypatch.setenv('SSD_VLA_PROMPT_ID', '1')
    if not scoring:
        observations = list(range(0, limit, horizon))
        frames = [*range(0, limit, 5), limit]

    class World:
        prompt, seed, initial_drift, skips = 'Test', 1, 0, [0, 0]
        arm = 1
        doc = dict(name='test', max_control_steps=600, success_criterion='test')
        outcome = SimpleNamespace(ticks=0, metrics={})

        def rgb(self, all_views):
            return [np.array([len(controls)], dtype=np.uint8)] * (3 if all_views else 1)

        def state(self):
            return [len(controls)]

        def snapshot(self):
            return dict(step=len(controls))

        def control(self, action, *, scored):
            assert scored is scoring
            controls.append(int(action[0]))
            if not scored:
                return None
            self.outcome.ticks += 10
            return len(controls) == success_at

    def request(port, method, payload=None):
        if method == 'GET':
            return dict(task='comb05', tag='ssd_vla_comb05_10000', checkpoint='test')
        header, images = payload.split(b'\n', 1)
        req = json.loads(header)
        assert req['prompt'] == ('Test' if mode == 'id' else '请把盘子放下。')
        start = req['state'][0]
        assert images == bytes([start] * 3) and req['calls'] == 3
        requests.append(start)
        actions = [[start * 100 + i] * 16 for i in range(25)]
        return dict(request=req, tag=req['tag'], sha256=hashlib.sha256(images).hexdigest(),
                    native=dict(checkpoint='test'), output=actions)

    video = SimpleNamespace(write=lambda rgb: recorded.append(int(rgb[0])),
                            close=lambda: None, verify=lambda: None, frames=len(frames))
    monkeypatch.setitem(sys.modules, 'workstation.world', SimpleNamespace(World=lambda *args: World()))
    monkeypatch.setattr(sim, 'EpisodeVideo', lambda *args: video)
    monkeypatch.setattr(sim, 'RUNS', tmp_path)
    monkeypatch.setattr(sim, 'request', request)
    sim.rollout(SimpleNamespace(task='comb05', port=8988, step=10000, calls=3,
                                execution_horizon=horizon, max_steps=limit, **options))
    assert requests == observations
    end_step = success_at if scoring and success_at else limit
    receipt, = tmp_path.rglob('receipt.json')
    result = json.loads(receipt.read_text())
    if mode != 'id':
        assert 'prompt-01' in receipt.parts and result['prompt_id'] == 1
        assert result['original_prompt'] == 'Test' and result['prompt'] == '请把盘子放下。'
    assert result['scored'] is scoring
    assert result['success'] is (bool(success_at) if scoring else None)
    assert result['stop_reason'] == ('success' if scoring and success_at else 'step_limit')
    if not scoring:
        assert result['outcome'] is None and result['success_criterion'] is None
    assert result['steps'] == len(controls) == end_step
    assert result['physics_steps'] == end_step * 10
    for start, end in zip(observations, observations[1:] + [end_step]):
        assert controls[start:end] == list(range(start * 100, start * 100 + end - start))
    assert recorded == frames


@pytest.mark.parametrize('split,counts', [('id', [3, 2, 3, 1, 3, 3, 1, 2, 2, 2]),
                                          ('ood', [3, 1, 2, 1, 1, 7, 1, 1, 1, 2])])
def test_all_routes_serially_and_scores_separately(monkeypatch, tmp_path, split, counts):
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    parse, run = launcher['parse_args'], launcher['run_batch']
    flag, total = '--' + split, sum(counts) * 25
    args = parse(['run', '--all', flag, '-n', '25', '-c', '2'])
    assert args.split == split.upper() and args.calls == 2
    assert [len(v) for v in args.conditions.values()] == counts
    assert parse(['run', '-t', '6', flag, 'all']).conditions['comb06'] == args.conditions['comb06']
    key = 'knife_to_bowl' if split == 'id' else 'fork'
    assert parse(['run', '-t', '3', flag, key]).conditions == {'comb03': (key,)}
    assert parse(['run', '-t', '10', flag, 'both', '-n', '100']).episodes == 100
    for opts in (['-t', '8', flag, '-n', '26'], ['--all', flag, 'stack'],
                 ['-t', '3', flag, 'left_shelf'], ['--all', flag, '-n', '26']):
        with pytest.raises(SystemExit):
            parse(['run', *opts])
    active, started, seen = [], [], set()

    @contextmanager
    def service(task, folder, args):
        assert not active
        started.append(task)
        active.append(task)
        yield task
        active.pop()

    def simulate(task, folder, args, session, *, target, pair):
        assert [session] == active == [task]
        key = (task, target, pair)
        assert key not in seen
        seen.add(key)
        correct = target != 'bowl_right'
        choice = dict(correct=correct, status='correct' if correct else 'wrong')
        return folder / task / target / str(pair) / 'head.mp4', dict(
            steps=50, success=target == 'left_shelf', outcome=dict(selection=choice))

    monkeypatch.setitem(run.__globals__, 'policy', service)
    monkeypatch.setitem(run.__globals__, 'episode', simulate)
    run(tmp_path, args)
    assert not active and started == args.tasks and len(seen) == total
    plan = json.loads((tmp_path / 'plan.json').read_text())
    assert plan['split'] == args.split and plan['total'] == total and plan['scored']
    assert all(indices == list(range(25)) for indices in plan['indices'].values())
    report = (tmp_path / 'README.md').read_text()
    assert report.count('[视频]') == total and f'SSD-VLA {args.split} ·' in report
    if split == 'id':
        assert 'bowl_left · 完成 25/25 场 · 成功 0/25（0.0%） · 选对 25/25' in report
        assert 'bowl_right · 完成 25/25 场 · 成功 0/25（0.0%） · 选对 0/25' in report
        assert 'plate_left · 完成 25/25 场 · 成功 0/25（0.0%） · 选对 25/25' in report
        return
    assert 'right_plate · 完成 25/25 场 · 成功 0/25（0.0%） · 选对 25/25' in report
    assert 'left_shelf · 完成 25/25 场 · 成功 25/25' in report
    assert 'right_shelf · 完成 25/25 场 · 成功 0/25' in report


def test_id_modes_and_released_initials(monkeypatch):
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    parse, catalog = launcher['parse_args'], launcher['catalog']
    from workstation.initial import id_initials
    assert parse(['run', '--all']).split is None
    assert parse(['run', '--model', '9', '--id', 'bottle', '--index', '24']).indices == {'comb09': [24]}
    for opts in (['--ood'], ['--index', '25'], ['-p', 'Test'], ['--score-scene'], ['fork']):
        with pytest.raises(SystemExit):
            parse(['run', '-t', '3', '--id', *opts])
    snapshots = id_initials()
    assert set(snapshots) == {name for n in (3, 4, 5, 6) for name in catalog.ID[f'comb{n:02d}'].values()}
    for name, rows in snapshots.items():
        assert len(rows) == len({row['seed'] for row in rows}) == 25
        for row in rows:
            if name.startswith('id_c3'):
                assert len(row['robot']['qpos']) == len(row['robot']['joint_drive_targets']) == 38
            elif name.startswith('id_c4'):
                assert len(row['poses']['cola_bottle']) == 4
            else:
                assert len(row['left_joints']) == len(row['right_joints']) == 6


def test_paired_conditions_route_by_split(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    import catalog
    monkeypatch.setattr(catalog, 'SCENES', tmp_path)
    task, target = 'comb01', 'cup_bowl'
    entries = []
    (tmp_path / task).mkdir()
    for split, groups, prompt in [('ID', catalog.ID, 'Place the cup.'), ('OOD', catalog.OOD, 'Place the bowl.')]:
        name = groups[task][target]
        entry = dict(file=f'{task}/{name}.json', name=name, split=split, comb=1,
                     case_count=25, action_chunk=25, execution_horizon=25, max_control_steps=1000)
        entries.append(entry)
        rows = [dict(seed=932000 + i, prompt=prompt) for i in range(25)]
        (tmp_path / entry['file']).write_text(json.dumps(dict(entry, cases=rows)))
    (tmp_path / 'tasks.json').write_text(json.dumps(dict(conditions=entries)))
    catalog.definition.cache_clear()
    try:
        assert catalog.scene(task, target, 24, 'ID')[2:] == (932024, 'Place the cup.')
        assert catalog.scene(task, target, 24, 'OOD')[2:] == (932024, 'Place the bowl.')
        allowed = catalog.allowed(task, [target], split='ID')
        assert len(allowed) == 25 and allowed.isdisjoint(catalog.allowed(task, [target]))
    finally:
        catalog.definition.cache_clear()


def test_released_ood_handoffs(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    import catalog
    from workstation.initial import handoffs
    held = handoffs()
    assert set(held) == {name for task in ('comb01', 'comb03', 'comb05', 'comb06')
                         for key, name in catalog.OOD[task].items() if key != 'exclude_blue'}
    for key, rows in held.items():
        assert len(rows) == len({row['seed'] for row in rows}) == 25
        for row in rows:
            if key.startswith('ood_c3'):
                assert len(row['robot']['qpos']) == len(row['robot']['joint_drive_targets']) == 38
            else:
                assert len(row['left_joints']) == len(row['right_joints']) == 6
            if key.startswith('ood_c1'):
                assert sorted(obj['position'][0] < 0 for obj in row['objects'].values()) == [False, True]
    shelves = catalog.OOD['comb06']
    assert held[shelves['left_shelf']] == held[shelves['right_shelf']]


def test_ood_request_allowlist_uses_release_order(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    import catalog
    monkeypatch.setattr(catalog, 'SCENES', tmp_path)
    task, target = 'comb02', 'drinking'
    name = catalog.OOD[task][target]
    entry = dict(file=f'{task}/{name}.json', name=name, split='OOD', comb=2,
                 case_count=25, action_chunk=25, execution_horizon=25, max_control_steps=1000)
    rows = [dict(index=i+5, seed_base=300+i, prompt='Choose a bottle') for i in range(25)]
    (tmp_path / task).mkdir()
    (tmp_path / 'tasks.json').write_text(json.dumps(dict(conditions=[entry])))
    path = tmp_path / entry['file']
    path.write_text(json.dumps(dict(entry, cases=rows)))
    catalog.definition.cache_clear()
    try:
        assert catalog.scene(task, target, 24)[2:] == (324, 'Choose a bottle')
        assert catalog.allowed(task, [target]) == {(300+i, 'Choose a bottle') for i in range(25)}
        with pytest.raises(ValueError):
            catalog.scene(task, target, -1)
        catalog.definition.cache_clear()
        path.write_text(json.dumps(dict(entry, max_control_steps=600, cases=rows)))
        with pytest.raises(ValueError, match='Invalid OOD index'):
            catalog.scene(task, target)
    finally:
        catalog.definition.cache_clear()


def test_spatial_target_and_historical_violations(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    from workstation.success import Outcome, SPATIAL, IVORY

    def obj(x, y, z):
        pose = SimpleNamespace(p=np.array([x, y, z], dtype=float))
        return SimpleNamespace(get_pose=lambda: pose)

    idle = SimpleNamespace(global_pose=SimpleNamespace(p=np.zeros(3)))
    world = SimpleNamespace(number=6, arm=1, ood=True, wrists=[idle, None],
                            robot=SimpleNamespace(get_links=lambda: []),
                            row=dict(target='plate', destination='shelf', target_side='right'),
                            doc=dict(report_group='specified_shelf', success_criterion=SPATIAL),
                            objects=dict(shelf_left=obj(-.25, 0, .74), shelf_right=obj(.25, 0, .74),
                                         plate=obj(-.001, 0, .826)))
    outcome = Outcome(world)
    outcome.command = lambda: 1.
    outcome.touching = lambda first, second: True
    for _ in range(130):
        assert not outcome.observe()  # A plate spanning the gap belongs to its center's side.
    outcome.position('plate')[0] = .001
    for _ in range(125):
        assert not outcome.observe()
    assert outcome.observe()
    world.doc.update(report_group='ivory_rack', success_criterion=IVORY)
    world.row.update(destination='rack')
    world.objects.update(rack=obj(.2, 0, .74), black_shelf=obj(-.2, 0, .74))
    for violation in ('black_shelf', 'idle', None):
        outcome = Outcome(world)
        outcome.command = lambda: 1.
        outcome.touching = lambda first, second: second == 'rack' or violation == 'black_shelf'
        if violation == 'idle':
            idle.global_pose.p[0] = .031
        outcome.observe()
        idle.global_pose.p[:] = 0
        outcome.touching = lambda first, second: second == 'rack'
        for _ in range(130):
            outcome.observe()
        assert outcome.success == (violation is None)


def test_comb03_dry_run_checks_git_meshes_without_offline_kit(monkeypatch, tmp_path, capsys):
    import shutil
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    from workstation import initial

    relative = Path('simulation/workstation/comb03-knife')
    local = shutil.copytree(ROOT / relative, tmp_path / relative)
    hashes = (local / 'SHA256SUMS').read_text().splitlines()
    expected = {f'{initial.CUTLERY}/{name}': sha for sha, name in (line.split() for line in hashes)}
    assert len(expected) == 9
    (tmp_path / 'sources.json').write_text(json.dumps(dict(knife_external=dict(processed_files=expected))))
    monkeypatch.setattr(initial, 'SCENES', tmp_path)
    monkeypatch.setattr(initial, 'REPO', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['workstation.py', 'run', '-t', '3', '--ood', 'exclude_blue', '--dry-run'])
    row = dict(target='knife', seed=1, initial_qpos=[], actual=dict(objects={}, supports={}), holder_horizontal_scale=1)
    monkeypatch.setattr(launcher['catalog'], 'scene', lambda *args: (dict(split='OOD', comb=3), row, 1, 'Test.'))
    initial.knife_root.cache_clear()
    try:
        assert launcher['main']() == 0
        assert '餐刀文件校验通过（9/9）' in capsys.readouterr().out
        assert initial.knife_root() == local
        assert not (tmp_path / 'third_party').exists()
        initial.knife_root.cache_clear()
        (local / 'knife_collision_7.ply').write_bytes(b'corrupt')
        (local / 'knife.glb').unlink()
        with pytest.raises(ValueError, match=r'knife.glb.*knife_collision_7.ply.*git pull'):
            launcher['main']()
        assert '校验通过' not in capsys.readouterr().out
    finally:
        initial.knife_root.cache_clear()


def test_external_knife_is_checked_before_model_load(monkeypatch, tmp_path):
    import io
    import tarfile
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    from workstation import initial
    monkeypatch.setattr(initial, 'SCENES', tmp_path)
    monkeypatch.setattr(initial, 'REPO', tmp_path)
    files = ['knife.glb', *(f'knife_collision_{i}.ply' for i in range(8))]
    sha = hashlib.sha256(b'mesh').hexdigest()
    expected = {f'{initial.CUTLERY}/{f}': sha for f in files}
    (tmp_path / 'sources.json').write_text(json.dumps(dict(knife_external=dict(processed_files=expected))))
    initial.knife_root.cache_clear()
    try:
        with pytest.raises(ValueError, match='git pull --ff-only'):
            initial.knife_root()
        for data in (b'bad!', b'mesh'):
            with tarfile.open(tmp_path / 'comb03-knife.tar.gz', 'w:gz') as archive:
                for name in files:
                    entry = tarfile.TarInfo(name)
                    entry.size = len(data)
                    archive.addfile(entry, io.BytesIO(data))
            if data == b'bad!':
                with pytest.raises(ValueError, match='Invalid Comb03 asset'):
                    initial.knife_root()
            else:
                assert sorted(p.name for p in initial.knife_root().iterdir()) == sorted(files)
    finally:
        initial.knife_root.cache_clear()


def test_prompt_cli_and_paired_sampling(monkeypatch, tmp_path):
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    parse, trials = launcher['parse_args'], launcher['trials']
    base = ['run', '--model', '6', '--ood', 'left_shelf']
    assert parse(base + ['-n', '3']).indices == {'comb06': [0, 1, 2]}
    prompts = ['Put it on the left shelf.', '请把盘子放到右边。']
    args = parse(base + ['--prompt', prompts[0], '-p', prompts[1], '--seed', '0', '-n', '8'])
    assert args.prompts == prompts and args.scored is False
    assert args.tasks == ['comb06'] and args.seed == 0
    rows = list(trials(args, 'comb06'))
    assert len(rows) == 16
    assert [i for _, i, p in rows if p == 1] == [i for _, i, p in rows if p == 2]
    assert len({i for _, i, _ in rows}) == 8
    source = tmp_path / 'test prompts.txt'
    source.write_text('\ufeff' + '\r\n\r\n'.join(prompts) + '\r\n', encoding='utf-8')
    right = parse(['run', '-t', '6', '--ood', 'right_shelf', '--seed', '0', '-n', '8',
                   '--prompt-file', str(source), '--score-scene'])
    assert right.prompts == prompts and right.indices == args.indices and right.scored
    monkeypatch.setattr(sys, 'stdin', io.StringIO('10\nOpen the cabinet!\n'))
    menu = parse(['run', '--ood', 'open', '--index', '99', '-p'])
    assert menu.prompts == ['Open the cabinet!'] and menu.indices == {'comb10': [99]}
    auto = parse(['run', '--all', '--ood', '-p', 'Let go.', '-n', '25'])
    assert isinstance(auto.seed, int) and launcher['describe'](auto)[0] == 500
    again = parse(['run', '--all', '--ood', '-n', '25', '--seed', str(auto.seed)])
    assert again.indices == auto.indices and again.scored
    assert set(auto.indices['comb06']) == set(range(25))


def test_bad_prompt_options_are_rejected_before_launch(tmp_path):
    parse = runpy.run_path(str(ROOT / 'scripts/workstation.py'))['parse_args']
    empty = tmp_path / 'empty.txt'
    empty.write_text('  \n\n')
    for options in (['-p', '   '], ['--prompt', 'one\ntwo'], ['-p', 'x' * 7000],
                    ['-p', 'Hello', '--prompt-file', str(empty)], ['--prompt-file', str(empty)],
                    ['--prompt-file', str(tmp_path / 'missing')], ['--score-scene'],
                    ['--index', '25'], ['--index', '-1'], ['--index', '0', '-n', '2'],
                    ['--seed', '10', '--index', '0']):
        with pytest.raises(SystemExit):
            parse(['run', '-t', '1', '--ood', *options])
    for options in (['-p', 'Hello'], ['--dry-run'], ['--seed', '0'], ['--index', '0']):
        with pytest.raises(SystemExit):
            parse(['run', '--model', 'comb10', *options])


@pytest.mark.parametrize('scored', [False, True])
def test_custom_report_one_policy_and_separate_results(monkeypatch, tmp_path, scored):
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    parse, run = launcher['parse_args'], launcher['run_batch']
    prompts = ['Plate | <right> & [test](link)', '把盘子放下。']
    args = parse(['run', '-t', '5', '--ood', '-n', '2', '--seed', '17',
                  '-p', prompts[0], '-p', prompts[1]] + (['--score-scene'] if scored else []))
    loads, seen = [], []

    @contextmanager
    def service(task, folder, args):
        loads.append(task)
        yield task

    def simulate(task, folder, args, session, *, target, pair, prompt_id):
        assert session == task
        seen.append((pair, prompt_id))
        path = folder / f'prompt-{prompt_id:02d}' / str(pair) / 'head.mp4'
        correct = prompt_id == 2
        choice = dict(correct=correct, status='correct' if correct else 'wrong')
        return path, dict(steps=50, success=correct if scored else None, prompt=prompts[prompt_id-1],
                          outcome=dict(selection=choice) if scored else None)

    monkeypatch.setitem(run.__globals__, 'policy', service)
    monkeypatch.setitem(run.__globals__, 'episode', simulate)
    run(tmp_path, args)
    assert loads == ['comb05']
    plan = json.loads((tmp_path / 'plan.json').read_text())
    assert plan['prompts'] == prompts and plan['scored'] == scored
    assert seen == [(i, p) for i in plan['indices']['comb05'] for p in (1, 2)]
    report = (tmp_path / 'README.md').read_text()
    assert 'Plate &#124; &#60;right&#62;' in report and '[test](link)' not in report
    assert report.count('[视频]') == 4 and '把盘子放下。' in report
    if scored:
        assert 'P01 · 完成 2/2 场 · 成功 0/2（0.0%） · 选对 0/2' in report
        assert 'P02 · 完成 2/2 场 · 成功 2/2（100.0%） · 选对 2/2' in report
    else:
        assert '成功' not in report and '失败' not in report and '选对' not in report
        assert report.count('完成 2/2 场 · 未评分') == 2


@pytest.mark.parametrize('task,target', [('comb06', 'left_shelf'), ('comb10', 'open')])
def test_prompt_plan_scope_and_original_identity(monkeypatch, tmp_path, task, target):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    import catalog
    from ood_prompt import resolve
    plan = dict(conditions={task: [target]}, indices={task: [3, 5]}, prompts=['New text', '中文'], scored=False)
    (tmp_path / 'plan.json').write_text(json.dumps(plan))
    monkeypatch.setattr(catalog, 'scene', lambda t, key, i: ({}, {}, 250 + i, 'Original'))
    assert catalog.allowed(task, [target], plan) == {(i, p) for i in (253, 255) for p in plan['prompts']}
    with pytest.raises(ValueError):
        catalog.allowed(task, [], plan)
    monkeypatch.setenv('SSD_VLA_WORKSTATION', '1')
    monkeypatch.delenv('SSD_VLA_PROMPT_ID', raising=False)
    assert resolve(tmp_path, task, target, 3, 'Original').text == 'Original'
    monkeypatch.setenv('SSD_VLA_PROMPT_ID', '2')
    instruction = resolve(tmp_path, task, target, 3, 'Original')
    assert instruction.text == '中文' and not instruction.scored
    assert instruction.root(tmp_path) == tmp_path / 'prompt-02'
    assert instruction.metadata('Original')['original_prompt'] == 'Original'
    for args in [(task, target, 4), (task, None, 3), ('other', target, 5)]:
        with pytest.raises(ValueError):
            resolve(tmp_path, *args, 'Original')
    monkeypatch.setenv('SSD_VLA_PROMPT_ID', '0')
    with pytest.raises(ValueError):
        resolve(tmp_path, task, target, 3, 'Original')
