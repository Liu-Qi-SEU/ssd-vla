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
    parse, run = launcher['parse_args'], launcher['run_ood']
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


@pytest.mark.parametrize('horizon,limit,success_at,observations,frames', [
    (7, 17, None, [0, 7, 14], [0, 5, 10, 15, 17]),
    (1, 5, None, [0, 1, 2, 3, 4], [0, 5]),
    (25, 3, None, [0], [0, 3]),
    (7, 100, 10, [0, 7], [0, 5, 10, 10, 10, 10]),
    (7, 100, 7, [0], [0, 5, 7, 7, 7, 7]),
    (7, 9, 9, [0, 7], [0, 5, 9, 9, 9, 9]),
])
def test_replan_from_current_state_and_keep_video_clock(monkeypatch, tmp_path, horizon, limit, success_at,
                                                        observations, frames):
    monkeypatch.syspath_prepend(str(ROOT / 'simulation'))
    import workstation_rollout as sim

    controls, requests, recorded = [], [], []

    class World:
        prompt, seed, initial_drift, skips = 'Test', 1, 0, [0, 0]
        doc = dict(name='test', max_control_steps=600, success_criterion='test')
        outcome = SimpleNamespace(ticks=0, metrics={})

        def rgb(self, all_views):
            return [np.array([len(controls)], dtype=np.uint8)] * (3 if all_views else 1)

        def state(self):
            return [len(controls)]

        def snapshot(self):
            return dict(step=len(controls))

        def control(self, action):
            controls.append(int(action[0]))
            self.outcome.ticks += 10
            return len(controls) == success_at

    def request(port, method, payload=None):
        if method == 'GET':
            return dict(task='comb05', tag='ssd_vla_comb05_10000', checkpoint='test')
        header, images = payload.split(b'\n', 1)
        req = json.loads(header)
        start = req['state'][0]
        assert images == bytes([start] * 3) and req['calls'] == 3
        requests.append(start)
        actions = [[start * 100 + i] * 16 for i in range(25)]
        return dict(request=req, tag=req['tag'], sha256=hashlib.sha256(images).hexdigest(),
                    native=dict(checkpoint='test'), output=actions)

    video = SimpleNamespace(write=lambda rgb: recorded.append(int(rgb[0])),
                            close=lambda: None, verify=lambda: None, frames=len(frames))
    monkeypatch.setitem(sys.modules, 'workstation.world', SimpleNamespace(World=lambda task: World()))
    monkeypatch.setattr(sim, 'EpisodeVideo', lambda *args: video)
    monkeypatch.setattr(sim, 'RUNS', tmp_path)
    monkeypatch.setattr(sim, 'request', request)
    sim.rollout(SimpleNamespace(task='comb05', port=8988, step=10000, calls=3,
                                execution_horizon=horizon, max_steps=limit))
    assert requests == observations
    end_step = success_at or limit
    result = json.loads(next(tmp_path.rglob('receipt.json')).read_text())
    assert result['success'] == bool(success_at)
    assert result['stop_reason'] == ('success' if success_at else 'step_limit')
    assert result['steps'] == len(controls) == end_step
    assert result['physics_steps'] == end_step * 10
    for start, end in zip(observations, observations[1:] + [end_step]):
        assert controls[start:end] == list(range(start * 100, start * 100 + end - start))
    assert recorded == frames


def test_all_ood_routes_serially_and_scores_separately(monkeypatch, tmp_path):
    launcher = runpy.run_path(str(ROOT / 'scripts/workstation.py'))
    parse, run = launcher['parse_args'], launcher['run_ood']
    args = parse(['run', '--all', '--ood', '-n', '25'])
    assert [len(v) for v in args.conditions.values()] == [3, 1, 2, 1, 1, 7, 1, 1, 1, 2]
    assert parse(['run', '-t', '6', '--ood', 'all']).conditions['comb06'] == args.conditions['comb06']
    assert parse(['run', '-t', '3', '--ood', 'fork']).conditions == {'comb03': ('fork',)}
    assert parse(['run', '-t', '10', '--ood', 'both', '-n', '100']).episodes == 100
    for opts in (['-t', '8', '--ood', '-n', '26'], ['--all', '--ood', 'stack'],
                 ['-t', '3', '--ood', 'left_shelf'], ['--all', '--ood', '-n', '26']):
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
        choice = dict(correct=True, status='correct')
        return folder / task / target / str(pair) / 'head.mp4', dict(
            steps=50, success=target == 'left_shelf', outcome=dict(selection=choice))

    monkeypatch.setitem(run.__globals__, 'policy', service)
    monkeypatch.setitem(run.__globals__, 'episode', simulate)
    run(tmp_path, args)
    assert not active and started == args.tasks and len(seen) == 500
    report = (tmp_path / 'README.md').read_text()
    assert report.count('[视频]') == 500
    assert 'right_plate · 完成 25/25 场 · 成功 0/25（0.0%） · 选对 25/25' in report
    assert 'left_shelf · 完成 25/25 场 · 成功 25/25' in report
    assert 'right_shelf · 完成 25/25 场 · 成功 0/25' in report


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
        with pytest.raises(ValueError, match='comb03-knife.tar.gz'):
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
