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
