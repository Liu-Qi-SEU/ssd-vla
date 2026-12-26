"""Read the paired ID/OOD conditions and launch one native simulation episode."""
import argparse
import http.client
import json
import os
import subprocess
import sys
from pathlib import Path

from ood_prompt import resolve
from rollout_options import add_rollout_options, run_label
from ssd_paths import PROJECT_DIR, ROBOTWIN, RUNS, SCENES, check_assets

DEFAULT_LIMIT = 600
PROMPTS = {
    'id': {'stack': 'Stack cup.', 'open': 'Open cabinet.'},
    'paraphrase': {'stack': 'Put one cup inside the other.', 'open': 'Slide the cabinet door aside.'},
}


def allowed_requests():
    # Old local caches can contain additional prompt families. Only the release
    # index and the four audited pairings define the inference surface.
    index = json.loads((SCENES / 'tasks.json').read_text())
    entries = [r for r in index['conditions'] if r['comb'] == 10]
    expected = {(kind, goal) for kind, goals in PROMPTS.items() for goal in goals}
    if len(entries) != len(expected) or {(r['condition'], r['target']) for r in entries} != expected:
        raise ValueError('Expected paired ID and paraphrase conditions. Refresh the scene dataset.')
    allowed = set()
    for item in entries:
        kind, target = item['condition'], item['target']
        split = 'id' if kind == 'id' else 'ood'
        if item['file'] != f'comb10/{split}_c10_{kind}_{target}.json' or item['case_count'] != 100:
            raise ValueError('Invalid Comb10 index entry')
        doc = json.loads((SCENES / item['file']).read_text())
        if len(doc['cases']) != 100 or any(doc[k] != v for k, v in item.items()):
            raise ValueError('Comb10 case file differs from the release index')
        for pair, row in enumerate(doc['cases']):
            validate(row, kind, target, pair)
            allowed.add((row['spec']['seed'], row['spec']['instruction']))
    return allowed


def validate(row, condition, target, pair):
    spec = row['spec']
    if (spec['target'], spec['pair'], spec['seed'], spec['instruction']) != (
        target, pair, 1040000 + pair, PROMPTS[condition][target]
    ):
        raise ValueError(f'Invalid Comb10 scene: {condition} {target} pair {pair}')


def episode(condition, target, pair):
    if target not in PROMPTS.get(condition, {}) or pair not in range(100):
        raise ValueError('Unknown Comb10 condition, target or pair')
    split = 'id' if condition == 'id' else 'ood'
    path = SCENES / 'comb10' / f'{split}_c10_{condition}_{target}.json'
    row = json.loads(path.read_text())['cases'][pair]
    validate(row, condition, target, pair)
    return dict(row, condition=condition, id_prompt=PROMPTS['id'][target])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=tuple(PROMPTS), required=True)
    parser.add_argument('--target', choices=['stack', 'open'], required=True)
    parser.add_argument('--pair', type=int, choices=range(100), metavar='0..99', required=True)
    add_rollout_options(parser)
    parser.add_argument('--step', type=int, choices=[5000, 10000], default=10000)
    parser.add_argument('--port', type=int, default=8988)
    parser.add_argument('--inspect', action='store_true', help='Print the scene without starting a simulator')
    args = parser.parse_args()
    row = episode(args.condition, args.target, args.pair)
    instruction = resolve(RUNS, 'comb10', args.target if args.condition == 'paraphrase' else None,
                          args.pair, row['spec']['instruction'])
    if args.inspect:
        print(json.dumps(row['spec'], indent=2))
        return
    out = (instruction.root(RUNS) / 'comb10' / f'step{args.step}' / args.condition / args.target
           / run_label(args, DEFAULT_LIMIT) / f'pair{args.pair:03d}')
    if (out / 'receipt.json').exists():
        parser.error(f'Receipt already exists at {out}; select another SSD_VLA_RUNS directory')
    try:
        check_assets(ROBOTWIN)
    except ValueError as exc:
        parser.error(str(exc))
    conn = http.client.HTTPConnection('127.0.0.1', args.port, timeout=8)
    try:
        conn.request('GET', '/')
        response = conn.getresponse()
        if response.status != 200 or json.load(response).get('tag') != f'ssd_vla_{args.step}':
            parser.error(f'端口 {args.port} 的服务与 step{args.step} 不匹配。')
    except (OSError, ValueError, http.client.HTTPException) as exc:
        parser.error(f'无法连接策略服务：{exc}。请确认第一终端显示 READY ssd_vla_{args.step} {args.port}。')
    finally:
        conn.close()
    limit = args.max_steps or DEFAULT_LIMIT
    print(f'Comb10 / {instruction.text} / soft{args.calls} / pair {args.pair}'
          f' / 每次执行 {args.execution_horizon} 步 / 上限 {limit} 步 → {out}', flush=True)
    env = dict(os.environ, PORT=str(args.port), TAG=f'ssd_vla_{args.step}', CONDITION=args.condition,
               SSD_VLA_EXEC_STEPS=str(args.execution_horizon), SSD_VLA_MAX_STEPS=str(limit),
               CALLS=str(args.calls), PYTHONPATH=os.pathsep.join([str(PROJECT_DIR), os.getenv('PYTHONPATH', '')]))
    subprocess.run([sys.executable, str(PROJECT_DIR / 'scripts/preview_stack_cup_open_cabinet_layout.py'),
                    '--held', '--episode-config', str(PROJECT_DIR / 'configs/comb10.yaml'),
                    '--episode-index', str(row['spec']['index']), '--output', str(out)], check=True, env=env)
    print((out / 'receipt.json').read_text())
    print(f'仿真完成，视频：{out / "head.mp4"}')


if __name__ == '__main__':
    main()
