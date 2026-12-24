"""Read the paired ID/OOD conditions and launch one native simulation episode."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ssd_paths import PROJECT_DIR, RUNS, SCENES


def episode(condition, target, pair):
    split = 'id' if condition == 'id' else 'ood'
    path = SCENES / 'comb10' / f'{split}_c10_{condition}_{target}.json'
    row = json.loads(path.read_text())['cases'][pair]
    spec = row['spec']
    if (spec['target'], spec['pair'], spec['seed']) != (target, pair, 1040000 + pair):
        raise ValueError(f'Invalid Comb10 scene: {path} pair {pair}')
    return dict(row, condition=condition, id_prompt={'stack': 'Stack cup.', 'open': 'Open cabinet.'}[target])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=['id', 'purpose', 'paraphrase', 'negation'], required=True)
    parser.add_argument('--target', choices=['stack', 'open'], required=True)
    parser.add_argument('--pair', type=int, choices=range(100), metavar='0..99', required=True)
    parser.add_argument('--calls', type=int, choices=[1, 2, 10], default=2)
    parser.add_argument('--port', type=int, default=8988)
    parser.add_argument('--inspect', action='store_true', help='Print the scene without starting a simulator')
    args = parser.parse_args()
    row = episode(args.condition, args.target, args.pair)
    if args.inspect:
        print(json.dumps(row['spec'], indent=2))
        return
    out = RUNS / 'comb10' / args.condition / args.target / f'calls{args.calls}' / f'pair{args.pair:03d}'
    if (out / 'receipt.json').exists():
        parser.error(f'Receipt already exists at {out}; select another SSD_VLA_RUNS directory')
    env = dict(os.environ, PORT=str(args.port), TAG='ssd_vla_10000', CONDITION=args.condition,
               CALLS=str(args.calls), PYTHONPATH=os.pathsep.join([str(PROJECT_DIR), os.getenv('PYTHONPATH', '')]))
    subprocess.run([sys.executable, str(PROJECT_DIR / 'scripts/preview_stack_cup_open_cabinet_layout.py'),
                    '--held', '--episode-config', str(PROJECT_DIR / 'configs/comb10.yaml'),
                    '--episode-index', str(row['spec']['index']), '--output', str(out)], check=True, env=env)
    print((out / 'receipt.json').read_text())


if __name__ == '__main__':
    main()
