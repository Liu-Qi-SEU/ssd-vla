"""Comb9: both objects present; evaluate the minority Mug instruction."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL_SEEDS = tuple(range(923000, 923025))
EVAL_INSTRUCTION = 'pick mug'
EVAL_PROTOCOL = 'comb9_dual_object_language_choice_v2'
INSTRUCTIONS = {'mug': 'pick mug', 'bottle': 'pick bottle'}


def evaluation_cases(root):
    seen = set()
    root = Path(root)
    for scene in ('mug_left', 'mug_right', 'bottle_left', 'bottle_right'):
        for path in (root / 'Expert_Trajectories' / scene / 'records').glob('*.json'):
            seen.add(int(json.loads(path.read_text())['seed']))
    assert len(EVAL_SEEDS) == 25 and not seen.intersection(EVAL_SEEDS)
    return [dict(seed=seed, kind='mug', side='left' if i < 13 else 'right',
                 objects=['mug', 'bottle'],
                 mug_side='left' if i < 13 else 'right',
                 bottle_side='right' if i < 13 else 'left',
                 instruction=EVAL_INSTRUCTION, split='evaluation', protocol=EVAL_PROTOCOL)
            for i, seed in enumerate(EVAL_SEEDS)]
