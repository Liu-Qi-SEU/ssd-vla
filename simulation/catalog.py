"""Workstation cases. Keep the server, simulation and user menu on one task identity."""
from functools import lru_cache
import json

from ssd_paths import SCENES

# Each entry names a released condition. The workstation demonstration uses index 0.
CASES = {
    "comb01": ("id_c1_cup_bowl", "持杯和碗，杯子放上架子"),
    "comb02": ("id_c2_cola_bottle", "从瓶子和盘子中拿起可乐瓶"),
    "comb03": ("id_c3_spoon_to_holder", "手持勺子，插入收纳筒"),
    "comb04": ("id_c4_pick_bottle", "拿起盘上的瓶子"),
    "comb05": ("id_c5_id_bowl_left", "把手中的碗叠到左碗上"),
    "comb06": ("id_c6_id_bowl_to_shelf", "把手中的碗放上架子"),
    "comb07": ("id_c7_color_id", "打开红色抽屉"),
    "comb08": ("id_c8_bin", "打开垃圾桶"),
    "comb09": ("id_c9_mug", "拿起带把杯子"),
    "comb10": ("id_c10_id_stack", "把手中的杯子叠进另一个杯子"),
}


def tag(task, step):
    # Keep existing paired Comb10 clients and their receipt identity compatible.
    return f'ssd_vla_{step}' if task == 'comb10' else f'ssd_vla_{task}_{step}'


# CLI names are unique within a task and split. Several paired conditions share a name.
ID = {
    'comb01': {'cup_bowl': 'id_c1_cup_bowl', 'cup_plate': 'id_c1_cup_plate', 'bowl_plate': 'id_c1_bowl_plate'},
    'comb02': {'cola_bottle': 'id_c2_cola_bottle', 'plate': 'id_c2_plate'},
    'comb03': {'spoon_to_holder': 'id_c3_spoon_to_holder', 'spoon_to_bowl': 'id_c3_spoon_to_bowl',
               'knife_to_bowl': 'id_c3_knife_to_bowl'},
    'comb04': {'pick_bottle': 'id_c4_pick_bottle'},
    'comb05': {'bowl_left': 'id_c5_id_bowl_left', 'bowl_right': 'id_c5_id_bowl_right',
               'plate_left': 'id_c5_id_plate_left'},
    'comb06': {'bowl_shelf': 'id_c6_id_bowl_to_shelf', 'cup_tray': 'id_c6_id_cup_to_food_tray',
               'cup_shelf': 'id_c6_id_cup_to_shelf'},
    'comb07': {'color': 'id_c7_color_id'},
    'comb08': {'bin': 'id_c8_bin', 'drawer': 'id_c8_drawer'},
    'comb09': {'mug': 'id_c9_mug', 'bottle': 'id_c9_bottle'},
    'comb10': {'stack': 'id_c10_id_stack', 'open': 'id_c10_id_open'},
}


OOD = {
    'comb01': {'cup_bowl': 'ood_c1_cup_bowl_to_bowl', 'cup_plate': 'ood_c1_cup_plate_to_plate',
               'bowl_plate': 'ood_c1_bowl_plate_to_plate'},
    'comb02': {'drinking': 'ood_c2_drinking'},
    'comb03': {'exclude_blue': 'ood_c3_back3_exclude_blue', 'fork': 'ood_c3_fork_fork_holder'},
    'comb04': {'on_plate': 'ood_c4_bottle_on_plate'},
    'comb05': {'right_plate': 'ood_c5_ood_plate_right'},
    'comb06': {'bowl_tray': 'ood_c6_ood_bowl_to_food_tray', 'plate_tray': 'ood_c6_same_ood_plate_to_food_tray',
               'cup_rack': 'ood_c6_rack_ood_cup_to_rack', 'bowl_rack': 'ood_c6_rack_ood_bowl_to_rack',
               'left_shelf': 'ood_c6_spatial_plate_to_left_shelf', 'right_shelf': 'ood_c6_spatial_plate_to_right_shelf',
               'ivory_rack': 'ood_c6_interference_plate_to_ivory_rack'},
    'comb07': {'position': 'ood_c7_side_ood'},
    'comb08': {'disposal': 'ood_c8_bin'},
    'comb09': {'mug_handle': 'ood_c9_opposite_function'},
    'comb10': {'stack': 'ood_c10_paraphrase_stack', 'open': 'ood_c10_paraphrase_open'},
}


def budget(task):
    return 100 if task == 'comb10' else 25


@lru_cache(maxsize=None)
def definition(task, target=None, split='OOD'):
    if target is None:
        split, name = 'ID', CASES[task][0]
    else:
        name = {'ID': ID, 'OOD': OOD}[split][task][target]
    doc = json.loads((SCENES / task / (name + '.json')).read_text())
    if (doc['name'] != name or doc['comb'] != int(task[-2:]) or doc['split'] != split
            or doc['action_chunk'] != 25 or doc['execution_horizon'] != 25):
        raise ValueError(f'Unexpected scene definition: {name}')
    if target is not None:
        entries = json.loads((SCENES / 'tasks.json').read_text())['conditions']
        entry, = [e for e in entries if e['name'] == name]
        if (entry['file'] != f'{task}/{name}.json' or any(doc[k] != v for k, v in entry.items())
                or len(doc['cases']) != entry['case_count'] or entry['case_count'] < budget(task)):
            raise ValueError(f'Invalid {split} index for {name}')
    return doc


def scene(task, target=None, index=0, split='OOD'):
    doc = definition(task, target, split)
    if index not in range(1 if target is None else budget(task)):
        raise ValueError(f'Invalid scene index for {task}: {index}')
    row = doc['cases'][index]
    source = row['spec'] if task == 'comb10' else row
    seed = source.get('seed', source.get('seed_base'))
    prompt = source.get('prompt', source.get('instruction'))
    if not isinstance(seed, int) or not prompt:
        raise ValueError(f'Invalid scene identity for {task}')
    return doc, row, seed, prompt


def allowed(task, targets=(), plan=None, split='OOD'):
    if plan is not None:
        from ood_prompt import validate_prompt
        if (split != 'OOD' or plan.get('split', 'OOD') != split or not targets
                or list(targets) != plan['conditions'].get(task) or not plan['prompts']):
            raise ValueError('Custom prompts require the selected OOD conditions')
        prompts = {validate_prompt(text) for text in plan['prompts']}
        seeds = {scene(task, target, i)[2] for target in targets for i in plan['indices'][task]}
        return {(seed, prompt) for seed in seeds for prompt in prompts}
    if targets:
        return {scene(task, target, i, split)[2:] for target in targets for i in range(budget(task))}
    if task == 'comb10':
        from comb10 import allowed_requests
        return allowed_requests()
    return {scene(task)[2:]}


def image_shapes(task):
    head = (480, 640, 3) if task in {'comb05', 'comb06', 'comb07', 'comb09'} else (240, 320, 3)
    return (head, (240, 320, 3), (240, 320, 3))
