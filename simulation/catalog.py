"""Workstation cases. Keep the server, simulation and user menu on one task identity."""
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


def scene(task):
    name, _ = CASES[task]
    doc = json.loads((SCENES / task / (name + '.json')).read_text())
    if (doc['name'] != name or doc['comb'] != int(task[-2:]) or doc['split'] != 'ID'
            or doc['action_chunk'] != 25 or doc['execution_horizon'] != 25):
        raise ValueError(f'Unexpected scene definition: {name}')
    row = doc['cases'][0]
    source = row['spec'] if task == 'comb10' else row
    return doc, row, source.get('seed', source.get('seed_base')), source.get('prompt', source.get('instruction'))


def allowed(task):
    if task == 'comb10':
        from comb10 import allowed_requests
        return allowed_requests()
    _, _, seed, prompt = scene(task)
    if not isinstance(seed, int) or not prompt:
        raise ValueError(f'Invalid scene identity for {task}')
    return {(seed, prompt)}


def image_shapes(task):
    head = (480, 640, 3) if task in {'comb05', 'comb06', 'comb07', 'comb09'} else (240, 320, 3)
    return (head, (240, 320, 3), (240, 320, 3))
