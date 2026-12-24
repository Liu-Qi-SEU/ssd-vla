"""Shared scene preparation and deterministic physical replay."""
from copy import deepcopy
from pathlib import Path
import pickle
from custom_tasks.task6_held_shelf_asset_replacement.common import configure, save, sha
from .protocol import PROTOCOL, verify_scene


def build(c, cfg, case, prefix=None):
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import simulation_args
    from .task import SpatialShelfTask
    kw = simulation_args(cfg, Path(c['initial_states']))
    kw.update(eval_mode=True, collect_data=False, save_data=False, need_plan=True,
              layout_index=case['layout_index'], eval_video_log=False,
              shared_grasp_prefix=prefix, shelf_geometry=c['shelf_geometry'], target_side=case['target_side'])
    task = SpatialShelfTask()
    try:
        task.setup_demo(now_ep_num=case['index'], seed=case['seed'], target_category='plate',
                        destination='shelf', **deepcopy(kw))
        if case.get('grasp'):
            task.replay_grasp = deepcopy(case['grasp'])
        task.prepare_handoff()
        assert task.plan_success and task.tracking
        task.success_criterion = 'stable_support_v2'
        return task
    except BaseException:
        task.close_env()
        raise


def restore(c, cfg, row, side):
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    assert row['initial_state_protocol'] == PROTOCOL
    assert sha(row['grasp_prefix_file']) == row['grasp_prefix_sha256']
    case = dict(row, target_side=side)
    with Path(row['grasp_prefix_file']).open('rb') as handle:
        task = build(c, cfg, case, prefix=pickle.load(handle))
    try:
        error = state_error(row['handoff'], task.handoff_scene)
        assert error < 1e-5, ('Fixed initial state mismatch', error)
        verify_scene(task.handoff_scene)
        return task, error
    except BaseException:
        task.close_env()
        raise
