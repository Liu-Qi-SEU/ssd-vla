"""One physical construction path for preparation and evaluation."""
from copy import deepcopy
from pathlib import Path
import pickle
from custom_tasks.task6_held_rack_object_generalization.common import configure, save, sha
from .protocol import PROTOCOL, CRITERION, CRITERIA, verify_scene


def build(c, cfg, case, prefix=None, grasp=None):
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import simulation_args
    from .task import RackShelfChoiceTask
    kw = simulation_args(cfg, Path(c['initial_states'])/case['condition'])
    kw.update(eval_mode=True, collect_data=False, save_data=False, need_plan=True,
        layout_index=case['layout_index'], eval_video_log=False,
        shared_grasp_prefix=prefix, rack_geometry=c['rack_geometry'])
    task = RackShelfChoiceTask()
    try:
        task.setup_demo(now_ep_num=case['index'], seed=case['seed'], target_category='plate',
                        destination='rack', **deepcopy(kw))
        if grasp or case.get('grasp'): task.replay_grasp = deepcopy(grasp or case['grasp'])
        task.prepare_handoff()
        assert task.plan_success and task.tracking and task.max_grasp_drift <= .004
        task.success_criterion = 'stable_support_v2'
        task.rack_shelf_success_criterion = c.get('success_criterion', CRITERION)
        assert task.rack_shelf_success_criterion in CRITERIA
        return task
    except BaseException:
        task.close_env(); raise


def restore(c, cfg, row):
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import state_error
    assert row['initial_state_protocol'] == PROTOCOL
    assert sha(row['grasp_prefix_file']) == row['grasp_prefix_sha256']
    with Path(row['grasp_prefix_file']).open('rb') as stream: prefix=pickle.load(stream)
    task=build(c,cfg,row,prefix=prefix)
    try:
        error=state_error(row['handoff'],task.handoff_scene)
        assert error < 1e-5, ('Fixed held scene mismatch',error)
        verify_scene(task.handoff_scene)
        return task,error
    except BaseException:
        task.close_env(); raise
