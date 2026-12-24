"""Independent Comb9 single-object held-out scenes, with no expert future motions."""
import json
import os
from pathlib import Path
import sys

import numpy as np
import yaml

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT), str(PROJECT / 'RoboTwin'), str(PROJECT / 'RoboTwin/scripts')]
from scripts.evaluation import comb389_episode as common

PROTOCOL = 'comb9_single_object_seed_holdout_paired_mug_bottle_v1'
CRITERION = 'comb9_single_object_real_target_grasp_lift4cm_v1'


def prepare_holdout(config, index, directory):
    import sapien
    import imageio.v2 as imageio
    from custom_tasks.task6_cup_bowl_destination_composition_v2.run import (
        configure_runtime, simulation_args,
    )

    case = config['cases'][index]
    kind, side, seed = case['kind'], case['side'], int(case['seed'])
    assert kind == config['target_kind'] and side in ('left', 'right')
    assert seed == 924000 + index and side == ('left' if index % 2 == 0 else 'right')
    assert case['instruction'] == 'pick ' + kind
    scene_config = yaml.safe_load(Path(config['scene_config']).read_text())
    scene_config['protocol'] = PROTOCOL
    configure_runtime(scene_config, directory)
    os.chdir(directory / 'runtime')
    from envs._base_task import Base_Task
    from envs.utils import create_actor
    from custom_tasks.pick_mug_bottle_prior_shift.single_object_task import (
        pick_mug_bottle_prior_shift as MugScene,
    )
    from custom_tasks.pick_mug_bottle_prior_shift.task import (
        pick_mug_bottle_prior_shift as DualScene,
    )

    class SingleHoldoutScene(MugScene):
        _finger_contacts = DualScene._finger_contacts

        def setup_demo(self, **kwargs):
            self.kind = kind
            self.side = side
            self.asset_root = Path(config['asset_root'])
            self.sign = -1 if side == 'left' else 1
            self.rng = np.random.RandomState(seed)
            Base_Task._init_task_env_(self, **kwargs)
            self.set_instruction(case['instruction'])
            pose = self.target.get_pose()
            self.initial_z = float(pose.p[2])
            self.initial_pose = pose.p.tolist() + pose.q.tolist()

        def load_actors(self):
            if kind == 'mug':
                MugScene.load_actors(self)
            else:
                xy = [self.sign * .20 + self.rng.uniform(-.003, .003),
                      -.10 + self.rng.uniform(-.003, .003)]
                self.target = create_actor(
                    self, sapien.Pose([*xy, .741], [np.sqrt(.5), np.sqrt(.5), 0, 0]),
                    modelname=str(self.asset_root / 'bottle'), model_id=0, convex=True,
                )
                self.target.set_mass(.10)
                rigid = next(component for component in self.target.actor.get_components()
                             if isinstance(component, sapien.physx.PhysxRigidDynamicComponent))
                for shape in rigid.get_collision_shapes():
                    shape.set_contact_offset(.001)
            for arm in ('left', 'right'):
                for link in getattr(self.robot, arm + '_entity').get_links():
                    if any(word in link.get_name() for word in ('link7', 'link8', 'camera')):
                        for shape in link.get_collision_shapes():
                            shape.set_contact_offset(.001)

        def outcome(self):
            target_contacts = self._finger_contacts(self.target)
            grasp = (self._finger_contacts(self.target, handle_only=True)
                     if kind == 'mug' else target_contacts)
            lift = float(self.target.get_pose().p[2] - self.initial_z)
            return dict(protocol=PROTOCOL, target_kind=kind,
                        instruction=self.get_instruction(), lift_m=lift,
                        target_finger_contacts=target_contacts,
                        handle_contact_fingers=grasp[side] if kind == 'mug' else [],
                        success=bool(lift > .04 and len(grasp[side]) >= 2))

    task = SingleHoldoutScene()
    setup = simulation_args(scene_config, directory)
    setup.update(need_plan=True, save_data=False, eval_mode=False)
    task.setup_demo(now_ep_num=index, seed=seed, **setup)
    assert not task.outcome()['success']
    objects = [Path(actor.get_name()).name for actor in task.scene.get_all_actors()
               if Path(actor.get_name()).name in ('mug', 'bottle')]
    assert objects == [kind], objects
    pose = task.target.get_pose()
    assert pose.p[0] * (-1 if side == 'left' else 1) > 0
    obs = task.get_obs()['observation']
    for camera in ('head_camera', 'left_camera', 'right_camera'):
        assert obs[camera]['rgb'].ndim == 3 and obs[camera]['rgb'].shape[-1] == 3
    imageio.imwrite(directory / 'head_initial.png', obs['head_camera']['rgb'])
    common.save(directory / 'initialization_verified.json', dict(
        protocol=PROTOCOL, case=case, actual_objects=objects,
        initial_pose=task.initial_pose, expert_future_actions_used=False,
        training_seed=False, scene_protocol='single_object_original_train_geometry',
    ))
    return task, seed, side, case['instruction'], PROTOCOL, CRITERION


if __name__ == '__main__':
    common.prepare_nine = prepare_holdout
    try:
        common.main()
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
