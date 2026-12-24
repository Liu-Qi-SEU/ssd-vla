"""Held-out Task 4: lift the cola bottle supported by the plate, ignore its twin."""
import ssd_paths as paths
import copy
import json
from pathlib import Path

import numpy as np
import sapien

from .pick_mug_benchmark_visible import ASSETS, pick_mug_benchmark_visible
from .utils import create_actor

TEST_ROOT = paths.OVERLAY / 'scenes/task4'


class pick_cola_on_plate_test(pick_mug_benchmark_visible):
    def setup_demo(self, **kwargs):
        if 'episode_spec' not in kwargs:
            rows = json.loads(Path(kwargs.get('test_scenes_file', TEST_ROOT/'test_scenes.json')).read_text())
            seed = int(kwargs.get('seed', -1))
            matches = [s for s in rows if s['seed_base'] == seed]
            if len(matches) != 1:
                raise ValueError(f'Unregistered test seed {seed}; use the fixed test manifest/seeds.')
            kwargs['episode_spec'] = matches[0]
        kwargs = copy.deepcopy(kwargs)
        self._relation_success_steps = 0
        self._inside_policy_action = False
        self._relation_initializing = True
        self._relation_initial_support = {}
        super().setup_demo(**kwargs)
        self._relation_initializing = False
        self._relation_initial_plate_pose = self.plate.get_pose().p.copy()
        for key in self.objects:
            self._relation_initial_support[key] = [
                dict(actors=[b.entity.name for b in contact.bodies],
                     points=[dict(position=p.position.tolist(), separation=float(p.separation)) for p in contact.points])
                for contact in self.scene.get_contacts()
                if key in [b.entity.name for b in contact.bodies]
            ]
        self.initial_support_contacts = self._relation_initial_support[self.target_key]
        self.set_instruction(self.spec.get('prompt', self.spec['instruction_en']))
        self.info['info'] = {'{A}':'001_bottle/base0', '{B}':'001_bottle/base0'}

    def load_actors(self):
        spec = self.spec
        assert spec['scene_protocol'] == 'bottle_plate_relation_test_v1'
        assert set(spec['objects']) == {'cola_bottle', 'cola_bottle_table'}
        assert spec['initial_states'] == {'cola_bottle':'on_plate', 'cola_bottle_table':'on_table'}
        assert spec['position_jitter_m'] == 0
        assert spec['position_ids']['cola_bottle'] != spec['position_ids']['cola_bottle_table']
        positions = spec['fixed_positions']
        self.assignment = {k:0 if spec['position_ids'][k]=='A' else 1 for k in spec['objects']}
        plate_xy = positions[spec['plate_position_id']]
        self.plate = create_actor(self, sapien.Pose([*plate_xy,0.741], [0.7071068,0.7071068,0,0]),
                                  modelname='003_plate', model_id=0, is_static=True, convex=True)
        self.plate.actor.set_name('plate')
        self.initial_yaw_degrees = {}
        self.nominal_initial_poses = {}
        for key in spec['objects']:
            xy = positions[spec['position_ids'][key]]
            on_plate = spec['initial_states'][key] == 'on_plate'
            z = 0.741 + (float(spec['plate_surface_offset_m']) if on_plate else 0)
            yaw = float(spec['yaw_degrees_by_object'][key]) % 360
            self.initial_yaw_degrees[key] = yaw
            rotation = sapien.Pose(q=[np.cos(np.deg2rad(yaw)/2),0,0,np.sin(np.deg2rad(yaw)/2)]) * sapien.Pose(q=[0.7071068,0.7071068,0,0])
            pose = sapien.Pose([*xy,z],rotation.q)
            actor = create_actor(self, pose, modelname=str(ASSETS/spec['asset_keys'][key]), model_id=0, convex=True)
            actor.actor.set_name(key)
            actor.set_mass(0.05)
            self.objects[key] = actor
            self.nominal_initial_poses[key] = pose.p.tolist()+pose.q.tolist()
            self.add_prohibit_area(actor,padding=0.07)

    def relation_state_checks(self):
        spec = self.spec
        position_errors = {key:float(np.linalg.norm(self.initial_positions[key][:2]-np.asarray(spec['fixed_positions'][spec['position_ids'][key]]))) for key in self.objects}
        support_checks = {key:any(('plate' if spec['initial_states'][key]=='on_plate' else 'table') in c['actors'] and c['points'] for c in contacts)
                          for key,contacts in self._relation_initial_support.items()}
        return dict(position_errors_m=position_errors,expected_support_contact=support_checks,
                    position_passed=all(d <= 0.001 for d in position_errors.values()),
                    support_passed=len(support_checks)==2 and all(support_checks.values()),
                    no_bottle_bottle_contact=not any(set(self.objects).issubset(set(c['actors'])) for contacts in self._relation_initial_support.values() for c in contacts))

    def _scene_has_valid_start(self):
        checks = self.relation_state_checks()
        return bool(checks['position_passed'] and checks['support_passed'] and checks['no_bottle_bottle_contact']
                    and self.initial_visibility['initial_visibility_passed']
                    and all(v['fully_in_frame'] for v in self.initial_head_framing.values()))

    def check_success(self):
        # Evaluation must check live policy actions; the parent expert collector
        # also requires play_once/grasp_snapshot, which a policy never creates.
        if self._relation_initializing or not self._scene_has_valid_start():
            return False
        metrics = self.grasp_metrics()
        if not self.eval_mode:
            return super().check_success()
        good = bool(metrics['physical_success'] and np.linalg.norm(self.plate.get_pose().p-self._relation_initial_plate_pose) <= 0.001)
        if self._inside_policy_action:
            self._relation_success_steps = self._relation_success_steps+1 if good else 0
        # Each native action may call check_success on every physics step.
        return bool(good and self._relation_success_steps >= self.HOLD_STEPS)

    def take_action(self, action, action_type='qpos'):
        self._inside_policy_action = True
        try:
            return super().take_action(action,action_type=action_type)
        finally:
            self._inside_policy_action = False

    def scene_metadata(self):
        result = super().scene_metadata()
        result.update(nominal_initial_poses=self.nominal_initial_poses,
                      initial_support_by_object=self._relation_initial_support,
                      relation_state_checks=self.relation_state_checks(),
                      target_relation='on_plate',plate_position_id=self.spec['plate_position_id'],
                      table_position_id=self.spec['table_position_id'],prompt=self.spec.get('prompt', self.spec['instruction_en']))
        return result
