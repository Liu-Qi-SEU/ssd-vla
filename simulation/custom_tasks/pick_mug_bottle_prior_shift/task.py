"""Comb9: Mug and Bottle coexist; language selects the target to pick.

Formal OOD cases select the minority Mug class. Target selection never changes
object placement. The old single-object scene is an acceptance diagnostic only.
"""
import numpy as np
import sapien.core as sapien

from envs.utils import create_actor
from custom_tasks.pick_mug_bottle_prior_shift.protocol import EVAL_PROTOCOL, INSTRUCTIONS
from custom_tasks.pick_mug_bottle_prior_shift.single_object_task import (
    pick_mug_bottle_prior_shift as SingleMugDiagnostic,
)


class pick_mug_bottle_prior_shift(SingleMugDiagnostic):
    def setup_demo(self, **kwargs):
        kind = kwargs.pop('kind', 'mug')
        instruction = kwargs.pop('instruction', INSTRUCTIONS.get(kind))
        if kind not in INSTRUCTIONS or instruction != INSTRUCTIONS[kind]:
            raise ValueError('Target must match the exact pick mug / pick bottle instruction')
        # `side` always denotes the Mug side, even for paired instruction checks.
        self.mug_side = kwargs.get('side', 'left')
        self.bottle_side = 'right' if self.mug_side == 'left' else 'left'
        self.bottle_rng = np.random.RandomState(int(kwargs['seed']) ^ 0xC0B9)
        super().setup_demo(kind='mug', **kwargs)
        # The accepted Bottle collector uses 1mm contact offsets on these links.
        for arm in ('left', 'right'):
            for link in getattr(self.robot, arm + '_entity').get_links():
                if any(word in link.get_name() for word in ('link7', 'link8', 'camera')):
                    for shape in link.get_collision_shapes():
                        shape.set_contact_offset(.001)
        self.objects = {'mug': self.mug, 'bottle': self.bottle}
        self.initial_object_poses = {
            name: actor.get_pose().p.tolist() + actor.get_pose().q.tolist()
            for name, actor in self.objects.items()
        }
        self.kind = kind
        self.target = self.objects[kind]
        self.distractor_kind = 'bottle' if kind == 'mug' else 'mug'
        self.distractor = self.objects[self.distractor_kind]
        self.side = self.mug_side if kind == 'mug' else self.bottle_side
        self.initial_pose = self.initial_object_poses[kind]
        self.initial_z = float(self.initial_pose[2])
        self.set_instruction(instruction)
        self.evaluation_protocol = EVAL_PROTOCOL

    def load_actors(self):
        super().load_actors()
        self.mug = self.target
        sign = -1 if self.bottle_side == 'left' else 1
        xy = [sign * .20 + self.bottle_rng.uniform(-.003, .003),
              -.10 + self.bottle_rng.uniform(-.003, .003)]
        self.bottle = create_actor(
            self, sapien.Pose([*xy, .741], [np.sqrt(.5), np.sqrt(.5), 0, 0]),
            modelname=str(self.asset_root / 'bottle'), model_id=0, convex=True,
        )
        self.bottle.set_mass(.10)
        rigid = next(c for c in self.bottle.actor.get_components()
                     if isinstance(c, sapien.physx.PhysxRigidDynamicComponent))
        for shape in rigid.get_collision_shapes():
            shape.set_contact_offset(.001)

    def _finger_contacts(self, actor, handle_only=False):
        fingers = {arm: {joint.child_link.get_name()
                        for joint, _, _ in getattr(self.robot, arm + '_gripper')}
                   for arm in ('left', 'right')}
        touched = {arm: set() for arm in fingers}
        inverse_pose = np.linalg.inv(actor.get_pose().to_transformation_matrix())
        for contact in self.scene.get_contacts():
            bodies = {body.entity.name for body in contact.bodies}
            if actor.get_name() not in bodies:
                continue
            for point in contact.points:
                if np.linalg.norm(point.impulse) <= 1e-8:
                    continue
                if handle_only and (inverse_pose @ np.r_[point.position, 1.])[0] <= .042:
                    continue
                for arm, names in fingers.items():
                    touched[arm].update(names.intersection(bodies))
        return {arm: sorted(names) for arm, names in touched.items()}

    def outcome(self):
        target_contacts = self._finger_contacts(self.target)
        grasp_contacts = (self._finger_contacts(self.target, handle_only=True)
                          if self.kind == 'mug' else target_contacts)
        distractor_contacts = self._finger_contacts(self.distractor)
        lift = float(self.target.get_pose().p[2] - self.initial_z)
        grasp_fingers = grasp_contacts[self.side]
        return dict(
            protocol=EVAL_PROTOCOL, target_kind=self.kind, instruction=self.get_instruction(),
            lift_m=lift, handle_contact_fingers=grasp_fingers if self.kind == 'mug' else [],
            target_finger_contacts=target_contacts, distractor_finger_contacts=distractor_contacts,
            target_contact=bool(any(target_contacts.values())),
            distractor_contact=bool(any(distractor_contacts.values())),
            distractor_lift_m=float(self.distractor.get_pose().p[2] -
                                    self.initial_object_poses[self.distractor_kind][2]),
            success=bool(lift > .04 and len(grasp_fingers) >= 2),
        )
