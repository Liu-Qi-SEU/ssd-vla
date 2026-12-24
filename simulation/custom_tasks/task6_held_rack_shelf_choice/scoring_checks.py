"""Exercise real inherited event counters with controlled contact/pose evidence."""
from types import SimpleNamespace as NS
import numpy as np
from .task import RackShelfChoiceTask


def verify_scoring():
    def sample(contact='rack', inactive=0., opened=True, at_height=True, steps=125):
        t=RackShelfChoiceTask.__new__(RackShelfChoiceTask)
        position=np.array([-.23,-.12,.8262746627+(0 if at_height else .10)])
        obj=NS(get_pose=lambda:NS(p=position,q=np.array([.70710678,.70710678,0.,0.])),get_name=lambda:'plate')
        t.objects={'plate':obj};t.target_category='plate';t.destination='rack'
        t.supports={k:NS(get_name=lambda k=k:k) for k in ['rack','black_shelf']}
        t.goal_positions={'rack':[-.23,-.12,.8262746627],'black_shelf':[-.23,.22,.8262746627]}
        t.scene_config={'stable_steps':125,'distractor_tolerance':.015,'robot_support_impulse_tolerance':.02}
        contacts=[] if contact is None else [NS(bodies=[NS(entity=NS(name='plate')),NS(entity=NS(name=contact))])]
        t.scene=NS(get_contacts=lambda:contacts)
        t.execution_arm='left';t.inactive_arm='right';t.inactive_ee_initial=np.zeros(3)
        t.get_arm_pose=lambda arm:([0.,0.,0.] if arm=='left' else [inactive,0.,0.])+[1.,0.,0.,0.]
        t.active_gripper_open=lambda:opened;t.footprint_inside=lambda:True
        t.previous_position=position.copy();t.robot_links=set();t.release_ee_position=None
        t.inactive_ee_max_translation=0.;t.max_support_robot_impulse=0.;t.max_distractor_translation=0.;t.max_grasp_drift=0.
        t.stable_count=t.placement_stable_count=0;t.support_contact=False;t.success_criterion='stable_support_v2'
        t.support_contact_ever={k:False for k in t.supports};t.support_stable_counts={k:0 for k in t.supports};t.support_max_stable_counts={k:0 for k in t.supports}
        t.first_stable_support=t.first_contact_support=None;t.rack_front=True;t.fixture_clearance=.06
        for _ in range(steps):t.record_events()
        return t.outcome()
    assert sample()['success']
    assert not sample(contact='black_shelf')['success'] and sample(contact='black_shelf')['first_stable_support']=='black_shelf'
    assert not sample(contact=None)['success']
    assert not sample(opened=False)['success']
    assert not sample(at_height=False)['success']
    assert not sample(steps=124)['success']
    assert sample(inactive=.03)['success']
    assert not sample(inactive=.030001)['success']
    assert sample(inactive=.030001)['selection_correct']
    return dict(passed=True,checks=9,scope='actual_task_event_counters_and_outcome')
