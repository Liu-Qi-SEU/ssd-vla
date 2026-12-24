"""Frozen color/category destination choice; no fine placement requirement."""
PROTOCOL = 'comb6_plate_ivory_rack_black_shelf_side_by_side_v2'
CRITERION = 'rack_choice_stable_support_inactive_tcp3cm_v1'
NO_BLACK_SHELF_CONTACT_CRITERION = 'rack_choice_no_black_shelf_contact_inactive_tcp3cm_v2'
CRITERIA = (CRITERION, NO_BLACK_SHELF_CONTACT_CRITERION)
CONDITION = 'plate_to_ivory_rack'


def instruction(target, destination, arm):
    assert target == 'plate' and destination == 'rack' and arm in ('left', 'right')
    other = 'right' if arm == 'left' else 'left'
    return (f'Initially, you are holding a plate in your {arm} gripper. '
            f'Place the plate on the ivory-colored rack. Keep your {other} hand in place.')


def verify_scene(scene, destination='rack'):
    assert destination == 'rack' and scene['target'] == 'plate'
    assert set(scene['objects']) == {'plate'}
    assert set(scene['supports']) == {'rack', 'black_shelf'}
    arm = scene['execution_arm']; sign = -1 if arm == 'left' else 1
    assert sign * scene['objects']['plate']['position'][0] > 0
    rack = scene['supports']['rack']['position']
    shelf = scene['supports']['black_shelf']['position']
    assert sign*rack[0] > 0 and sign*shelf[0] < 0
    assert scene['support_layout'] == 'side_by_side'
    assert abs(rack[1]-shelf[1]) <= .017
    assert abs(rack[0]-shelf[0]) > .43
    return dict(protocol=PROTOCOL, execution_arm=arm, destination='rack',
                same_side_verified=True, two_destinations=True,
                support_layout='side_by_side', rack_side=arm,
                lateral_separation_m=abs(rack[0]-shelf[0]), depth_difference_m=abs(rack[1]-shelf[1]),
                rack_material='ivory', distractor_asset='native_black_074_displaystand_base4_scale2')
