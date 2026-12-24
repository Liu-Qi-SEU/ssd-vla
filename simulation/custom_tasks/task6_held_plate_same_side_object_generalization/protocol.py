"""Versioned, destination-specific initial-state contract (no simulator import)."""
PROTOCOL = 'comb6_vi_plate_same_side_v2'
CONDITIONS = {'ood_plate_to_shelf': 'shelf', 'ood_plate_to_food_tray': 'food_tray'}


def shelf_on_left(arm, destination):
    assert arm in ('left', 'right') and destination in CONDITIONS.values()
    return (arm == 'left') == (destination == 'shelf')


def verify_scene(scene, destination):
    arm = scene['execution_arm']
    expected = shelf_on_left(arm, destination)
    assert scene['shelf_on_left'] == expected, (arm, destination, scene['shelf_on_left'])
    target_x = scene['supports'][destination]['position'][0]
    other = 'food_tray' if destination == 'shelf' else 'shelf'
    other_x = scene['supports'][other]['position'][0]
    sign = -1 if arm == 'left' else 1
    assert sign * target_x > 0 and sign * other_x < 0, (arm, destination, target_x, other_x)
    assert sign * scene['objects']['plate']['position'][0] > 0
    return dict(protocol=PROTOCOL, execution_arm=arm, destination=destination,
                target_side=arm, target_x_m=target_x, other_support_x_m=other_x,
                same_side_verified=True)
