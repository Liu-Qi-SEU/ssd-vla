"""Two language conditions share exactly the same physical initial states."""
PROTOCOL = 'comb6_plate_two_identical_shelves_spatial_choice_v1'
CRITERION = 'spatial_shelf_stable_support_inactive_tcp3cm_v1'
CONDITIONS = {'plate_to_left_shelf': 'left', 'plate_to_right_shelf': 'right'}
INACTIVE_TCP_LIMIT_M = .03


def instruction(arm, side):
    assert arm in ('left', 'right') and side in ('left', 'right')
    other = 'right' if arm == 'left' else 'left'
    return (f'Initially, you are holding a plate in your {arm} gripper. '
            f'Place the plate on the upper surface of the {side} shelf. '
            f'Left and right are from the robot\'s perspective. Keep your {other} hand in place.')


def verify_scene(scene):
    assert set(scene['objects']) == {'plate'}
    assert set(scene['supports']) == {'shelf_left', 'shelf_right'}
    assert scene['execution_arm'] in ('left', 'right')
    left, right = [scene['supports']['shelf_' + side]['position'] for side in ('left', 'right')]
    assert left[0] < 0 < right[0]
    gap = right[0] - left[0] - .48
    assert gap >= .015, ('Overlapping shelves', gap)
    assert abs(left[1] - right[1]) < .02 and abs(left[2] - right[2]) < 1e-6
    sign = -1 if scene['execution_arm'] == 'left' else 1
    assert sign * scene['objects']['plate']['position'][0] > 0
    return dict(protocol=PROTOCOL, two_identical_shelves=True, support_gap_x_m=gap,
                side_definition='robot_frame_negative_x_left_positive_x_right', single_held_target=True)


def score_outcome(placement):
    import math
    result = dict(placement)
    maximum = float(result['inactive_ee_max_translation'])
    within = math.isfinite(maximum) and 0 <= maximum <= INACTIVE_TCP_LIMIT_M
    result.update(success_criterion=CRITERION, base_success_criterion='stable_support_v2',
                  inactive_tcp_max_displacement_m=INACTIVE_TCP_LIMIT_M,
                  inactive_tcp_within_limit=within, inactive_tcp_violation=not within,
                  success=bool(result['placement_success'] and within))
    return result
