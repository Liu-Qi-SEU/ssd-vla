"""Wide Holder v2: stable knife placement, ignoring robot/Holder collision.

Use the complete physical rollout outcome produced by Task3Held; retain the
recorded collision impulse as diagnostic evidence without using it in success.
"""

PROTOCOL = 'comb3_held_original_instruction_wide_holder40_no_collision_v2'
CRITERION = 'task3_held_wide_holder_release_inside_stable125_no_robot_holder_impulse_v2'
SOURCE_PROTOCOL = 'comb3_held_original_instruction_wide_holder40_v1'
SOURCE_CRITERION = 'task3_held_original_contact_stable125_release_inside_v1'


def score(outcome):
    """Return the original outcome plus the revised physical success decision."""
    revised = dict(outcome)
    revised['success'] = bool(
        outcome['stable_physics_steps'] >= 125
        and outcome['gripper'] > 0.8
        and outcome['inside_vertex_fraction'] > 0.1
    )
    return revised
