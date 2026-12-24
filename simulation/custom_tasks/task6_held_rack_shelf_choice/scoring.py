"""Versioned placement scores from physical contact and stability evidence."""
from copy import deepcopy
from .protocol import CRITERION, CRITERIA, NO_BLACK_SHELF_CONTACT_CRITERION


def score_outcome(outcome, criterion):
    if criterion not in CRITERIA:
        raise ValueError(f'Unknown Rack/Shelf success criterion: {criterion}')
    result = deepcopy(outcome)
    assert type(result['placement_success']) is bool
    passed = result['placement_success'] and result['inactive_ee_max_translation'] <= .03
    result.update(success_criterion=criterion, success=bool(passed))
    if criterion == NO_BLACK_SHELF_CONTACT_CRITERION:
        # This latch is observed after every physics step from policy handoff.
        # It includes any Plate/Shelf collision, including while still grasped.
        contact = result['support_contact_ever']['black_shelf']
        if type(contact) is not bool:
            raise ValueError('A boolean full-episode Plate/Shelf contact latch is required')
        result.update(success=bool(passed and not contact),
            plate_black_shelf_contact_ever=contact,
            black_shelf_contact_violation=contact,
            success_without_black_shelf_contact_rule=bool(passed))
    return result
