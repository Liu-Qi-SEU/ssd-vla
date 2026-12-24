"""Task7: open the designated drawer by 5 cm; retain the native safety checks."""
from copy import deepcopy

CRITERION = 'task7_open5cm_release_withdraw_stable125_v1'
MINIMUM_OPENING_M = 0.05


def configure_scene(config, experiment):
    assert experiment.get('success_criterion', CRITERION) == CRITERION
    assert experiment.get('minimum_opening_m', MINIMUM_OPENING_M) == MINIMUM_OPENING_M
    result = deepcopy(config)
    result['scene']['minimum_opening'] = MINIMUM_OPENING_M
    return result


def install(task):
    """Attach protocol identity only; native events and success logic are retained."""
    assert task.scene_config['minimum_opening'] == MINIMUM_OPENING_M
    native_outcome = task.outcome

    def outcome():
        result = native_outcome()
        result.update(success_criterion=CRITERION, minimum_opening_m=MINIMUM_OPENING_M)
        return result

    task.outcome = outcome
