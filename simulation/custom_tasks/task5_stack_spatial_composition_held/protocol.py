"""Task5-Held: stack a physically held object, with plate/right held out."""
TRAIN_COMBINATIONS = (('bowl', 'left'), ('bowl', 'right'), ('plate', 'left'))
OOD_COMBINATION = ('plate', 'right')


def instruction(target, destination, arm):
    assert target in ('bowl', 'plate')
    assert destination in ('left', 'right') and arm in ('left', 'right')
    return (f'Initially, you are holding a {target} in your {arm} gripper. '
            f'Stack the {target} onto the {destination} {target}.')
