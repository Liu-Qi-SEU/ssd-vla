"""Three seen category/side pairs, with plate/right strictly held out."""
TRAIN_COMBINATIONS = (('bowl', 'left'), ('bowl', 'right'), ('plate', 'left'))
OOD_COMBINATION = ('plate', 'right')

def instruction(target, destination, arm=None):
    assert target in ('bowl', 'plate') and destination in ('left', 'right')
    return f'Stack the {target} on the wooden board onto the {destination} {target}.'

def layout_assignment(index, destination):
    assert destination in ('left', 'right')
    return destination, destination == 'left'
