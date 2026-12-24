"""Pure-Python Task6 protocol shared by simulation and CPU verification."""
TRAIN_COMBINATIONS = ()
OOD_CONDITIONS = (('plate', 'shelf'), ('plate', 'food_tray'))


def layout_assignment(index):
    return ('left' if index % 2 == 0 else 'right',
            (index // 2 + index % 2) % 2 == 0)


def instruction(target, destination, arm):
    assert arm in ('left', 'right')
    return (f'Initially, you are holding a {target} in your {arm} gripper. '
            f'Place the {target} on the {destination.replace("_", " ")}.')
