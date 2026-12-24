"""Paired scenes and balanced ID object-name instructions, frozen before collection."""
def specification(index, *, pilot=False):
    if not 0 <= index < (4 if pilot else 100):
        raise ValueError('Task8 index out of range')
    pair=index//2
    bin_left=(pair%2==0)
    target='bin' if index%2==0 else 'drawer'
    target_left=bin_left if target=='bin' else not bin_left
    return dict(task=8,task_name='task8_open_bin_drawer',split='pilot' if pilot else 'train',
        index=index,scene_pair=pair,bin_left=bin_left,target=target,
        seed=(889000 if pilot else 880000)+pair,
        expected_arm='left' if target_left else 'right',
        instruction='Open the trash bin.' if target=='bin' else 'Open the drawer.')
