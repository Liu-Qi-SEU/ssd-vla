"""Deterministic task definitions; no simulator ground truth is policy input."""

def specification(task, split, index, *, include_markers=True):
    if task == 7:
        # Independent bits, all combinations represented in train and test.
        target_side = index % 2
        red_left = bool((index // 2) % 2 == 0)
        cup_left = bool((index // 4) % 2 == 0)
        color = 'red' if (target_side == 0) == red_left else 'blue'
        marker = 'cup' if (target_side == 0) == cup_left else 'bowl'
        text = f'Open the {color} drawer.' if split == 'train' or not include_markers else f'Open the drawer below the {marker}.'
        return dict(task=7, split=split, index=index, target_side=target_side,
                    red_left=red_left, cup_left=cup_left, target=color, marker=marker,
                    instruction=text, expected_arm='left' if target_side==0 else 'right')
    if split == 'train':
        layout, condition = divmod(index, 3)
        tool, color = [('knife','red'),('knife','blue'),('spoon','red')][condition]
    else:
        layout=index; tool,color='spoon','blue'
    arm='left' if layout%2==0 else 'right'
    red_left=bool((layout//2)%2==0)
    return dict(task=8, split=split,index=index,layout=layout,target=tool,
                destination=color,red_left=red_left,expected_arm=arm,
                instruction=f'Initially, you are holding a {tool} in your {arm} gripper. Insert the {tool} into the {color} holder.')
