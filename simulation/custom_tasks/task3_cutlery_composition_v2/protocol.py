"""Explicit balanced quotas; no success-driven reassignment of difficult cells."""
COMBINATIONS = [('spoon','holder'), ('spoon','bowl'), ('knife','bowl'), ('knife','holder')]


def instruction(tool, destination, variant, arm):
    prefix = f'Initially, you are holding a {tool} in your {arm} gripper. ' if variant == 'held' else ''
    return prefix + f'Place the {tool} in the {destination}.'


def plan():
    rows = []
    for variant in ['full', 'held']:
        for split, count, base in [('train',50,930000), ('evaluation',25,1030000)]:
            index = 0
            for c, (tool,destination) in enumerate(COMBINATIONS[:3] if split=='train' else COMBINATIONS):
                cells = [('left','left'),('right','right'),('left','right'),('right','left')]
                if split=='evaluation':
                    offset=[0,1,3,2][c]
                    cells=cells[offset:]+cells[:offset]
                elif c % 2: cells = cells[2:] + cells[:2]
                for i in range(count):
                    if variant == 'held':
                        arm, target_side = cells[i % 4]
                        bowl_left = (target_side == 'left') == (destination == 'bowl')
                    else:
                        bowl_left = (i + c//2) % 2 == 0
                        source_left = bowl_left if destination=='holder' else not bowl_left
                        arm = 'left' if source_left else 'right'
                    target_left = bowl_left if destination=='bowl' else not bowl_left
                    seed=base+i+10000*c
                    if variant=='held':seed=base+10000*(tool=='knife')+100*(2*(arm=='right')+bowl_left)+i//4
                    rows.append(dict(variant=variant,split=split,index=index,target=tool,destination=destination,
                                     arm=arm,bowl_left=bowl_left,target_side='left' if target_left else 'right',
                                     seed=seed,attempt=0,status='pending'))
                    index += 1
    return rows
