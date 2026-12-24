"""Fixed evaluation-only contract for C6 policies on the low two-level Shelf."""
PROTOCOL = 'comb6_vi_plate_s06_shelf_same_side_v1'
CONDITIONS = {'ood_plate_to_shelf': 'plate'}


def instruction(target, destination, arm):
    assert target in CONDITIONS.values() and destination == 'shelf'
    assert arm in ('left','right')
    return (f'Initially, you are holding a {target} in your {arm} gripper. '
            f'Place the {target} on the shelf.')


def verify_scene(scene, destination='shelf'):
    assert destination == 'shelf'
    arm=scene['execution_arm'];target=scene['target'];sign=-1 if arm=='left' else 1
    assert target in CONDITIONS.values() and set(scene['objects'])=={target}
    assert set(scene['supports'])=={'shelf','food_tray'}
    assert scene['shelf_on_left']==(arm=='left')
    shelf_x=scene['supports']['shelf']['position'][0]
    tray_x=scene['supports']['food_tray']['position'][0]
    assert sign*shelf_x>0 and sign*tray_x<0
    # Fixed source metadata: shelf half-width24cm, tray half-width15.35cm.
    # Account conservatively for each support's full collision envelope.
    support_gap=abs(shelf_x-tray_x)-.24-.1535
    assert support_gap>.005,('Static supports overlap',support_gap)
    assert sign*scene['objects'][target]['position'][0]>0
    return dict(protocol=PROTOCOL,execution_arm=arm,target=target,destination='shelf',
                target_side=arm,target_x_m=shelf_x,other_support_x_m=tray_x,
                support_gap_x_m=support_gap,same_side_verified=True)
