"""Fixed evaluation-only contract for C6 policies on the low two-level Rack."""
PROTOCOL = 'comb6_vi_rack_same_side_v1'
CONDITIONS = {f'ood_{target}_to_rack': target for target in ('cup','bowl','plate')}


def instruction(target, destination, arm):
    assert target in CONDITIONS.values() and destination == 'rack'
    assert arm in ('left','right')
    return (f'Initially, you are holding a {target} in your {arm} gripper. '
            f'Place the {target} on the rack.')


def verify_scene(scene, destination='rack'):
    assert destination == 'rack'
    arm=scene['execution_arm'];target=scene['target'];sign=-1 if arm=='left' else 1
    assert target in CONDITIONS.values() and set(scene['objects'])=={target}
    assert set(scene['supports'])=={'rack','food_tray'}
    assert scene['rack_on_left']==(arm=='left')
    rack_x=scene['supports']['rack']['position'][0]
    tray_x=scene['supports']['food_tray']['position'][0]
    assert sign*rack_x>0 and sign*tray_x<0
    assert sign*scene['objects'][target]['position'][0]>0
    return dict(protocol=PROTOCOL,execution_arm=arm,target=target,destination='rack',
                target_side=arm,target_x_m=rack_x,other_support_x_m=tray_x,
                same_side_verified=True)
