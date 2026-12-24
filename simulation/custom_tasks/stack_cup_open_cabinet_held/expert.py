"""Simple Cartesian experts on the exact reviewed SAPIEN primitives and robot."""
import ssd_paths as paths
from pathlib import Path
import hashlib
import json
import math
import subprocess
import time


def specification(index, pilot=False):
    pair=index//2
    return dict(index=index,pair=pair,seed=(1020000 if pilot else 1030000)+pair,
        cups_left=pair%2==0,target='stack' if index%2==0 else 'open',
        instruction='Stack cup.' if index%2==0 else 'Open cabinet.',pilot=pilot)


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def collect_episode(task,cameras,review,update_wrist,out,cfg,spec,camera_proof):
    import numpy as np
    import sapien
    import transforms3d as t3d
    from PIL import Image
    robot=task.robot;scene=task.scene;joints=robot.get_active_joints();links=robot.get_links()
    model=robot.create_pinocchio_model();source,receiver=task.cups
    stack_arm='left' if spec['cups_left'] else 'right'
    active=stack_arm if spec['target']=='stack' else ('right' if stack_arm=='left' else 'left')
    inactive='right' if active=='left' else 'left';dt=1/250
    frames=[];samples=[];commands=[];phases=[];physics=0;stage='initial'
    max_inactive=0.;initial_ee={};history=[];handle_contact=False;handle_contact_during_push=False
    direct_mode=cfg['scene'].get('cabinet_motion_mode')=='direct_closed_handle_push_v5'
    global_rotation=np.diag([1.,-1.,-1.])
    arm_indices={arm:[joints.index(robot.find_joint_by_name(f'{prefix}_joint{k}')) for k in range(1,7)]
        for arm,prefix in [('left','fl'),('right','fr')]}
    finger_indices={arm:[joints.index(robot.find_joint_by_name(f'{prefix}_joint{k}')) for k in (7,8)]
        for arm,prefix in [('left','fl'),('right','fr')]}
    prefixes=dict(left='fl',right='fr')
    def flange(arm):
        return robot.find_link_by_name(prefixes[arm]+'_link6').get_pose()
    def ee(arm):
        p=robot.find_joint_by_name(prefixes[arm]+'_joint6').global_pose
        return np.r_[p.p,t3d.quaternions.mat2quat(t3d.quaternions.quat2mat(p.q)@global_rotation)]
    def state():
        values={}
        q=np.array([j.get_drive_target()[0] for j in joints])
        for arm in ('left','right'):
            values[arm+'_arm_joint_states']=q[arm_indices[arm]].copy()
            values[arm+'_ee_joint_states']=np.array([np.clip((q[finger_indices[arm][0]]+.01)/.055,0,1)])
            values[arm+'_ee_poses']=ee(arm)
        return values
    def capture():
        update_wrist();scene.update_render();rgb={}
        for name,camera in cameras.items():
            camera.take_picture();rgb[name]=np.clip(camera.get_picture('Color')[...,:3]*255,0,255).astype(np.uint8)
        frames.append(rgb);samples.append(state());phases.append(stage)
    def record_state():
        return dict(cups=[dict(position=a.get_pose().p.tolist(),quaternion=a.get_pose().q.tolist()) for a in task.cups],
            qpos=robot.get_qpos().tolist(),qvel=robot.get_qvel().tolist(),
            drive_targets=[float(j.get_drive_target()[0]) for j in joints],
            left_ee=ee('left').tolist(),right_ee=ee('right').tolist(),
            cabinet_root=task.cabinet.get_root_pose().p.tolist(),door_qpos=task.cabinet.get_qpos().tolist())
    initial=record_state();initial_ee={arm:ee(arm)[:3].copy() for arm in ('left','right')}
    assert abs(source.get_pose().p[0])>abs(receiver.get_pose().p[0])+.035
    assert source.get_pose().p[2]>.83 and task.held_proof['both_finger_contact_steps']==125
    capture()
    def step(n):
        nonlocal physics,max_inactive,handle_contact,handle_contact_during_push
        for _ in range(n):
            robot.set_qf(robot.compute_passive_force(gravity=True,coriolis_and_centrifugal=True))
            scene.step();physics+=1
            max_inactive=max(max_inactive,float(np.linalg.norm(ee(inactive)[:3]-initial_ee[inactive])))
            if spec['target']=='open':
                for contact in scene.get_contacts():
                    names={b.entity.name for b in contact.bodies}
                    if 'cabinet_sliding_door' in names and names&{prefixes[active]+'_link7',prefixes[active]+'_link8'}:
                        valid=bool(contact.points)
                        if direct_mode:
                            side=1 if spec['cups_left'] else -1
                            center=task.cabinet.get_root_pose().p+np.array([
                                side*(.214*.6-float(task.cabinet.get_qpos()[0])),-.2215*.6,.1*.6])
                            valid=any(np.all(abs(np.asarray(point.position)-center)<np.array([.014,.014,.054]))
                                      for point in contact.points)
                        if valid:
                            handle_contact=True
                            if stage=='slide_inward':handle_contact_during_push=True
            if direct_mode and spec['target']=='open' and physics%5==0:
                current=flange(active)
                history.append(dict(physics_step=physics,stage=stage,position=current.p.tolist(),
                    quaternion=current.q.tolist(),door_opening_m=float(task.cabinet.get_qpos()[0])))
            if physics%cfg['collection']['save_every_physics_steps']==0:capture()
    def grip(arm,value):
        for i in finger_indices[arm]:joints[i].set_drive_target(-.01+.055*value)
        commands.append(dict(type='gripper',arm=arm,value=value));step(150)
    def move(arm,target,seconds=None):
        nonlocal stage
        start=flange(arm);target=np.array(target,dtype=float)
        distance=float(np.linalg.norm(target-start.p));duration=seconds or max(.7,distance/.075)
        knots=max(2,int(np.ceil(duration*50)))
        q=robot.get_qpos().copy();mask=np.zeros(robot.dof,dtype=np.int32);mask[arm_indices[arm]]=1
        idx=list(links).index(robot.find_link_by_name(prefixes[arm]+'_link6'))
        planned=[]
        for u in np.linspace(0,1,knots):
            s=u*u*u*(10+u*(-15+6*u))
            goal=robot.get_root_pose().inv()*sapien.Pose(start.p+(target-start.p)*s,start.q)
            sol,ok,error=model.compute_inverse_kinematics(idx,goal,initial_qpos=q,active_qmask=mask,
                eps=1e-5,max_iterations=400,dt=.4,damp=1e-6)
            if not ok:raise RuntimeError('Cartesian IK failed '+stage+' '+str(error))
            sol=np.asarray(sol)
            if np.max(abs(sol[arm_indices[arm]]))>np.pi-.02:raise RuntimeError('Joint bound '+stage)
            jump=float(np.max(abs(sol[arm_indices[arm]]-q[arm_indices[arm]])))
            if jump>.16:
                print('IK_JUMP',stage,u,jump,'from',q[arm_indices[arm]].tolist(),'to',sol[arm_indices[arm]].tolist(),flush=True)
            if jump>.5:raise RuntimeError('Joint branch jump '+stage)
            planned.append(sol[arm_indices[arm]].copy());q=sol
        travel=np.sum(abs(np.diff(planned,axis=0)),axis=0)
        if max(travel)>np.pi:raise RuntimeError('Excessive joint travel '+stage)
        commands.append(dict(type='line',arm=arm,stage=stage,from_xyz=start.p.tolist(),to_xyz=target.tolist(),
            quaternion=start.q.tolist(),seconds=duration,max_joint_travel_rad=float(max(travel))))
        previous=robot.get_qpos()[arm_indices[arm]].copy()
        for values in planned:
            subdivisions=max(1,int(np.ceil(np.max(abs(values-previous))/.02)))
            for fraction in np.linspace(0,1,subdivisions+1)[1:]:
                for i,value in zip(arm_indices[arm],previous+(values-previous)*fraction):joints[i].set_drive_target(float(value))
                step(5)
            previous=values
        step(40)
        residual=float(np.linalg.norm(flange(arm).p-target))
        print('MOVE_END',stage,'target',target.tolist(),'actual',flange(arm).p.tolist(),'residual',residual,flush=True)
        # Contact-constrained pushing does not reach a commanded free-space
        # endpoint exactly; final opening is scored from the real joint.
        limit=.05 if stage=='slide_inward' else (.015 if spec['target']=='stack' else .035)
        if residual>limit:raise RuntimeError('Cartesian tracking error '+stage+' '+str(residual))
    def orient_free_arm(arm,pose):
        # Only free arm approach may turn once to align with the handle; slide
        # and exit then maintain that orientation. Held arm never rotates.
        idx=list(links).index(robot.find_link_by_name(prefixes[arm]+'_link6'))
        mask=np.zeros(robot.dof,dtype=np.int32);mask[arm_indices[arm]]=1
        q=robot.get_qpos().copy();goal=robot.get_root_pose().inv()*pose
        seeds=[q]
        held_seed=paths.PROJECT_DIR / 'configs/comb10_ik_seeds.json'
        for record in json.loads(held_seed.read_text())['initial_layouts']:
            if record['held_initialization']['arm']==arm:
                qs=q.copy();qs[arm_indices[arm]]=np.array(record['held_initialization']['qpos'])[arm_indices[arm]];seeds.append(qs)
        for a in [0.6,-0.6,1.2,-1.2]:
            qs=q.copy();qs[arm_indices[arm]]=[a,.7,1.0,-.5,.4,0.];seeds.append(qs)
        choices=[]
        for seed in seeds:
            sol,ok,error=model.compute_inverse_kinematics(idx,goal,initial_qpos=seed,active_qmask=mask,
                eps=1e-5,max_iterations=1000,dt=.2,damp=1e-6)
            sol=np.asarray(sol)
            if ok and np.max(abs(sol[arm_indices[arm]]))<np.pi-.02:
                choices.append(sol)
        if not choices:raise RuntimeError('Handle approach IK failed')
        target=min(choices,key=lambda s:float(np.linalg.norm(s[arm_indices[arm]]-q[arm_indices[arm]])))
        delta=target[arm_indices[arm]]-q[arm_indices[arm]]
        commands.append(dict(type='free_arm_handle_approach',arm=arm,target=target[arm_indices[arm]].tolist()))
        for u in np.linspace(0,1,120):
            s=u*u*u*(10+u*(-15+6*u))
            for i,value in zip(arm_indices[arm],q[arm_indices[arm]]+s*delta):joints[i].set_drive_target(float(value))
            step(5)
        step(100)
        print('HANDLE_APPROACH_END','target',pose.p.tolist(),'actual',flange(arm).p.tolist(),
            'q',robot.get_qpos()[arm_indices[arm]].tolist(),flush=True)
    def reach_handle_directly(arm,pose,seconds=4.):
        """Straight Cartesian reach with only the shortest orientation change."""
        start=flange(arm);q=robot.get_qpos().copy()
        idx=list(links).index(robot.find_link_by_name(prefixes[arm]+'_link6'))
        mask=np.zeros(robot.dof,dtype=np.int32);mask[arm_indices[arm]]=1
        a=np.asarray(start.q,dtype=float);b=np.asarray(pose.q,dtype=float)
        if np.dot(a,b)<0:b=-b
        angle=np.arccos(np.clip(np.dot(a,b),-1,1))
        planned=[]
        for u in np.linspace(0,1,int(seconds*50)+1):
            s=u*u*u*(10+u*(-15+6*u))
            rotation=(np.sin((1-s)*angle)*a+np.sin(s*angle)*b)/np.sin(angle) if angle>1e-6 else a
            goal=robot.get_root_pose().inv()*sapien.Pose(start.p+(pose.p-start.p)*s,rotation)
            sol,ok,error=model.compute_inverse_kinematics(idx,goal,initial_qpos=q,active_qmask=mask,
                eps=1e-5,max_iterations=600,dt=.3,damp=1e-6)
            sol=np.asarray(sol);jump=float(np.max(abs(sol[arm_indices[arm]]-q[arm_indices[arm]])))
            if not ok or jump>.16 or np.max(abs(sol[arm_indices[arm]]))>np.pi-.02:
                raise RuntimeError(f'Direct handle reach IK at {u}: {ok}, {error}, jump={jump}')
            planned.append(sol[arm_indices[arm]].copy());q=sol
        commands.append(dict(type='direct_cartesian_reach',arm=arm,stage=stage,from_xyz=start.p.tolist(),
            to_xyz=pose.p.tolist(),from_quaternion=start.q.tolist(),to_quaternion=pose.q.tolist(),
            shortest_rotation_degrees=float(np.rad2deg(2*angle)),seconds=seconds))
        for values in planned:
            for i,value in zip(arm_indices[arm],values):joints[i].set_drive_target(float(value))
            step(5)
        step(250)
        residual=float(np.linalg.norm(flange(arm).p-pose.p))
        print('DIRECT_REACH_END',pose.p.tolist(),flange(arm).p.tolist(),residual,flush=True)
        write(out/'direct_reach_probe.json',dict(target=pose.p.tolist(),actual=flange(arm).p.tolist(),
            residual=residual,contacts=[dict(bodies=[b.entity.name for b in c.bodies],
                impulses=[np.asarray(v.impulse).tolist() for v in c.points]) for c in scene.get_contacts()]))
        if residual>.015:raise RuntimeError('Direct handle reach tracking '+str(residual))
    try:
        step(75)
        if spec['target']=='stack':
            stage='translate_inward_above_receiver'
            offset=receiver.get_pose().p[:2]-source.get_pose().p[:2]
            goal=flange(active).p.copy();goal[:2]+=offset
            move(active,goal)
            stage='vertical_lower'
            release=receiver.get_pose().p[2]+cfg['scene']['stack_release_bottom_above_receiver_m']
            goal=flange(active).p.copy();goal[2]+=release-source.get_pose().p[2]
            move(active,goal,1.5)
            stage='release_cup';grip(active,1.)
            stage='withdraw_side'
            direction=t3d.quaternions.quat2mat(flange(active).q)[:,0]
            move(active,flange(active).p-.065*direction,1.)
            stage='stable_nesting';step(300)
            p=source.get_pose();relative=p.p-receiver.get_pose().p
            up=t3d.quaternions.quat2mat(p.q)@np.array([0.,1.,0.])
            tilt=float(np.rad2deg(np.arccos(np.clip(up[2],-1,1))))
            contacts=any({source.name,receiver.name} <= {b.entity.name for b in c.bodies} and c.points for c in scene.get_contacts())
            before=p.p.copy();stage='final_hold';step(125)
            drift=float(np.linalg.norm(source.get_pose().p-before))
            outcome=dict(success=bool(contacts and np.linalg.norm(relative[:2])<.015 and .025<relative[2]<.065 and
                tilt<cfg['scene']['max_cup_tilt_degrees'] and drift<.001 and max_inactive<cfg['scene']['inactive_tcp_tolerance_m']),
                nested_real_contact=bool(contacts),relative_position_m=relative.tolist(),tilt_degrees=tilt,stable_drift_m=drift)
        else:
            side=1 if spec['cups_left'] else -1
            root=task.cabinet.get_root_pose().p
            direct=direct_mode
            if direct:
                handle=root+np.array([side*.214*.6,-.2215*.6,.1*.6])
                pitch=cfg['scene'].get('handle_approach_pitch_rad',.15)
                approach=np.array([0.,np.cos(pitch),-np.sin(pitch)])
                # Native home flange already points forward with this closing
                # axis. Preserve its roll instead of flipping the wrist 180deg.
                closing=np.array([-1.,0.,0.])
                rotation=np.column_stack((approach,closing,np.cross(approach,closing)))
                tip=handle+np.array([side*cfg['scene'].get('handle_tip_outside_offset_m',.020),0.,
                    cfg['scene'].get('handle_tip_z_offset_m',.015)])
                pre=tip-cfg['scene'].get('handle_flange_to_tip_m',.11)*approach
                pre[1]-=cfg['scene'].get('handle_front_clearance_m',.035)
                stage='close_before_direct_reach';grip(active,0.)
                stage='direct_reach_closed_handle'
                reach_handle_directly(active,sapien.Pose(pre,t3d.quaternions.mat2quat(rotation)))
                stage='contact_outer_handle'
                move(active,flange(active).p+np.array([0.,cfg['scene'].get('handle_front_clearance_m',.035),0.]),1.)
                door_joint=task.cabinet.get_active_joints()[0]
                door_joint.set_drive_property(stiffness=0,damping=2)
                stage='slide_inward'
                move(active,flange(active).p+np.array([-side*cfg['scene']['door_opening_m'],0,0]),2.)
                stage='withdraw_from_handle';move(active,flange(active).p+np.array([0.,-.06,0.]),1.)
                stage='stable_open';step(250)
                opening=float(task.cabinet.get_qpos()[0])
                held_drift=float(np.linalg.norm(source.get_pose().p-np.array(initial['cups'][0]['position'])))
                slide=[h for h in history if h['stage']=='slide_inward']
                yz=np.array([h['position'][1:] for h in slide]);quats=np.array([h['quaternion'] for h in slide])
                lateral_error=float(np.max(np.linalg.norm(yz-yz[0],axis=1)))
                turn=float(np.max(np.rad2deg(2*np.arccos(np.clip(abs(quats@quats[0]),-1,1)))))
                reach=next(c for c in commands if c['type']=='direct_cartesian_reach')
                quality=dict(push_yz_max_deviation_m=lateral_error,push_max_rotation_degrees=turn,
                    approach_rotation_degrees=reach['shortest_rotation_degrees'],
                    no_overhead_waypoint=True,closed_before_reach=True,handle_contact_during_push=handle_contact_during_push)
                write(out/'motion_trace.json',history)
                outcome=dict(success=bool(handle_contact_during_push and opening>=cfg['scene']['min_door_opening_m'] and
                    lateral_error<.008 and turn<5 and reach['shortest_rotation_degrees']<35 and
                    max_inactive<cfg['scene']['inactive_tcp_tolerance_m'] and held_drift<.004),
                    real_handle_contact=handle_contact,door_opening_m=opening,held_cup_drift_m=held_drift,
                    cabinet_motion_mode='direct_closed_handle_push_v5',motion_quality=quality)
            else:
                handle=root+np.array([side*.214*.6,-.2215*.6,.1*.6])
                handle[2]+=.035
                # Approach the outside of the handle from the cabinet's own side.
                # The closed fingers push the long handle inward in one straight
                # horizontal motion; no unattainable front pinch or wrist turn.
                approach=np.array([-side*np.cos(.25)*np.cos(.35),np.sin(.25)*np.cos(.35),-np.sin(.35)])
                closing=np.cross([0.,0.,1.],approach);closing/=np.linalg.norm(closing)
                rotation=np.column_stack((approach,closing,np.cross(approach,closing)))
                stage='approach_above_outer_handle'
                pre=handle-.17*approach;pre[2]+=.12
                pose=sapien.Pose(pre,t3d.quaternions.mat2quat(rotation))
                orient_free_arm(active,pose)
                stage='close_before_side_approach';grip(active,0.)
                stage='lower_outside_handle';move(active,handle-.17*approach,1.3)
                stage='contact_outer_handle';move(active,handle-.105*approach,1.3)
                write(out/'handle_grasp_probe.json',dict(handle_contact=handle_contact,flange_position=flange(active).p.tolist(),
                    handle_position=handle.tolist(),door_qpos=task.cabinet.get_qpos().tolist()))
                door_joint=task.cabinet.get_active_joints()[0]
                door_joint.set_drive_property(stiffness=0,damping=2)
                stage='slide_inward'
                move(active,flange(active).p+np.array([-side*cfg['scene']['door_opening_m'],0,0]),2.)
                stage='withdraw_from_handle';move(active,flange(active).p-.05*approach,1.)
                stage='open_after_withdraw';grip(active,1.)
                stage='stable_open';step(250)
                opening=float(task.cabinet.get_qpos()[0])
                held_drift=float(np.linalg.norm(source.get_pose().p-np.array(initial['cups'][0]['position'])))
                outcome=dict(success=bool(handle_contact and opening>=cfg['scene']['min_door_opening_m'] and
                    max_inactive<cfg['scene']['inactive_tcp_tolerance_m'] and held_drift<.004),
                    real_handle_contact=handle_contact,door_opening_m=opening,held_cup_drift_m=held_drift)
        outcome['max_inactive_tcp_displacement_m']=max_inactive
        final=record_state()
        write(out/'outcome.json',outcome)
        scene.update_render();review.take_picture()
        Image.fromarray(np.clip(review.get_picture('Color')[...,:3]*255,0,255).astype(np.uint8)).save(out/'final_head_hd.png')
        write(out/'commands.json',commands)
        if not outcome['success']:raise RuntimeError('Expert physical outcome failed: '+str(outcome))
        # Native RoboTwin HDF5 fields and RGB marker codec, with shifted next
        # target alignment matching pkl2hdf5. Initialization is never included.
        import h5py
        import importlib.util
        codec_path=paths.ROBOTWIN / 'data/decode_image_bit.py'
        ms=importlib.util.spec_from_file_location('native_rgb_codec',codec_path);codec=importlib.util.module_from_spec(ms);ms.loader.exec_module(codec)
        path=out/'data'/f'episode_{spec["index"]:07d}.hdf5';path.parent.mkdir(exist_ok=True)
        n=len(samples)-1;assert n>25
        with h5py.File(path,'w') as f:
            f.create_dataset('data_format_version',data='v1.0')
            f.attrs['source_format']='RoboTwin';f.attrs['source_path']='held_cartesian_expert_collection'
            f.create_dataset('additional_info/frequency',data=25)
            f.create_dataset('instructions',data=json.dumps([spec['instruction']]))
            for key in samples[0]:
                array=np.array([s[key] for s in samples],dtype=np.float32)
                assert np.isfinite(array).all()
                f.create_dataset('state/'+key,data=array[:-1]);f.create_dataset('action/'+key,data=array[1:])
            for cam,name in [('head_camera','cam_head'),('left_camera','cam_left_wrist'),('right_camera','cam_right_wrist')]:
                node=f.create_group('vision/'+name);node.create_dataset('shape',data=[240,320,3])
                encoded,max_len=codec.images_encoding(np.array([x[cam] for x in frames[:-1]]))
                column=node.create_dataset('colors',data=encoded,dtype=f'S{max_len}')
                decoded=codec.decode_image_bit(column[0]);assert decoded.shape==(240,320,3)
            f.attrs['task_protocol']=cfg['protocol'];f.attrs['seed']=spec['seed']
            f.attrs['policy_initial']=json.dumps(initial);f.attrs['specification']=json.dumps(spec)
            f.attrs['pregrasp_prefix_included']=False;f.attrs['simulator_timestep_seconds']=dt
            f.attrs['save_every_n_physics_steps']=cfg['collection']['save_every_physics_steps']
            f.create_dataset('phase',data=np.array(phases[:-1],dtype=h5py.string_dtype()))
        video=out/'video';video.mkdir(exist_ok=True)
        video_info={}
        for cam in ('head_camera','left_camera','right_camera'):
            dest=video/f'episode_{spec["index"]:07d}_{cam}.mp4'
            command=['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','320x240','-r','25','-i','-',
                '-an','-c:v','libx264','-preset','fast','-crf','22','-threads','1','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
            proc=subprocess.Popen(command,stdin=subprocess.PIPE)
            for fr in frames[:-1]:proc.stdin.write(fr[cam].tobytes())
            proc.stdin.close();assert proc.wait(timeout=120)==0
            info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries',
                'stream=width,height,nb_read_frames','-of','json',str(dest)],text=True))['streams'][0]
            assert int(info['nb_read_frames'])==n
            video_info[cam]=dict(path=str(dest),**info)
        np.savez_compressed(out/'joint_states.npz',**{k:np.array([s[k] for s in samples]) for k in samples[0]})
        record=dict(success=True,specification=spec,policy_initial=initial,final=final,outcome=outcome,
            held_initialization=task.held_proof,camera_verification=camera_proof,commands=commands,
            hdf5=str(path),videos=video_info,verification=dict(verified=True,frames=n,three_cameras=True,
                state_action_alignment='state[t+1] == action[t]',sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        write(out/'record.json',record)
        print('EXPERT_EPISODE_VERIFIED',spec['index'],spec['target'],n,outcome,flush=True)
    except BaseException as error:
        write(out/'record.json',dict(success=False,specification=spec,stage=stage,error=repr(error),
            policy_initial=initial,final=record_state(),max_inactive_tcp_displacement_m=max_inactive,commands=commands))
        scene.update_render();review.take_picture()
        Image.fromarray(np.clip(review.get_picture('Color')[...,:3]*255,0,255).astype(np.uint8)).save(out/'failed_head_hd.png')
        raise
