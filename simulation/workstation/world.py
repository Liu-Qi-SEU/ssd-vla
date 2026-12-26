"""Workstation scenes using the released assets and measured policy handoffs."""
import json
from pathlib import Path

import numpy as np
import sapien
import transforms3d as t
import yaml

import catalog
from ssd_paths import OVERLAY, ROBOTWIN, PROJECT_DIR
from .initial import knife_root, reference
from .success import Outcome

HERE = Path(__file__).parent
OBJECTS = HERE / 'objects'
CUSTOM = OVERLAY / 'custom_tasks'
EMBODIMENT = ROBOTWIN / 'assets/embodiments/aloha-agilex'
RX = np.diag([1., -1., -1.])


def read(path):
    return json.loads(path.read_text())


def pose(record):
    return sapien.Pose(record['position'], record['quaternion'])


def box(scene, name, p, half, color):
    b = scene.create_actor_builder()
    b.set_physx_body_type('static')
    b.add_box_collision(half_size=half)
    b.add_box_visual(half_size=half, material=color)
    b.set_initial_pose(sapien.Pose(p))
    return b.build(name=name)


def body(entity):
    return entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)


def mesh(scene, name, initial, visual, collisions, scale=(1., 1., 1.), mass=None,
         local=None, friction=None, separate=False):
    b = scene.create_actor_builder()
    if mass is None:
        b.set_physx_body_type('static')
    args = dict(scale=scale, pose=local or sapien.Pose())
    b.add_visual_from_file(filename=str(visual), **args)
    add = b.add_convex_collision_from_file if separate else b.add_multiple_convex_collisions_from_file
    if friction is not None:
        args['material'] = scene.create_physical_material(*friction)
    for path in collisions:
        add(filename=str(path), **args)
    b.set_initial_pose(initial)
    entity = b.build(name=name)
    if mass is not None:
        body(entity).mass = mass
    return entity


def drawer(scene, root, color, initial, scale=1.):
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    loader.scale = scale
    unit = loader.load(str(root / (color + '.urdf')))
    unit.set_root_pose(pose(initial))
    for link in unit.get_links():
        link.mass = .15
        for shape in link.get_collision_shapes():
            shape.set_contact_offset(.001)
            shape.set_rest_offset(0.)
    unit.set_qpos(initial['qpos'])
    for joint in unit.get_active_joints():
        joint.set_drive_property(stiffness=0, damping=3.)
        joint.set_friction(.1)
    return unit


def fixture(scene, name, info, kind):
    geometry = read(HERE / 'fixtures.json')[kind]
    b = scene.create_actor_builder()
    b.set_physx_body_type('static')
    for part in geometry['boxes']:
        local = sapien.Pose(part['center'])
        half = np.array(part['extents']) / 2
        material = sapien.render.RenderMaterial()
        material.set_base_color(np.array(part['color']) / 255.)
        material.set_roughness(.72 if kind == 'shelf' else .55)
        b.add_box_collision(pose=local, half_size=half)
        b.add_box_visual(pose=local, half_size=half, material=material)
    b.set_initial_pose(pose(info))
    return b.build(name=name)


def make_objects(scene, number, row, ref):
    objects = {}
    def standard(name, item, initial, mass=None, visual=None):
        model = f"base{item['index']}.glb"
        root = OBJECTS / item['asset']
        local = None
        if 'offset' in item:
            local = sapien.Pose(item['offset'], t.euler.euler2quat(np.pi / 2, 0, 0))
        objects[name] = mesh(scene, name, initial, visual or root / 'visual' / model,
                             [root / 'collision' / model], item['scale'], mass, local)

    if number == 1:
        for name, info in {**ref['supports'], **ref['objects']}.items():
            root = CUSTOM / 'task1_held_cup_bowl_plate_rack/assets' / name
            fixed = name == 'rack'
            scale = ref['rack_scale'] if fixed else read(root / 'model_data.json')['scale']
            objects[name] = mesh(scene, name, pose(info), root / 'visual.glb', [root / 'collision.glb'],
                                 scale, None if fixed else .08)
            if not fixed:
                body(objects[name]).sleep_threshold = 0.

    elif number in (2, 4):
        root = OVERLAY / 'scenes/task4/assets/cola_bottle'
        scale = read(root / 'model_data0.json')['scale']
        if 'poses' in ref:
            bottles = {'bottle': sapien.Pose(np.array(ref['poses']['cola_bottle']))}
        else:
            bottles = {}
            for name, key in [('bottle', 'cola_bottle'), ('other_bottle', 'cola_bottle_table')]:
                xy = row['fixed_positions'][row['position_ids'][key]]
                z = .741 + (row['plate_surface_offset_m'] if name == 'bottle' else 0.)
                yaw = np.deg2rad(row['yaw_degrees_by_object'][key])
                bottles[name] = sapien.Pose([*xy, z], t.euler.euler2quat(np.pi/2, 0, yaw))
        for name, initial in bottles.items():
            objects[name] = mesh(scene, name, initial, root / 'visual/base0.glb',
                                 [root / 'collision/base0.glb'], scale, .05)
        if number == 2:
            mass = .08 if row['target'] == 'plate' else .05
            standard('plate', ref['geometry']['plate'], sapien.Pose(np.array(ref['poses']['plate'])), mass)
        elif row.get('plate_present', True):
            plate = read(HERE / 'initial.json')['2']['geometry']['plate']
            xy = row['fixed_positions'][row['position_id']]
            standard('plate', plate, sapien.Pose([*xy, .741], [.70710678, .70710678, 0, 0]))
    elif number == 3:
        tool = row['target']
        root = CUSTOM / ('task3_held_fork_object_generalization/assets' if tool == 'fork'
                         else 'task3_held_cutlery_bowl_holder/assets')
        for name, info in ref['supports'].items():
            standard(name, ref['geometry'][name], pose(info), visual=root / (name + '_two_tone.glb'))
        asset = read(root / 'manifest.json')[tool]
        if tool == 'knife':
            root = knife_root()
        objects[tool] = mesh(scene, tool, pose(ref['objects'][tool]), root / (tool + '.glb'),
                             [root / Path(p).name for p in asset['collision']], mass=asset['mass_kg'],
                             friction=(.8, .7, 0.), separate=True)
    elif number in (5, 6):
        for name, info in ref['supports'].items():
            if name in ('rack', 'shelf_left', 'shelf_right'):
                kind = 'ivory' if 'black_shelf' in ref['supports'] else 'rack' if name == 'rack' else 'shelf'
                objects[name] = fixture(scene, name, info, kind)
            else:
                standard(name, ref['geometry']['shelf' if name == 'black_shelf' else name], pose(info))
        for name, info in ref['objects'].items():
            if name == 'cup':
                root = ROBOTWIN / 'assets/objects/021_cup'
                objects[name] = mesh(scene, name, pose(info), root / 'visual/base0.glb',
                                     [root / 'collision/base0.glb'], read(root / 'model_data0.json')['scale'], .01)
            else:
                mass = .08 if row['target'] == 'plate' else .06 if number == 5 else .01
                standard(name, ref['geometry'][row['target']], pose(info), mass)
    elif number == 7:
        root = CUSTOM / 'task7_drawer_relation/assets/pull_knob_drawer'
        for color, info in row['table_initial']['drawers'].items():
            x, y, z = info['position']
            box(scene, 'plinth_' + color, [x, y, (.74 + z)/2], [.113, .108, (z-.74)/2], [.72,.64,.5,1.])
            objects[color] = drawer(scene, root, color, info)
    elif number == 8:
        root = CUSTOM / 'task8_open_bin_drawer/assets_steel_graphite_amber_v5'
        info = read(root / 'provenance.json')
        initial = row['initial_scene']
        for name, key in [('body', 'bin_body'), ('lid', 'lid')]:
            obj = mesh(scene, key, pose(initial[key]), root / info[name + '_visual'],
                       [root / p for p in info[name + '_collisions']], mass=.08 if key == 'lid' else None,
                       friction=(1., .8, .01), separate=True)
            objects[key] = obj
            for component in obj.get_components():
                for shape in getattr(component, 'collision_shapes', []):
                    shape.set_contact_offset(.0005)
                    shape.set_rest_offset(0.)
        objects['drawer'] = drawer(scene, root / 'drawer', 'red', initial['drawer'], initial['drawer']['scale'])
    elif number == 9:
        rng = np.random.RandomState(row['seed'])
        left = row.get('side') == 'left'
        xy = [(-.20 if left else .20) + rng.uniform(-.003,.003), -.10 + rng.uniform(-.003,.003)]
        root = CUSTOM / 'pick_mug_bottle_prior_shift/accepted_20261207/assets'
        if 'object_poses' in row or row.get('kind') == 'bottle':
            if 'object_poses' in row:
                xyzq = row['object_poses']['bottle']
                bottle = sapien.Pose(xyzq[:3], xyzq[3:])
            else:
                bottle = sapien.Pose([*xy, .741], t.euler.euler2quat(np.pi/2, 0, 0))
            base = root / 'bottle'
            objects['bottle'] = mesh(scene, 'bottle', bottle, base / 'visual/base0.glb', [base / 'collision/base0.glb'],
                                     read(base / 'model_data0.json')['scale'], .10)
            for shape in body(objects['bottle']).get_collision_shapes():
                shape.set_contact_offset(.001)
            if row.get('kind') == 'bottle':
                return objects
        # Same compound collision model as single_object_task.py.
        b = scene.create_actor_builder()
        material = scene.create_physical_material(1., .9, 0)
        b.add_box_collision(half_size=[.034,.034,.003], pose=sapien.Pose([0,0,.003]), material=material)
        for a in np.linspace(0, 2*np.pi, 24, endpoint=False):
            b.add_box_collision(half_size=[.0035,.0055,.042], material=material,
                pose=sapien.Pose([.0375*np.cos(a), .0375*np.sin(a), .048], t.euler.euler2quat(0,0,a)))
        for a in np.linspace(-2.4, 2.4, 20):
            b.add_box_collision(half_size=[.006,.007,.0075], material=material,
                pose=sapien.Pose([.064+.029*np.cos(a), 0, .0486+.032*np.sin(a)], t.euler.euler2quat(0,-a,0)))
        b.add_visual_from_file(filename=str(root / 'C01_fixed/visual.glb'))
        yaw = (np.pi + 1.05 if left else -1.05) + rng.uniform(-.26,.26)
        if 'object_poses' in row:
            mug = row['object_poses']['mug']
            b.set_initial_pose(sapien.Pose(mug[:3], mug[3:]))
        else:
            b.set_initial_pose(sapien.Pose([*xy,.741], t.euler.euler2quat(0,0,yaw)))
        objects['mug'] = b.build(name='mug')
        body(objects['mug']).mass = .12
    return objects


class World:
    def __init__(self, task, target=None, index=0, split='OOD'):
        self.task = task
        n = self.number = int(task[-2:])
        self.doc, self.row, self.seed, self.prompt = catalog.scene(task, target, index, split)
        ref = reference(n, self.doc, self.row, index, self.seed)
        self.ood = self.doc['split'] == 'OOD'
        self.held = {}
        if n == 1:
            self.held = {int(info['position'][0] > 0): key for key, info in ref['objects'].items()}
            if len(self.held) != 2:
                raise ValueError('Expected one held object per arm')
            self.arm = next(i for i, name in self.held.items() if name == self.row['target'])
        else:
            row = self.row
            side = (row.get('required_arm') or row.get('execution_arm') or row.get('arm') or row.get('side')
                    or row.get('expected_arm') or row.get('spec', {}).get('expected_arm'))
            self.arm = ('left', 'right').index(side)
            if n in (3, 5, 6):
                self.held[self.arm] = 'source' if n == 5 else row['target']
        device = sapien.Device('cuda:0')
        self.renderer = sapien.pysapien.render.SapienRenderer(device)
        self.engine = sapien.Engine()
        self.engine.set_renderer(self.renderer)
        sapien.render.set_camera_shader_dir('default' if n in (2,4) else 'rt')
        sapien.render.set_ray_tracing_samples_per_pixel(32)
        sapien.render.set_ray_tracing_path_depth(8)
        sapien.render.set_ray_tracing_denoiser('oidn')
        scene = self.scene = self.engine.create_scene(sapien.SceneConfig())
        scene.set_timestep(.004)
        scene.add_ground(0)
        scene.default_physical_material = scene.create_physical_material(.5,.5,0.)
        intensity = .5 if n in (2,4) else 1.
        scene.set_ambient_light([intensity*.5]*3)
        scene.add_directional_light([0,.5,-1], [.5]*3, shadow=True)
        for x in (-1,1):
            scene.add_point_light([x,0,1.8],[intensity]*3,shadow=True)
        box(scene,'wall',[0,1,1.5],[3,.6,1.5],[1,.9,.9,1])
        box(scene,'table',[0,0,.715],[.6,.35,.025],[1,1,1,1])
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        self.robot = robot = loader.load(str(EMBODIMENT/'urdf/arx5_description_isaac.urdf'))
        robot.set_root_pose(sapien.Pose([0, -.8 if n == 2 else -.65, 0], [.70710678,0,0,.70710678]))
        high_grip = n in (1, 3)
        for link in robot.get_links():
            link.mass = 1.
            if high_grip and link.name in {'fl_link7','fl_link8','fr_link7','fr_link8'}:
                for shape in link.get_collision_shapes():
                    shape.set_physical_material(scene.create_physical_material(1.,.8,0.))
            if n == 9 and any(w in link.name for w in ('link7','link8','camera')):
                for shape in link.get_collision_shapes():
                    shape.set_contact_offset(.001)
        if high_grip:
            robot.sleep_threshold = 0.
            robot.solver_position_iterations = 32
            robot.solver_velocity_iterations = 8
        self.joints = joints = robot.get_active_joints()
        self.groups = [[joints.index(robot.find_joint_by_name(f'{p}_joint{i}')) for i in range(1,9)]
                       for p in ('fl','fr')]
        self.wrists = [joints[g[5]] for g in self.groups]
        q = robot.get_qpos()
        # A few narrow handle grasps need a smaller initial gap to avoid
        # sweeping a finger through the cup wall while restoring compression.
        self.openings = ref.get('finger_start_m', [.045, .045])
        for k, group in enumerate(self.groups):
            q[group[:6]] = ref.get(('left','right')[k] + '_joints', [0]*6)
            q[group[6:]] = self.openings[k]
        targets = q.copy()
        if n == 3:
            q = np.array(ref['robot']['qpos'])
            targets = np.array(ref['robot'].get('joint_drive_targets', q))
            if 'joint_drive_targets' not in ref['robot']:
                targets[self.groups[self.arm][6:]] = -.01
                targets[self.groups[1-self.arm][6:]] = .045
        robot.set_qpos(q)
        for i, j in enumerate(joints):
            finger = any(i in g[6:] for g in self.groups)
            if n == 2 and self.row['target'] == 'plate' and i in self.groups[self.arm][6:]:
                j.set_drive_property(stiffness=5000, damping=450, force_limit=250)
            else:
                j.set_drive_property(stiffness=3000 if high_grip and finger else 1000, damping=200)
            j.set_drive_target(float(targets[i]))
        self.objects = make_objects(scene, n, self.row, ref)
        self.settle(ref)
        self.cameras = self.create_cameras()
        self.pin = robot.create_pinocchio_model()
        links = [robot.find_link_by_name(p+'_link6') for p in ('fl','fr')]
        self.offsets = [j.global_pose.inv()*link.get_pose() for j,link in zip(self.wrists,links)]
        self.link_ids = [robot.get_links().index(link) for link in links]
        self.masks = [np.isin(np.arange(robot.dof), g[:6]).astype(np.int32) for g in self.groups]
        self.previous = robot.get_qpos().copy()
        self.skips = [0,0]
        # Count only policy physics steps, never the scripted handoff/settling.
        self.outcome = Outcome(self)

    def tick(self):
        self.robot.set_qf(self.robot.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
        self.scene.step()

    def settle(self, ref):
        # Restore finger compression before the free-grasp check. Comb03 already has
        # measured drive targets, so only its explicitly marked spoon needs settling.
        ramp = self.number in (1, 5, 6)
        for i in range(120 if ramp else ref.get('compression_steps', 0)):
            if ramp:
                for arm in self.held:
                    start = self.openings[arm]
                    for k in self.groups[arm][6:]:
                        self.joints[k].set_drive_target(float(start - (start + .01) * min(1., (i+1)/80)))
            self.tick()
            for name in self.held.values():
                obj = self.objects[name]
                obj.set_pose(pose(ref['objects'][name]))
                body(obj).linear_velocity = np.zeros(3)
                body(obj).angular_velocity = np.zeros(3)
        for _ in range(125):
            self.tick()
        self.initial_drift = {}
        for arm, name in self.held.items():
            obj = self.objects[name]
            delta = float(np.linalg.norm(obj.get_pose().p - ref['objects'][name]['position']))
            contacts = {b.entity.name for c in self.scene.get_contacts() if c.points
                        and name in {v.entity.name for v in c.bodies} for b in c.bodies}
            print('Handoff', name, delta, contacts, flush=True)
            prefix = ('fl','fr')[arm]
            if delta > .01 or not any(prefix + '_link' + i in contacts for i in '78'):
                raise RuntimeError('Unstable physical initial grasp: ' + name)
            self.initial_drift[name] = delta

    def create_cameras(self):
        calibration = yaml.safe_load((EMBODIMENT / 'config.yml').read_text())['static_camera_list'][0]
        center, front, side = [calibration[k] for k in ('position','forward','left')]
        fovy, wrist = 37, 37
        if self.number in (2,4):
            cfg = yaml.safe_load((PROJECT_DIR / 'configs' / (self.task+'.yaml')).read_text())
            cal = cfg['custom_camera_calibration']
            center, front, side = [cal[k] for k in ('head_position','head_forward','head_left')]
            fovy = cal['head_fovy_degrees']
            wrist = 60
        elif self.number in (5,6,7,9):
            center, fovy = [0,-.45,1.35], 60
        channels = ['head_camera','left_camera','right_camera']
        cams = [self.scene.add_camera(name,w,h,np.deg2rad(angle),.1,100)
                for name,(h,w,_),angle in zip(channels,catalog.image_shapes(self.task),(fovy,wrist,wrist))]
        matrix = np.eye(4)
        matrix[:3,:3] = np.stack([front, side, np.cross(front,side)], axis=1)
        matrix[:3,3] = center
        cams[0].set_pose(sapien.Pose(matrix))
        return cams

    def rgb(self, all_views):
        for cam, name, joint in zip(self.cameras[1:], ('left_camera','right_camera'), self.wrists):
            mount = self.robot.find_link_by_name(name).get_pose()
            if self.number in (2,4):
                tcp = joint.global_pose * sapien.Pose([.12,0,0])
                front = tcp.p - mount.p
                front /= np.linalg.norm(front)
                left = mount.to_transformation_matrix()[:3,1].copy()
                left -= front * np.dot(left, front)
                left /= np.linalg.norm(left)
                matrix = np.eye(4)
                matrix[:3,:3] = np.stack([front,left,np.cross(front,left)],axis=1)
                matrix[:3,3] = mount.p
                mount = sapien.Pose(matrix)
            cam.set_pose(mount)
        self.scene.update_render()
        result = []
        for cam in self.cameras[:3 if all_views else 1]:
            cam.take_picture()
            result.append(np.clip(cam.get_picture('Color')[...,:3]*255,0,255).astype(np.uint8))
        return result


    def state(self):
        result = []
        for joint, group in zip(self.wrists, self.groups):
            p = joint.global_pose
            q = t.quaternions.mat2quat(t.quaternions.quat2mat(p.q) @ RX)
            opening = (self.joints[group[6]].get_drive_target()[0] + .01) / .055
            result.extend([*p.p,*q,float(np.clip(opening,0,1))])
        return np.array(result).tolist()

    def control(self, action, *, scored=True):
        # Same local Pinocchio controller as the standalone paired-cup rollout.
        previous = self.previous
        q = previous.copy()
        base = self.robot.get_root_pose().inv()
        for arm, group in enumerate(self.groups):
            vec = action[arm*8:arm*8+8]
            idx = group[:6]
            rot = t.quaternions.mat2quat(t.quaternions.quat2mat(vec[3:7]) @ RX)
            goal = base * sapien.Pose(vec[:3],rot) * self.offsets[arm]
            sol, ok, residual = self.pin.compute_inverse_kinematics(
                self.link_ids[arm], goal, initial_qpos=q, active_qmask=self.masks[arm],
                eps=1e-5, max_iterations=100, dt=.4, damp=1e-6)
            delta = (np.asarray(sol)[idx] - q[idx] + np.pi) % (2*np.pi) - np.pi
            if (np.isfinite(delta).all() and np.max(abs(delta)) < .5
                    and (ok or np.linalg.norm(residual) < .002)):
                q[idx] = np.clip(q[idx] + delta, *self.robot.get_qlimits()[idx].T)
            else:
                self.skips[arm] += 1
            for i in group[6:]:
                self.joints[i].set_drive_target(float(-.01 + .055*np.clip(vec[7],0,1)))
        vel = (q-previous)*25 + np.clip((previous-self.robot.get_qpos())*14,-.35,.35)
        for tick in range(1,11):
            for group in self.groups:
                for i in group[:6]:
                    self.joints[i].set_drive_target(float(previous[i]+(q[i]-previous[i])*tick/10))
                    self.joints[i].set_drive_velocity_target(float(vel[i]))
            self.tick()
            if scored and self.outcome.observe():
                break
        self.previous = q
        return self.outcome.success if scored else None

    def snapshot(self):
        result = {}
        for key, obj in self.objects.items():
            if hasattr(obj, 'get_qpos'):
                result[key] = dict(qpos=obj.get_qpos().tolist())
            else:
                p = obj.get_pose()
                result[key] = dict(position=p.p.tolist(), quaternion=p.q.tolist())
        return dict(state=self.state(), objects=result, ik_skips=list(self.skips))
