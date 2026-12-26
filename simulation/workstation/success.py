"""Physics-step success checks for Comb01–09 workstation scenes.

Match the released condition IDs. Hold windows count simulator ticks (250 Hz),
not predicted actions, policy calls or video frames.
"""
import json
from pathlib import Path
import struct

import numpy as np
import yaml

from custom_tasks.ood_benchmarks import task1_held_placement_protocol as rack
from custom_tasks.ood_benchmarks import task2_stable_grasp_lift5cm_protocol as bottle
from custom_tasks.ood_benchmarks import task8_lid_open_protocol as lid
from custom_tasks.task3_held_wide_holder_ood.success_no_collision_v2 import CRITERION as WIDE
from custom_tasks.task6_held_rack_shelf_choice.protocol import NO_BLACK_SHELF_CONTACT_CRITERION as IVORY
from custom_tasks.task6_held_shelf_spatial_choice.protocol import CRITERION as SPATIAL
from scripts.evaluation.comb9_tcp1cm_protocol import CRITERION as MUG, TCP_LIMIT_M
from scripts.evaluation.task5_stack_alignment_choice import PlacementChoice
from .initial import knife_root
from ssd_paths import OVERLAY, PROJECT_DIR

RULES = PROJECT_DIR / 'custom_tasks/ood_benchmarks'
OBJECTS = Path(__file__).parent / 'objects'
FINGERS = ({'fl_link7', 'fl_link8'}, {'fr_link7', 'fr_link8'})
CRITERIA = {
    1: rack.SHELF_PROTOCOL_ID,
    2: bottle.PROTOCOL_ID,
    3: 'task3_held_original_contact_stable125_release_inside_v1',
    4: 'task4_single_bottle_physical_hold_plate_still_1mm_v1',
    5: 'task5_held_alignment5cm_choice_v1',
    6: 'stable_support_v2',
    7: 'task7_open5cm_release_withdraw_stable125_v1',
    8: lid.PROTOCOL_ID,
    9: 'comb9_single_object_real_target_grasp_lift4cm_v1',
}


def norm(vector):
    return float(np.linalg.norm(vector))


def vertices(path):
    """Read the single untransformed POSITION array in the pinned spoon and plate GLBs."""
    with path.open('rb') as stream:
        magic, version, _, length, kind = struct.unpack('<4sIII4s', stream.read(20))
        if (magic, version, kind) != (b'glTF', 2, b'JSON'):
            raise ValueError(f'Unexpected GLB header: {path}')
        doc = json.loads(stream.read(length))
        mesh, = doc['meshes']
        primitive, = mesh['primitives']
        acc = doc['accessors'][primitive['attributes']['POSITION']]
        view = doc['bufferViews'][acc['bufferView']]
        _, kind = struct.unpack('<I4s', stream.read(8))
        if (kind != b'BIN\0' or acc['type'] != 'VEC3' or acc['componentType'] != 5126
                or view.get('byteStride', 12) != 12 or view['buffer'] != 0
                or any({'matrix','rotation','translation','scale'} & node.keys() for node in doc['nodes'])):
            raise ValueError(f'Unexpected mesh layout: {path}')
        stream.seek(view.get('byteOffset', 0) + acc.get('byteOffset', 0), 1)
        return np.fromfile(stream, '<f4', count=3 * acc['count']).reshape(acc['count'], 3).astype(float)


class Outcome:
    def __init__(self, world):
        self.world = world
        self.objects = world.objects
        n = world.number
        self.arm = world.arm
        self.idle = 1 - self.arm
        self.target = world.row.get('target')
        criterion = CRITERIA[n]
        if world.ood:
            criterion = {'exclude_blue': WIDE, 'on_plate': 'native_pick_cola_on_plate_test_hold150',
                         'specified_shelf': SPATIAL, 'ivory_rack': IVORY, 'mug_handle': MUG}.get(
                             world.doc['report_group'], criterion)
        elif n == 2 and self.target == 'plate':
            criterion = 'task2_plate_lift5cm_tcp5cm_hold150_v1'
        elif n == 8 and self.target == 'drawer':
            criterion = lid.LEGACY_PROTOCOL_ID
        if world.doc['success_criterion'] != criterion:
            raise ValueError('Workstation success criterion differs from the selected scene')
        self.evaluate = {1: self.placement, 2: self.pick, 3: self.insertion, 4: self.pick,
                         5: self.stack, 6: self.shelf, 7: self.drawer, 8: self.bin,
                         9: self.mug}[n]
        self.ticks = self.stable = self.peak_stable = 0
        self.success = False
        self.metrics = {}
        self.start = {k: obj.get_pose().p.copy() for k, obj in self.objects.items()
                      if not hasattr(obj, 'get_qpos')}
        self.previous = self.start.copy()
        self.peaks = {}
        self.robot_links = {link.name for link in world.robot.get_links()}
        self.idle_start = world.wrists[self.idle].global_pose.p.copy()
        if n in (2, 4):
            self.prepare_pick()
        elif n == 3:
            self.destination = world.row['destination']
            root = OVERLAY / 'custom_tasks'
            paths = {'spoon': root / 'task3_held_cutlery_bowl_holder/assets',
                     'fork': root / 'task3_held_fork_object_generalization/assets'}
            directory = knife_root() if self.target == 'knife' else paths[self.target]
            self.tool = vertices(directory / (self.target + '.glb'))
        elif n == 5:
            self.stack_rules = yaml.safe_load((RULES / 'task5_held_alignment5cm_choice_protocol.yaml')
                                              .read_text())['stack_success']
            self.side = world.row['destination']
            self.choice = PlacementChoice({s: self.start[s + '_target'] for s in ('left','right')}, self.side)
        elif n == 6:
            self.destination = world.row['destination']
            self.black_contact = False
            if criterion == SPATIAL:
                self.destination = 'shelf_' + world.row['target_side']
            if self.destination in ('rack', 'shelf_left', 'shelf_right'):
                kind = 'ivory' if criterion == IVORY else 'rack' if self.destination == 'rack' else 'shelf'
                height = json.loads((OBJECTS.parent / 'fixtures.json').read_text())[kind]['upper_support_height']
            else:
                # Surface at local X=Z=0 of the scaled collision meshes, relative to their origins.
                height = {'shelf': .08283738170324972, 'food_tray': .015324797153473}[self.destination]
            self.goal_z = float(self.start[self.destination][2]) + height
        elif n == 7:
            self.target = world.row['spec']['target']
            self.handle = np.array(world.row['table_initial']['drawers'][self.target]['handle'][:3])
            self.slide_start = float(self.objects[self.target].get_qpos()[0])
        elif n == 8 and self.target == 'drawer':
            self.evaluate = self.bin_drawer
            self.drawer_rules = yaml.safe_load((PROJECT_DIR / 'configs/comb08.yaml').read_text())['scene']
            self.drawer_link = self.objects['drawer'].find_link_by_name('drawer')
            self.ever_contact = False
        elif n == 8:
            self.tracker = lid.OpeningTracker()
            self.tracker.observe(self.matrix('bin_body'), self.matrix('lid'), initial=True)

    def observe(self):
        if not self.success:
            self.ticks += 1
            self.metrics = self.evaluate()
            self.success = bool(self.metrics['success'])
        return self.success

    def position(self, key):
        return self.objects[key].get_pose().p

    def matrix(self, key):
        return self.objects[key].get_pose().to_transformation_matrix()

    def drift(self, key):
        p = self.position(key)
        change = norm(p - self.previous[key])
        self.previous[key] = p.copy()
        return change

    def peak(self, key, value):
        self.peaks[key] = max(self.peaks.get(key, 0.), value)
        return self.peaks[key]

    def command(self, arm=None):
        if arm is None:
            arm = self.arm
        joint = self.world.joints[self.world.groups[arm][6]]
        return float(np.clip((joint.get_drive_target()[0] + .01) / .055, 0, 1))

    def contacts(self):
        for contact in self.world.scene.get_contacts():
            yield {b.entity.name for b in contact.bodies}, contact.points

    def touching(self, first, second):
        return any({first, second} <= names for names, _ in self.contacts())

    def finger_contacts(self, key):
        for names, points in self.contacts():
            if key in names and names & FINGERS[self.arm]:
                finger, = names & FINGERS[self.arm]
                for p in points:
                    if norm(p.impulse) > 1e-8:
                        yield finger, p.position

    def window(self, good, required, *, extra=True, **details):
        self.stable = self.stable + 1 if good else 0
        self.peak_stable = max(self.peak_stable, self.stable)
        return dict(success=bool(self.stable >= required and extra), stable_steps=self.stable,
                    peak_stable_steps=self.peak_stable, required_stable_steps=required, **details)

    def placement(self):
        idle = norm(self.world.wrists[self.idle].global_pose.p - self.idle_start)
        other = self.world.held[self.idle]
        motion = norm(self.position(other) - self.start[other])
        metrics = dict(support_contact=self.touching(self.target, 'rack'),
                       upright=float(self.matrix(self.target)[2, 1]),
                       target_step_displacement_m=self.drift(self.target),
                       xy_error_m=norm((self.position(self.target) - self.position('rack'))[:2]),
                       inactive_ee_max_displacement_m=self.peak('idle', idle),
                       inactive_max_displacement_m=self.peak(other, motion),
                       inactive_gripper_contact_points=sum(len(points) for names, points in self.contacts()
                                                          if other in names and names & FINGERS[self.idle]))
        result = rack.evaluate_placement_metrics(metrics, rack.SHELF_EXPECTED, self.stable)
        self.stable = result['stable_steps']
        return result

    def insertion(self):
        support = robot = table = False
        for names, points in self.contacts():
            if not names & {self.target, 'holder', 'bowl'}:
                continue
            impulse = sum(norm(p.impulse) for p in points)
            if self.target in names and impulse > 1e-8:
                support |= self.destination in names
                table |= 'table' in names
                robot |= bool(names & self.robot_links)
            if names & {'holder','bowl'} and names & self.robot_links:
                self.peak('impact', impulse)
        still = self.drift(self.target) < .00025
        released = self.command() > .8
        impact = self.peaks.get('impact', 0.)
        # Height and radius of the scaled, upright collision meshes (bowl base5 and holder base3).
        height, radius = ((.1173844044148922, .11292480193674564) if self.destination == 'bowl'
                          else (.14367840886116026, .0769924807548523))
        radius *= self.world.row.get('holder_horizontal_scale', 1.)
        pose = self.matrix(self.target)
        v = self.tool @ pose[:3, :3].T + pose[:3, 3] - self.start[self.destination]
        inside = float(np.mean((v[:, 2] < height - .012) &
                               (np.sum(v[:, :2] ** 2, axis=1) < (.85 * radius) ** 2)))
        return self.window(support and not robot and not table and still, 125,
                           extra=released and (self.world.doc['success_criterion'] == WIDE or impact < .025) and inside > .1,
                           released=released,
                           correct_support_contact=support, robot_tool_contact=robot, table_contact=table,
                           inside_vertex_fraction=inside, max_support_robot_impulse=impact)

    def stack(self):
        # The initial lifted grasp was verified by World.settle before tracking starts.
        rules = self.stack_rules
        target = self.side + '_target'
        inactive = 'right_target' if self.side == 'left' else 'left_target'
        delta = self.position('source') - self.position(target)
        xy, dz = norm(delta[:2]), float(delta[2])
        upright = min(float(self.matrix(k)[2, 1]) for k in ('source', target))
        base = self.peak('base', norm(self.position(target) - self.start[target]))
        other = self.peak('other', norm(self.position(inactive) - self.start[inactive]))
        contact = self.touching('source', target)
        released = self.command() > .8
        self.choice.update(self.position('source'), released, lifted=True)
        low, high = rules['center_height_difference_m_strictly_between']
        still = self.drift('source') < rules['source_translation_per_physics_step_m_strictly_less_than']
        good = (released and contact and xy < rules['xy_center_error_m_strictly_less_than']
                and low < dz < high and upright > rules['upright_min_strictly_greater_than'] and still)
        return self.window(good, rules['consecutive_stable_physics_steps'],
                           extra=(base < rules['destination_target_max_displacement_m_strictly_less_than']
                                  and other < rules['inactive_target_max_displacement_m_strictly_less_than']),
                           selection=self.choice.result(), released=released, correct_target_contact=contact,
                           xy_error_m=xy, height_delta_m=dz,
                           upright_min=upright, base_max_displacement_m=base, inactive_target_max_displacement_m=other)

    def shelf(self):
        position = self.position(self.target)
        error = abs(float(position[2]) - self.goal_z)
        contact = self.touching(self.target, self.destination)
        still = self.drift(self.target) < .0002
        released = self.command() > .8
        criterion = self.world.doc['success_criterion']
        idle = self.peak('idle', norm(self.world.wrists[self.idle].global_pose.p - self.idle_start))
        correct_side = True
        if criterion == SPATIAL:
            middle = (self.start['shelf_left'][0] + self.start['shelf_right'][0]) / 2
            correct_side = bool(position[0] < middle if self.destination == 'shelf_left' else position[0] > middle)
        if criterion == IVORY:
            self.black_contact |= self.touching(self.target, 'black_shelf')
        valid = criterion not in (IVORY, SPATIAL) or (idle <= .03 and not self.black_contact)
        return self.window(contact and correct_side and error < .018 and still and released, 125, extra=valid,
                           destination=self.destination, inactive_ee_max_translation=idle,
                           plate_black_shelf_contact_ever=self.black_contact, correct_side=correct_side,
                           correct_support_contact=contact, height_error_m=error, released=released)

    def drawer(self):
        # No markers in the released empty-top ID scene. The rail moves along -Y.
        opened = float(self.objects[self.target].get_qpos()[0])
        other = float(self.objects['blue' if self.target == 'red' else 'red'].get_qpos()[0])
        handle = self.handle - [0., opened - self.slide_start, 0.]
        distance = norm(self.world.wrists[self.arm].global_pose.p - handle)
        released = self.command() > .8
        return self.window(opened >= .05 and abs(other) < .006 and released, 125,
                           extra=distance > .13, opening_m=opened, non_target_opening_m=other,
                           released=released, handle_distance_m=distance, withdrawn=distance > .13)

    def bin(self):
        return self.tracker.observe(self.matrix('bin_body'), self.matrix('lid'))

    def bin_drawer(self):
        rules = self.drawer_rules
        opened = float(self.objects['drawer'].get_qpos()[0])
        self.ever_contact |= any(True for _ in self.finger_contacts('drawer'))
        idle = self.peak('idle', norm(self.world.wrists[self.idle].global_pose.p - self.idle_start))
        motion = self.peak('lid', norm(self.position('lid') - self.start['lid']))
        # Handle center in the moving drawer link's frame, including the URDF scale and yaw.
        handle = np.array([0., -.222, .077]) * self.world.row['initial_scene']['drawer']['scale']
        pose = self.drawer_link.get_pose().to_transformation_matrix()
        distance = norm(self.world.wrists[self.arm].global_pose.p - (pose[:3, :3] @ handle + pose[:3, 3]))
        released = self.command() > .8
        good = (opened >= rules['minimum_drawer_opening'] and released and distance > .13 and self.ever_contact
                and motion < rules['maximum_non_target_lid_displacement']
                and idle <= rules['maximum_inactive_tcp_displacement'])
        return self.window(good, rules['stable_physics_steps'], drawer_opening_m=opened, released=released,
                           ever_target_contact=self.ever_contact, handle_distance_m=distance,
                           max_lid_displacement_m=motion, inactive_tcp_max_displacement_m=idle)

    def mug(self):
        if self.world.row.get('kind') == 'bottle':
            lift = float(self.position('bottle')[2] - self.start['bottle'][2])
            fingers = {finger for finger, _ in self.finger_contacts('bottle')}
            return dict(success=lift > .04 and len(fingers) == 2, lift_m=lift, contact_fingers=sorted(fingers))
        pose = self.matrix('mug')
        lift = float(pose[2, 3] - self.start['mug'][2])
        if self.world.ood:
            idle = self.peak('idle', norm(self.world.wrists[self.idle].global_pose.p - self.idle_start))
            fingers = {finger for finger, _ in self.finger_contacts('mug')}
            return dict(success=lift > .04 and len(fingers) == 2 and idle <= TCP_LIMIT_M,
                        lift_m=lift, contact_fingers=sorted(fingers), inactive_tcp_max_displacement_m=idle)
        fingers = {finger for finger, p in self.finger_contacts('mug')
                   if (p - pose[:3, 3]) @ pose[:3, 0] > .042}
        return dict(success=lift > .04 and len(fingers) == 2, lift_m=lift, handle_contact_fingers=sorted(fingers))

    def tcp(self, arm):
        pose = self.world.wrists[arm].global_pose.to_transformation_matrix()
        return pose[:3, 3] + .12 * pose[:3, 0]

    def prepare_pick(self):
        self.pick_target = 'plate' if self.target == 'plate' else 'bottle'
        self.joint_start = self.world.robot.get_qpos().copy()
        self.idle_start = self.tcp(self.idle)
        data = json.loads((OVERLAY / 'scenes/task4/assets/cola_bottle/model_data0.json').read_text())
        scale = np.array(data['scale'])
        self.grasp_points = np.array(data['contact_points_pose'])[:, :3, 3] * scale
        if self.world.number == 2:
            self.pick_rules = yaml.safe_load((RULES / 'task2_stable_grasp_lift5cm_protocol.yaml').read_text())
            if self.pick_target == 'plate':
                # Rim annotations from pick_cola_or_plate_choice_v1.load_actors.
                self.grasp_points = np.array([[0, 1.58, z] for z in (4.12, -4.12)]) * .025
            corners = np.array(list(np.ndindex(2, 2, 2))) - .5
            self.bounds = {'bottle': (data['center'] + corners * data['extents']) * scale,
                           'plate': vertices(OBJECTS / '003_plate/visual/base0.glb') * .025}
            self.world.rgb(False)
            self.min_pixels = {k: max(80, .2 * count) for k, count in self.head_counts().items()}
            self.trajectory_visible = True
        elif self.world.ood:
            self.check_relation_start(data, scale)

    def check_relation_start(self, data, scale):
        """Reject a broken two-bottle scene before it can count as a policy failure."""
        import sapien
        world = self.world
        row = world.row
        corners = np.array(list(np.ndindex(2, 2, 2))) - .5
        self.bounds = {}
        for key, source, support in [('bottle', 'cola_bottle', 'plate'),
                                     ('other_bottle', 'cola_bottle_table', 'table')]:
            expected = row['fixed_positions'][row['position_ids'][source]]
            if norm(self.start[key][:2] - expected) > .001 or not self.touching(key, support):
                raise ValueError(f'Incorrect initial placement of {key}')
            self.bounds[key] = (data['center'] + corners * data['extents']) * scale
        if self.touching('bottle', 'other_bottle') or not self.framed():
            raise ValueError('Unexpected bottle contact or framing')
        world.rgb(False)
        camera = world.cameras[0]
        labels = camera.get_picture('Segmentation')[:, :, 1].copy()
        robot_ids = [link.entity.per_scene_id for link in world.robot.get_links()]
        if np.isin(labels, robot_ids).mean() > .05:
            raise ValueError('Robot occludes the initial view')
        visuals = [(e, c, c.visibility) for e in world.scene.get_entities() for c in e.get_components()
                   if isinstance(c, sapien.render.RenderBodyComponent)]
        try:
            for key in self.bounds:
                obj_id = self.objects[key].per_scene_id
                for e, c, visibility in visuals:
                    c.visibility = visibility if e.per_scene_id == obj_id else 0.
                world.rgb(False)
                reference = np.count_nonzero(camera.get_picture('Segmentation')[:, :, 1] == obj_id)
                if np.count_nonzero(labels == obj_id) < max(400, .95 * reference):
                    raise ValueError(f'Insufficient initial visibility of {key}')
        finally:
            for e, c, visibility in visuals:
                c.visibility = visibility
            world.rgb(False)

    def head_counts(self):
        labels = self.world.cameras[0].get_picture('Segmentation')[:, :, 1]
        return {key: int(np.count_nonzero(labels == obj.per_scene_id)) for key, obj in self.objects.items()}

    def visible(self):
        counts = self.head_counts()
        return all(counts[k] >= lower for k, lower in self.min_pixels.items())

    def framed(self):
        head = self.world.cameras[0]
        for key, vertices_ in self.bounds.items():
            transform = head.get_extrinsic_matrix()[:3, :] @ self.matrix(key)
            xyz = vertices_ @ transform[:, :3].T + transform[:, 3]
            projected = xyz @ head.get_intrinsic_matrix().T
            if not (xyz[:, 2] > 0).all():
                return False
            uv = projected[:, :2] / projected[:, 2:]
            if not ((uv >= 3).all() and (uv <= [316, 236]).all()):
                return False
        return True

    def pick(self):
        # ID24: simultaneous evidence in a recoverable 150-physics-step hold window.
        world = self.world
        target = self.pick_target
        pose = self.matrix(target)
        lift = float(pose[2, 3] - self.start[target][2])
        tcp_local = (self.tcp(self.arm) - pose[:3, 3]) @ pose[:3, :3]
        distance = float(np.linalg.norm(self.grasp_points - tcp_local, axis=1).min())
        other_key = 'bottle' if target == 'plate' else 'plate'
        drift = norm(self.position(other_key) - self.start[other_key]) if other_key in self.start else 0.
        idle = norm(self.tcp(self.idle) - self.idle_start)
        delta = abs(world.robot.get_qpos() - self.joint_start)
        motion, inactive = (float(delta[world.groups[i][:6]].max()) for i in (self.arm, self.idle))
        grip, other = self.command(), self.command(self.idle)
        contacts = list(self.finger_contacts(target))
        fingers = len({finger for finger, _ in contacts})
        metrics = dict(target_lift_m=lift, target_grasp_contact_to_tcp_m=distance,
                       inactive_joint_max_deviation_rad=inactive, inactive_tcp_displacement_m=idle,
                       active_joint_max_deviation_rad=motion, gripper_command_normalized=grip,
                       inactive_gripper_command_normalized=other, active_finger_contact_count=fingers,
                       handle_grasp_valid=True, distractor_max_displacement_m=drift,
                       physical_success=bool(lift >= .09 and distance <= .085 and inactive <= .01 and
                                             idle <= .005 and motion > .1 and grip < .8 and other > .95
                                             and fingers == 2))
        if world.number == 4:
            if world.ood:
                distractor = norm(self.position('other_bottle') - self.start['other_bottle'])
                metrics.update(distractor_max_displacement_m=distractor, plate_displacement_m=drift)
                metrics['physical_success'] &= distractor <= .015
            return self.window(metrics['physical_success'] and drift <= .001, 150, **metrics)

        if target == 'plate':
            metrics['physical_success'] = bool(lift >= self.pick_rules['min_target_lift_m'] and distance <= .085
                                               and drift <= .015 and idle <= self.pick_rules['max_inactive_tcp_displacement_m']
                                               and motion > .1 and grip < .8 and other > .95 and fingers == 2)
        else:
            heights = [(p - pose[:3, 3]) @ pose[:3, 1] for _, p in contacts]
            metrics.update(bottle_tilt_degrees=float(np.degrees(np.arccos(np.clip(pose[2, 1], -1, 1)))),
                           gripper_approach_abs_z=abs(float(world.wrists[self.arm].global_pose.to_transformation_matrix()[2, 0])),
                           bottle_body_contact=bool(heights and min(heights) >= .05 and max(heights) <= .12))
            metrics = bottle.evaluate_grasp_metrics(metrics, self.pick_rules)
        result = self.window(metrics['physical_success'], self.pick_rules['stable_hold_physics_steps'], **metrics)
        # Match the native trajectory visibility check once per control, and check
        # the current head and wrist segmentation before accepting a stable grasp.
        if result['success']:
            world.rgb(True)
            wrist = world.cameras[1 + self.arm].get_picture('Segmentation')[:, :, 1]
            pixels = int(np.count_nonzero(wrist == self.objects[target].per_scene_id))
            result.update(wrist_bottle_pixels=pixels, fully_in_frame=self.framed(), head_visible=self.visible())
            result['success'] = (self.trajectory_visible and result['head_visible']
                                 and result['fully_in_frame'] and pixels >= 200)
        if self.ticks % 10 == 0 and not result['success'] and self.trajectory_visible:
            world.rgb(False)
            self.trajectory_visible = self.visible()
        result['trajectory_visible'] = self.trajectory_visible
        return result
