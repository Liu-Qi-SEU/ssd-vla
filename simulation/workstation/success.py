"""Physics-step success checks for the nine fixed workstation ID scenes.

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
        if world.doc['success_criterion'] != CRITERIA[n]:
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
        if n == 1:
            self.idle_start = world.wrists[1].global_pose.p.copy()
        elif n in (2, 4):
            self.prepare_pick()
        elif n == 3:
            self.spoon = vertices(OVERLAY / 'custom_tasks/task3_held_cutlery_bowl_holder/assets/spoon.glb')
        elif n == 5:
            self.stack_rules = yaml.safe_load((RULES / 'task5_held_alignment5cm_choice_protocol.yaml')
                                              .read_text())['stack_success']
        elif n == 7:
            self.handle = np.array(world.row['table_initial']['drawers']['red']['handle'][:3])
            self.slide_start = float(self.objects['red'].get_qpos()[0])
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

    def command(self, arm=0):
        joint = self.world.joints[self.world.groups[arm][6]]
        return float(np.clip((joint.get_drive_target()[0] + .01) / .055, 0, 1))

    def contacts(self):
        for contact in self.world.scene.get_contacts():
            yield {b.entity.name for b in contact.bodies}, contact.points

    def touching(self, first, second):
        return any({first, second} <= names for names, _ in self.contacts())

    def finger_contacts(self, key):
        for names, points in self.contacts():
            if key in names and names & FINGERS[0]:
                finger, = names & FINGERS[0]
                for p in points:
                    if norm(p.impulse) > 1e-8:
                        yield finger, p.position

    def window(self, good, required, *, extra=True, **details):
        self.stable = self.stable + 1 if good else 0
        self.peak_stable = max(self.peak_stable, self.stable)
        return dict(success=bool(self.stable >= required and extra), stable_steps=self.stable,
                    peak_stable_steps=self.peak_stable, required_stable_steps=required, **details)

    def placement(self):
        idle = norm(self.world.wrists[1].global_pose.p - self.idle_start)
        bowl = norm(self.position('bowl') - self.start['bowl'])
        metrics = dict(support_contact=self.touching('cup', 'rack'),
                       upright=float(self.matrix('cup')[2, 1]),
                       target_step_displacement_m=self.drift('cup'),
                       xy_error_m=norm((self.position('cup') - self.position('rack'))[:2]),
                       inactive_ee_max_displacement_m=self.peak('idle', idle),
                       inactive_max_displacement_m=self.peak('bowl', bowl),
                       inactive_gripper_contact_points=sum(len(points) for names, points in self.contacts()
                                                          if 'bowl' in names and names & FINGERS[1]))
        result = rack.evaluate_placement_metrics(metrics, rack.SHELF_EXPECTED, self.stable)
        self.stable = result['stable_steps']
        return result

    def insertion(self):
        support = robot = table = False
        for names, points in self.contacts():
            if not names & {'spoon', 'holder', 'bowl'}:
                continue
            impulse = sum(norm(p.impulse) for p in points)
            if 'spoon' in names and impulse > 1e-8:
                support |= 'holder' in names
                table |= 'table' in names
                robot |= bool(names & self.robot_links)
            if names & {'holder','bowl'} and names & self.robot_links:
                self.peak('impact', impulse)
        still = self.drift('spoon') < .00025
        released = self.command() > .8
        impact = self.peaks.get('impact', 0.)
        # Original Holder base3 at scale .08. Height and radius from its collision mesh.
        height, radius = .14367840886116026, .0769924807548523
        pose = self.matrix('spoon')
        v = self.spoon @ pose[:3, :3].T + pose[:3, 3] - self.start['holder']
        inside = float(np.mean((v[:, 2] < height - .012) &
                               (np.sum(v[:, :2] ** 2, axis=1) < (.85 * radius) ** 2)))
        return self.window(support and not robot and not table and still, 125,
                           extra=released and impact < .025 and inside > .1, released=released,
                           correct_support_contact=support, robot_tool_contact=robot, table_contact=table,
                           inside_vertex_fraction=inside, max_support_robot_impulse=impact)

    def stack(self):
        # The initial lifted grasp was verified by World.settle before tracking starts.
        rules = self.stack_rules
        delta = self.position('source') - self.position('left_target')
        xy, dz = norm(delta[:2]), float(delta[2])
        upright = min(float(self.matrix(k)[2, 1]) for k in ('source', 'left_target'))
        base = self.peak('base', norm(self.position('left_target') - self.start['left_target']))
        other = self.peak('other', norm(self.position('right_target') - self.start['right_target']))
        contact = self.touching('source', 'left_target')
        released = self.command() > .8
        low, high = rules['center_height_difference_m_strictly_between']
        still = self.drift('source') < rules['source_translation_per_physics_step_m_strictly_less_than']
        good = (released and contact and xy < rules['xy_center_error_m_strictly_less_than']
                and low < dz < high and upright > rules['upright_min_strictly_greater_than'] and still)
        return self.window(good, rules['consecutive_stable_physics_steps'],
                           extra=(base < rules['destination_target_max_displacement_m_strictly_less_than']
                                  and other < rules['inactive_target_max_displacement_m_strictly_less_than']),
                           released=released, correct_target_contact=contact, xy_error_m=xy, height_delta_m=dz,
                           upright_min=upright, base_max_displacement_m=base, inactive_target_max_displacement_m=other)

    def shelf(self):
        # Local Y of the top surface at X=Z=0 in 074_displaystand/base4, scale .2.
        # This is the stable_support_v2 test. The strict footprint test is separate.
        goal_z = float(self.start['shelf'][2]) + .08283738170324972
        error = abs(float(self.position('bowl')[2]) - goal_z)
        contact = self.touching('bowl', 'shelf')
        still = self.drift('bowl') < .0002
        released = self.command() > .8
        return self.window(contact and error < .018 and still and released, 125,
                           correct_support_contact=contact, height_error_m=error, released=released)

    def drawer(self):
        # No markers in the released empty-top ID scene. The rail moves along -Y.
        opened = float(self.objects['red'].get_qpos()[0])
        other = float(self.objects['blue'].get_qpos()[0])
        handle = self.handle - [0., opened - self.slide_start, 0.]
        distance = norm(self.world.wrists[0].global_pose.p - handle)
        released = self.command() > .8
        return self.window(opened >= .05 and abs(other) < .006 and released, 125,
                           extra=distance > .13, opening_m=opened, non_target_opening_m=other,
                           released=released, handle_distance_m=distance, withdrawn=distance > .13)

    def bin(self):
        return self.tracker.observe(self.matrix('bin_body'), self.matrix('lid'))

    def mug(self):
        pose = self.matrix('mug')
        lift = float(pose[2, 3] - self.start['mug'][2])
        fingers = {finger for finger, p in self.finger_contacts('mug')
                   if (p - pose[:3, 3]) @ pose[:3, 0] > .042}
        return dict(success=lift > .04 and len(fingers) == 2, lift_m=lift, handle_contact_fingers=sorted(fingers))

    def tcp(self, arm):
        pose = self.world.wrists[arm].global_pose.to_transformation_matrix()
        return pose[:3, 3] + .12 * pose[:3, 0]

    def prepare_pick(self):
        if self.world.row['required_arm'] != 'left':
            raise ValueError('Unexpected fixed bottle scene')
        self.joint_start = self.world.robot.get_qpos().copy()
        self.idle_start = self.tcp(1)
        data = json.loads((OVERLAY / 'scenes/task4/assets/cola_bottle/model_data0.json').read_text())
        scale = np.array(data['scale'])
        self.grasp_points = np.array(data['contact_points_pose'])[:, :3, 3] * scale
        if self.world.number == 2:
            self.pick_rules = yaml.safe_load((RULES / 'task2_stable_grasp_lift5cm_protocol.yaml').read_text())
            corners = np.array(list(np.ndindex(2, 2, 2))) - .5
            self.bounds = {'bottle': (data['center'] + corners * data['extents']) * scale,
                           'plate': vertices(OBJECTS / '003_plate/visual/base0.glb') * .025}
            self.world.rgb(False)
            self.min_pixels = {k: max(80, .2 * count) for k, count in self.head_counts().items()}
            self.trajectory_visible = True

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
        pose = self.matrix('bottle')
        lift = float(pose[2, 3] - self.start['bottle'][2])
        tcp_local = (self.tcp(0) - pose[:3, 3]) @ pose[:3, :3]
        distance = float(np.linalg.norm(self.grasp_points - tcp_local, axis=1).min())
        drift = norm(self.position('plate') - self.start['plate'])
        idle = norm(self.tcp(1) - self.idle_start)
        delta = abs(world.robot.get_qpos() - self.joint_start)
        motion, inactive = (float(delta[group[:6]].max()) for group in world.groups)
        grip, other = self.command(), self.command(1)
        contacts = list(self.finger_contacts('bottle'))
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
            return self.window(metrics['physical_success'] and drift <= .001, 150, **metrics)

        heights = [(p - pose[:3, 3]) @ pose[:3, 1] for _, p in contacts]
        metrics.update(bottle_tilt_degrees=float(np.degrees(np.arccos(np.clip(pose[2, 1], -1, 1)))),
                       gripper_approach_abs_z=abs(float(world.wrists[0].global_pose.to_transformation_matrix()[2, 0])),
                       bottle_body_contact=bool(heights and min(heights) >= .05 and max(heights) <= .12))
        metrics = bottle.evaluate_grasp_metrics(metrics, self.pick_rules)
        result = self.window(metrics['physical_success'], self.pick_rules['stable_hold_physics_steps'], **metrics)
        # Match the native trajectory visibility check once per control, and check
        # the current head and wrist segmentation before accepting a stable grasp.
        if result['success']:
            world.rgb(True)
            wrist = world.cameras[1].get_picture('Segmentation')[:, :, 1]
            pixels = int(np.count_nonzero(wrist == self.objects['bottle'].per_scene_id))
            result.update(wrist_bottle_pixels=pixels, fully_in_frame=self.framed(), head_visible=self.visible())
            result['success'] = (self.trajectory_visible and result['head_visible']
                                 and result['fully_in_frame'] and pixels >= 200)
        if self.ticks % 10 == 0 and not result['success'] and self.trajectory_visible:
            world.rgb(False)
            self.trajectory_visible = self.visible()
        result['trajectory_visible'] = self.trajectory_visible
        return result
