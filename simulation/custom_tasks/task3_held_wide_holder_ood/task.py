"""Original Task3 Held scene, with Holder horizontal visual/collision scale x1.4.

Only load_actors is copied from the frozen original; all other physical
behaviors and the success criterion inherit the unchanged Task3Held.
"""
import ssd_paths as paths
from pathlib import Path
import json
import numpy as np
import sapien.core as sapien
import transforms3d as t3d
from envs.utils.actor_utils import Actor
from custom_tasks.task3_cutlery_composition_v2_preview.preview import material
from custom_tasks.task3_held_cutlery_bowl_holder.task import Task3Held

PROMPT = "Initially, you are holding a knife in your {arm} gripper. Place the knife in the holder."
PROTOCOL = "comb3_held_original_instruction_wide_holder40_v1"

class Task3HeldWideHolder(Task3Held):
    def setup_demo(self, **kwargs):
        job = kwargs["job"]
        assert job["variant"] == "held" and job["target"] == "knife"
        assert job["destination"] == "holder" and job["target_side"] == job["arm"]
        super().setup_demo(**kwargs)

    def placement_pose(self, *args, **kwargs):
        raise RuntimeError("OOD evaluation must not use expert placement planning")

    def play_once(self, *args, **kwargs):
        raise RuntimeError("OOD evaluation must not generate expert placement trajectories")

    def load_actors(self):
        import trimesh
        cfg=self.scene_config;rng=np.random.RandomState(self.job['seed']);self.supports={};self.geometry={};self.support_centers={}
        for name,category,index in [('bowl','002_bowl',5),('holder','063_tabletrashbin',3)]:
            base=paths.ROBOTWIN / 'assets/objects'/category
            metadata=json.loads((base/f'model_data{index}.json').read_text())
            scale=np.asarray(metadata['scale'])*(1.7 if name=='bowl' else 1)
            if name == 'holder':
                # The source mesh rotates +90 degrees around X: mesh X and Z
                # become tabletop X/Y. Keep mesh Y (world Z) unchanged.
                scale *= np.array([1.4, 1.0, 1.4])
            rotation=t3d.euler.euler2mat(np.pi/2,0,0)
            mesh=trimesh.load(base/'collision'/f'base{index}.glb',force='mesh',process=False)
            v=(mesh.vertices*scale)@rotation.T
            shift=np.r_[-(v[:,:2].min(0)+v[:,:2].max(0))/2,-v[:,2].min()]
            local=sapien.Pose(shift,t3d.euler.euler2quat(np.pi/2,0,0))
            b=self.scene.create_actor_builder();b.set_physx_body_type('static')
            b.add_multiple_convex_collisions_from_file(filename=str(base/'collision'/f'base{index}.glb'),scale=scale.tolist(),pose=local)
            b.add_visual_from_file(filename=str(Path(cfg['asset_root'])/(name+'_two_tone.glb')),scale=scale.tolist(),pose=local)
            left=self.job['bowl_left'] if name=='bowl' else not self.job['bowl_left']
            xy=np.array([cfg.get('target_center_x',0.)+(-cfg['target_x'] if left else cfg['target_x']),cfg['target_y']])
            xy+=rng.uniform(-cfg.get('target_position_jitter',0.),cfg.get('target_position_jitter',0.),2)
            xy=xy.tolist()
            e=b.build(name='destination_'+name);e.set_pose(sapien.Pose([*xy,.740]))
            self.supports[name]=Actor(e,metadata);self.support_centers[name]=xy
            self.geometry[name]=dict(height=float(np.ptp(v[:,2])),radius=float(min(np.ptp(v[:,:2],axis=0))/2))
        self.asset=json.loads((Path(cfg['asset_root'])/'manifest.json').read_text())[self.target_category]
        self.tool_mesh=trimesh.load(self.asset['visual'],force='mesh',process=False)
        b=self.scene.create_actor_builder();friction=self.scene.create_physical_material(.8,.7,0.)
        for path in self.asset['collision']:b.add_convex_collision_from_file(filename=path,material=friction)
        b.add_visual_from_file(filename=self.asset['visual']);e=b.build(name='tool_'+self.target_category)
        self.fixtures=[]
        if self.variant=='held':
            xy=np.array([self.sign*.20,-.25])+rng.uniform(-.003,.003,2)
            for offset,half in [(-.025,[.045,.033,.04]),(.08,[.012,.033,.04])]:
                b=self.scene.create_actor_builder();b.set_physx_body_type('static')
                b.add_box_collision(half_size=half);b.add_box_visual(half_size=half,material=material(self.scene,[160,130,100]))
                rest=b.build(name='initialization_fixture_'+str(len(self.fixtures)))
                rest.set_pose(sapien.Pose([xy[0]+self.sign*offset,xy[1],.78]));self.fixtures.append(rest)
            rotation=t3d.euler.euler2mat(0,0,0 if self.sign==1 else np.pi)@t3d.euler.euler2mat(0,-np.pi/2,0)
            vertices=self.tool_mesh.vertices@rotation.T
            e.set_pose(sapien.Pose([*xy,.821-vertices[:,2].min()],t3d.quaternions.mat2quat(rotation)))
        else:
            source='bowl' if self.destination=='holder' else 'holder'
            xy=np.array(self.support_centers[source]);xy[0]+=self.sign*(.055 if source=='bowl' else .0);xy+=rng.uniform(-.003,.003,2);assert (xy[0]<0)==(self.execution_arm=='left')
            # Same real falling-and-settling construction as the accepted preview.
            tilt=np.deg2rad((35 if source=='bowl' else 8)+rng.uniform(-1.,1.))
            rotation=t3d.euler.euler2mat(0,0,-np.pi/2 if self.sign==1 else np.pi/2)@t3d.euler.euler2mat(tilt,0,np.pi)@t3d.euler.euler2mat(np.pi,0,0)
            v=self.tool_mesh.vertices@rotation.T
            z=.740+(.055 if source=='bowl' else .012)-v[:,2].min()
            e.set_pose(sapien.Pose([*xy,z],t3d.quaternions.mat2quat(rotation)))
        self.tool=Actor(e,{'scale':[1,1,1]},mass=self.asset['mass_kg'])
