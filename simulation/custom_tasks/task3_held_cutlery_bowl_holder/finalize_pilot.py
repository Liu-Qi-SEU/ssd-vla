"""Verify only this pilot's current receipts and build a video browsing index."""
import ssd_paths as paths
from pathlib import Path
import hashlib
import html
import json
import sys

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont

ROOT=paths.OVERLAY / 'custom_tasks/task3_held_cutlery_bowl_holder'


def visibility(row,receipt):
    camera=receipt['camera_contract']['cameras']['head_camera']
    transform=np.asarray(camera['pose_matrix'])
    k=np.asarray(camera['intrinsic_matrix'])
    results={}
    for name,category,index in [('bowl','002_bowl',5),('holder','063_tabletrashbin',3)]:
        source=paths.ROBOTWIN / 'assets/objects'/category
        metadata=json.loads((source/f'model_data{index}.json').read_text())
        scale=np.asarray(metadata['scale'])*(1.7 if name=='bowl' else 1.)
        rotation=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
        collision=trimesh.load(source/'collision'/f'base{index}.glb',force='mesh',process=False)
        collision_vertices=(collision.vertices*scale)@rotation.T
        shift=np.r_[-(collision_vertices[:,:2].min(0)+collision_vertices[:,:2].max(0))/2,-collision_vertices[:,2].min()]
        mesh=trimesh.load(ROOT/'assets'/f'{name}_two_tone.glb',force='mesh',process=False)
        world=(mesh.vertices*scale)@rotation.T+shift+receipt['handoff']['supports'][name]['position']
        local=(world-transform[:3,3])@transform[:3,:3]
        uv=np.column_stack([k[0,2]-k[0,0]*local[:,1]/local[:,0],
                            k[1,2]-k[1,1]*local[:,2]/local[:,0]])
        inside=(local[:,0]>0)&(uv[:,0]>=1)&(uv[:,0]<camera['width']-1)&(uv[:,1]>=1)&(uv[:,1]<camera['height']-1)
        results[name]=dict(vertices_inside_image_fraction=float(inside.mean()),
                           pixel_min=uv.min(0).tolist(),pixel_max=uv.max(0).tolist())
        assert inside.all(),(row['id'],name,results[name])
    return results
