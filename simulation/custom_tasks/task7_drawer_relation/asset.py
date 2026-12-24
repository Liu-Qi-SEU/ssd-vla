"""A meter-scale, single-drawer articulated unit with a real graspable handle."""
from pathlib import Path
from xml.sax.saxutils import escape
import hashlib
import os

def prepare_asset(root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    def box(name,xyz,size,color):
        geo=f'<origin xyz="{xyz}"/><geometry><box size="{size}"/></geometry>'
        return f'<visual name="{name}">{geo}<material name="{name}"><color rgba="{color}"/></material></visual><collision>{geo}</collision>'
    parts=[]
    for color,rgba in [('red','.8 .055 .035 1'),('blue','.025 .20 .85 1')]:
        shell=''.join(box(n,p,s,'.72 .64 .50 1') for n,p,s in [
            ('bottom','0 0 .006','.226 .216 .012'),('top','0 0 .149','.226 .216 .012'),
            ('left','-.107 0 .077','.012 .216 .13'),('right','.107 0 .077','.012 .216 .13'),
            ('back','0 .102 .077','.202 .012 .13')])
        drawer=''.join(box(n,p,s,rgba if n=='front' else '.65 .56 .42 1') for n,p,s in [
            ('floor','0 -.003 .027','.194 .186 .010'),('side_l','-.092 -.003 .070','.010 .18 .076'),
            ('side_r','.092 -.003 .070','.010 .18 .076'),('rear','0 .082 .070','.18 .010 .076'),
            ('front','0 -.101 .077','.202 .012 .126')])
        drawer+=''.join(box(n,p,s,'.18 .18 .18 1') for n,p,s in [
            ('handle','0 -.222 .077','.060 .040 .046'),('handle_stem','0 -.162 .077','.018 .120 .018')])
        xml=f'''<?xml version="1.0"?><robot name="single_drawer_{color}">
<link name="housing">{shell}</link>
<link name="drawer"><inertial><origin xyz="0 0 .07"/><mass value=".15"/><inertia ixx=".0009" iyy=".0009" izz=".0009" ixy="0" ixz="0" iyz="0"/></inertial>{drawer}</link>
<joint name="drawer_slide" type="prismatic"><parent link="housing"/><child link="drawer"/><origin xyz="0 0 0"/><axis xyz="0 -1 0"/><limit lower="0" upper=".145" effort="50" velocity=".5"/><dynamics damping="3" friction=".1"/></joint></robot>'''
        p=root/(color+'.urdf')
        if p.exists():
            if p.read_text()!=xml:raise RuntimeError('Refusing to overwrite a different derived drawer asset')
        else:
            tmp=root/(color+f'.{os.getpid()}.tmp');tmp.write_text(xml);tmp.replace(p)
        parts.append(str(p))
    return parts
