"""Build an in-memory bilateral derivative of MS-Human-700-Manipulation.

The upstream model, meshes, materials and default classes stay on disk.
This research extension replaces the visual left arm with a reflection of
the actuated right arm in the fixed sternum frame. It keeps the original
single bottle, table and initial keyframe (duplicating the arm pose only).

Source: LNSGroup/MS-Human-700, Apache-2.0. The generated XML is modified
and is not an upstream bimanual release.
"""
from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np


MODEL = 'MS-Human-700-Manipulation.xml'
PREFIX = 'L_'


def _expanded(path, root):
    text = path.read_text(encoding='utf-8-sig')
    node = ET.fromstring(text)
    # Preserve the third-party object attribution before its document root.
    if path.name=='Body_Waterbottle.xml' and text.lstrip().startswith('<!--'):
        node.insert(0,ET.Comment(text.split('<!--',1)[1].split('-->',1)[0]))
    for parent in list(node.iter()):
        for inc in parent.findall('include'):
            part = _expanded(root / inc.attrib['file'],root)
            if inc.attrib['file']=='Tendon/Tendon_Arm_Hand_l.xml':
                # Its unactuated routes are replaced by the 67 active copies.
                parent.remove(inc)
                continue
            index = list(parent).index(inc)
            parent[index:index+1] = list(part)
    return node


def _floats(values):
    return ' '.join(format(float(v),'.17g') for v in values)


def _reflect(node):
    # Polar vectors map by S=diag(1,1,-1), while hinge axes and the vector
    # part of a quaternion transform by det(S) S. Thus q keeps the same sign.
    for el in node.iter():
        for k in ('name','body1','body2','joint1','joint2','site','sidesite','geom','mesh','tendon'):
            if k in el.attrib:
                el.set(k,PREFIX+el.attrib[k])
        for k,mul in (('pos',(1,1,-1)),('quat',(1,-1,-1,1)),('axis',(-1,-1,1))):
            if k in el.attrib:
                el.set(k,_floats(np.fromstring(el.attrib[k],sep=' ')*mul))
    return node


def _static_attachments(source,root,arm,routes):
    """Mirror sternum and latissimus origins including off-centre rib sites."""
    local = {el.get('name') for el in arm.iter('site')}
    external = {el.attrib['site'] for route in routes for el in route.iter('site')}-local
    # Ribs have their own offsets and rotations. Express the reflected sites
    # in the common fixed sternum so all muscle path lengths match exactly.
    original = mj.MjModel.from_xml_path(str(source))
    state = mj.MjData(original)
    mj.mj_forward(original,state)
    mid = original.body('sternum').id
    frame = state.xmat[mid].reshape(3,3)
    torso = root.find(".//body[@name='sternum']")
    for name in sorted(external):
        sid = original.site(name).id
        if original.body_weldid[original.site_bodyid[sid]]!=0:
            raise ValueError(f'{name} must have a fixed parent')
        pt = state.site_xpos[sid]*[1,-1,1]
        loc = frame.T@(pt-state.xpos[mid])
        ET.SubElement(torso,'site',name=PREFIX+name,pos=_floats(loc))


def build_xml(source: Path) -> str:
    """Expanded XML with absolute assets. qpos = right 42, left 42, object 6.

    Controls and activation states are 81 right, 81 left. Each mirrored
    name is exactly 'L_' + the complete right-hand name. Use keyframe 0
    for the upstream manipulation pose, not the all-zero object joints.
    """
    source = Path(source).resolve()
    if source.is_dir():
        source = source / MODEL
    root = _expanded(source,source.parent)
    root.set('model','MS_Human_700_bilateral_derivative')
    root.insert(0,ET.Comment('Modified MS-Human-700-Manipulation, bilateral arm extension'))
    for el in root.iter():
        if 'file' in el.attrib:
            el.set('file',str((source.parent / el.attrib['file']).resolve()))
    sternum = root.find(".//body[@name='sternum']")
    arm = sternum.find("body[@name='clavicle_r']")
    visual = sternum.find("body[@name='clavicle_l']")
    if visual is None or len(list(arm.iter('joint')))!=42:
        raise ValueError('expected official 42-joint right arm and fixed left arm')
    # Negative mesh scale reflects source vertex coordinates before MuJoCo
    # recentres them. The upstream hand contains both primitive and mesh geoms.
    meshes = {g.get('mesh') for g in arm.iter('geom') if 'mesh' in g.attrib}
    for section in root.findall('asset'):
        for asset in section.findall('mesh'):
            if asset.get('name') in meshes:
                mirror = _reflect(deepcopy(asset))
                scale = np.fromstring(asset.get('scale','1 1 1'),sep=' ')
                mirror.set('scale',_floats(scale*[1,1,-1]))
                section.append(mirror)
    sternum[list(sternum).index(visual)] = _reflect(deepcopy(arm))
    for group in ('equality','contact'):
        section = root.find(group)
        section.extend([_reflect(deepcopy(part)) for part in section])
    controls = root.find('actuator')
    tendons = {el.attrib['name']:el for el in root.findall('tendon/spatial')}
    routes = [tendons[el.attrib['tendon']] for el in controls]
    if len(routes)!=81:
        raise ValueError('unexpected right muscle layout')
    _static_attachments(source,root,arm,routes)
    old_sites = {el.get('name') for el in visual.iter('site')}
    right_sites = {el.get('name') for el in arm.iter('site')}
    for section in root.findall('tendon'):
        for t in section.findall('spatial'):
            name = t.get('name')
            if name.startswith('LD_') and name.endswith('_l_tendon'):
                section.remove(t)
                continue
            # Passive torso routes still reference anchors of the old
            # visual arm. Switch these to the corresponding reflected sites.
            for el in t.iter('site'):
                if el.get('site') in old_sites:
                    old = el.attrib['site']
                    candidates = [old.replace('_L-P',s) for s in ('_R-P','-P')]
                    match, = [s for s in candidates if s in right_sites]
                    el.set('site',PREFIX+match)
    root.findall('tendon')[-1].extend([_reflect(deepcopy(t)) for t in routes])
    controls.extend([_reflect(deepcopy(el)) for el in controls])
    key = root.find('keyframe/key')
    q = key.attrib['qpos'].split()
    if len(q)!=48:
        raise ValueError('expected original manipulation keyframe')
    key.set('qpos',' '.join(q[:42]+q))
    return ET.tostring(root,encoding='unicode')
