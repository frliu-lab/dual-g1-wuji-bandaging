"""MS-Human-700 manipulation derivative. Two compliant cylindrical load cells.
The simulated forearm supports end at each wrist. Digits are muscle-actuated.
"""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from grip_pose import SOURCE, OUT, GEOMS, plan
from bilateral import build_xml

def fmt(v):
    return ' '.join(str(float(x)) for x in v)

def references():
    return plan([0.,-.086,-.046])

def scene(dt,ref,ctr,B,offset_mm=0):
    root=ET.fromstring(build_xml(SOURCE))
    world=root.find('worldbody')
    for name in ['waterbottle','target']:
        world.remove(world.find("body[@name='%s']"%name))
    key=root.find('keyframe/key')
    key.set('qpos',' '.join(key.get('qpos').split()[:84]+['0','0']))
    table=world.find("body[@name='table']")
    table.set('pos','0.45 0 0.802')
    table[0].set('rgba','.19 .26 .30 1')
    table[0].attrib.pop('material',None)
    for side in range(2):
        D=np.array([1.,1-2*side,1.])
        C=(ctr+offset_mm*.001*B[:,2])*D
        U=B[:,0]*D
        body=ET.SubElement(world,'body',name=f'rig{side}',pos=fmt(C),gravcomp='1')
        ET.SubElement(body,'inertial',mass='.22',pos='0 0 0',diaginertia='.0008 .0008 .0008')
        ET.SubElement(body,'joint',name=f'spring{side}',type='slide',axis=fmt(B[:,2]*D),
                      stiffness='10000',damping='76',limited='false',armature='0')
        ET.SubElement(body,'geom',name='loadcell'+str(side),type='cylinder',size='.024 .080',zaxis=fmt(U),
            rgba='.87 .76 .55 1',solref='.004 1',solimp='.95 .99 .001',friction='.75 .001 .0001',margin='0',priority='2')
        # Anchor supports and end faces are visual only, outside the grasp zone.
        for k in [-1,1]:
            p=k*U*.083
            ET.SubElement(body,'geom',type='cylinder',pos=fmt(p),zaxis=fmt(U),size='.023 .003',
                rgba='.10 .42 .45 1',contype='0',conaffinity='0')
            ET.SubElement(table,'geom',type='capsule',fromto=fmt(np.r_[C+p-[.45,0,.802],(C+p-[.45,0,.802])*[1,1,0]+[0,0,.020]]),size='.006',
                rgba='.18 .29 .33 1',contype='0',conaffinity='0')
    xml=ET.tostring(root,encoding='unicode')
    m=mj.MjModel.from_xml_string(xml)
    m.opt.timestep=dt
    m.opt.cone=mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.impratio=5.
    m.opt.iterations=60
    m.opt.tolerance=1.e-10
    m.geom_margin[:]=0.
    sup=np.r_[0:20,42:62]
    m.qpos_spring[sup]=m.key_qpos[0,sup]
    m.jnt_stiffness[sup]=np.tile([6000.]*16+[1500.]*4,2)
    m.dof_damping[sup]=np.tile([82.]*16+[4.]*4,2)
    m.jnt_solref[:,0]=.004
    m.eq_solref[:,0]=.005
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,0)
    for h in range(2):
        d.qpos[42*h+20:42*h+42]=ref[0]
    mj.mj_forward(m,d)
    ids=np.array([[m.geom(p+g).id for g in GEOMS] for p in ('','L_')])
    obj=np.array([m.geom(f'loadcell{h}').id for h in range(2)])
    return m,d,ids,obj,sup
