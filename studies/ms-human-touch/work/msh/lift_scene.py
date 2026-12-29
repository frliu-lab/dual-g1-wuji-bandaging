"""Two hands above one unconstrained roll, initially resting on a flat bench."""
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from apparatus import fmt
from bilateral import build_xml
from grip_pose import SOURCE,GEOMS
from lift_plan import CENTER,MASS,HALF,RADIUS,BASE

ARM=np.r_[0:20,42:62]
def make(dt,plan,mass=MASS,mu=.8):
    root=ET.fromstring(build_xml(SOURCE))
    world=root.find('worldbody')
    for name in ['waterbottle','target','table']:
        world.remove(world.find("body[@name='%s']"%name))
    root.remove(root.find('keyframe'))
    level=CENTER[2]-RADIUS
    ET.SubElement(world,'geom',name='bench',type='box',pos=fmt([.47,0,level-.018]),
                  size='.30 .44 .018',rgba='.29 .37 .41 1',friction='.64 .002 .0001',priority='3',
                  solref='.004 1',solimp='.95 .99 .001')
    roll=ET.SubElement(world,'body',name='roll',pos=fmt(CENTER),quat='1 -1 0 0')
    ET.SubElement(roll,'freejoint',name='free_roll')
    transverse=mass*(3*(RADIUS**2+.009**2)+4*HALF**2)/12
    axial=.5*mass*(RADIUS**2+.009**2)
    ET.SubElement(roll,'inertial',mass=str(mass),pos='0 0 0',diaginertia=fmt([transverse,transverse,axial]))
    ET.SubElement(roll,'geom',name='bandage',type='cylinder',size=fmt([RADIUS,HALF]),
            rgba='.99 .92 .76 1',solref='.004 1',solimp='.95 .99 .001',friction=fmt([mu,.001,.0001]),
            priority='2',condim='3',margin='0')
    # Woven edge stripes and core markings are visual, with no contact or load.
    def detail(pos,size,color):
        ET.SubElement(roll,'geom',type='cylinder',pos=fmt(pos),size=fmt(size),rgba=color,
                      contype='0',conaffinity='0',mass='0')
    for s in [-1,1]:
        detail([0,0,s*(HALF-.004)],[RADIUS+.00010,.0014],'.16 .63 .64 1')
        detail([0,0,s*(HALF+.00008)],[.011,.0001],'.68 .56 .40 1')
        detail([0,0,s*(HALF+.00018)],[.009,.0001],'.14 .16 .18 1')
    ET.SubElement(roll,'geom',type='box',pos=fmt([RADIUS,0,0]),size='.00012 .00095 .094',
                  rgba='.79 .62 .36 1',contype='0',conaffinity='0',mass='0')
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    m.opt.timestep=dt
    m.opt.cone=mj.mjtCone.mjCONE_ELLIPTIC
    m.opt.integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.impratio=8.
    m.opt.iterations=60
    m.opt.tolerance=1.e-11
    # Retain the two rim contacts as the last micron of table load is released.
    m.opt.ccd_tolerance=1.e-11
    m.opt.ccd_iterations=100
    m.geom_margin[:]=0.
    m.jnt_stiffness[ARM]=0.
    m.dof_damping[ARM]=np.tile([82.]*16+[4.]*4,2)
    m.jnt_solref[:,0]=.004
    m.eq_solref[:,0]=.005
    d=mj.MjData(m)
    for h in range(2):
        d.qpos[42*h:42*h+20]=plan['arm_q'][-1]
        d.qpos[42*h+20:42*h+42]=plan['ref'][0]
    m.qpos_spring[ARM]=d.qpos[ARM]
    mj.mj_forward(m,d)
    ids=np.array([[m.geom(p+g).id for g in GEOMS] for p in ('','L_')])
    return m,d,ids,m.geom('bandage').id
