from lift_scene import make,BASE
from lift_plan import RADIUS,HALF
import numpy as np
import mujoco as mj

def prepare(hz=4000):
    with np.load(BASE/'design.npz') as x:
        m,d,ids,obj=make(1./hz,dict(x))
    m.vis.quality.offsamples=4
    m.vis.quality.shadowsize=1536
    m.vis.map.shadowscale=1.05
    m.vis.map.znear=.001
    m.vis.headlight.ambient[:]=[.37,.39,.44]
    m.vis.headlight.diffuse[:]=[.54,.57,.59]
    m.vis.headlight.specular[:]=[.08,.08,.08]
    m.light_diffuse[:]=[.43,.42,.38]
    m.light_specular[:]=.08
    m.tex_data[:m.tex_adr[1]].reshape(-1,3)[:]=[26,42,56]
    m.vis.rgba.haze[:]=[.09,.15,.20,1.]
    m.geom_rgba[0,-1]=0
    bones=(m.geom_group==0)&(m.geom_type==mj.mjtGeom.mjGEOM_MESH)
    m.geom_rgba[bones]=[.84,.81,.74,1.]
    skin=(m.geom_group==1)
    m.geom_rgba[skin]=[.47,.73,.85,.40]
    m.geom_rgba[obj]=[.97,.91,.76,1.]
    m.tendon_group[:]=4
    m.tendon_rgba[:,3]=0.
    mj.mj_forward(m,d)
    m.geom_group[bones & (d.geom_xpos[:,0]<.04)]=4
    m.geom_rgba[m.geom('bench').id]=[.36,.46,.53,1.]
    m.vis.quality.numslices=128
    m.vis.quality.numstacks=24
    m.vis.headlight.ambient[:]=[.31,.33,.35]
    m.vis.map.znear=.002
    for i in list(range(43,81))+list(range(124,162)):
        k=m.actuator_trnid[i,0]
        m.tendon_group[k]=0
        m.tendon_rgba[k]=[.84,.36,.27,.58]
        m.tendon_width[k]=.00051
    opt=mj.MjvOption()
    opt.flags[mj.mjtVisFlag.mjVIS_TENDON]=True
    opt.flags[mj.mjtVisFlag.mjVIS_ACTUATOR]=False
    opt.tendongroup[1:]=0
    opt.geomgroup[3:]=0
    opt.sitegroup[:]=0
    return m,d,ids,obj,opt

def show(m,d,ids,obj,opt,z,k):
    d.qpos[:]=z['q'][k]
    d.qvel[:]=z['v'][k]
    d.act[:]=z['act'][k]
    mj.mj_forward(m,d)
    f=np.sqrt(np.clip(z['fb'][k,:,:5]/2.,0.,1.)).reshape(2,5,1)
    m.geom_rgba[ids[:,2::3]]=np.array([.43,.69,.80,.40])+f*np.array([-.31,.26,-.02,.60])

def render(r,d,opt,pos,az,el,dist):
    cam=mj.MjvCamera()
    cam.type=mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth=az;cam.elevation=el;cam.distance=dist
    cam.lookat[:]=pos
    m=d.model
    r.update_scene(d,camera=cam,scene_option=opt)
    if dist<.5 and az>90:
        # Keep the distant torso visible in a subdued shade behind the hands.
        for geom in r.scene.geoms[:r.scene.ngeom]:
            if geom.type==mj.mjtGeom.mjGEOM_MESH and geom.pos[0]<.13:
                geom.rgba[:3]=[.16,.23,.28]
                geom.specular=0.
    light=r.scene.lights[1]
    light.type=mj.mjtLightType.mjLIGHT_SPOT
    light.pos[:]=[.76,-.24,1.96]
    light.dir[:]=np.array([-.35,.24,-.96])/np.linalg.norm([-.35,.24,-.96])
    light.diffuse[:]=[.57,.58,.58]
    light.cutoff=39.
    return r.render()
