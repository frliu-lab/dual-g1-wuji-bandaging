"""Moving-wrist bench from loaded MuJoCo checkpoints; objects remain free under gravity."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj
from mujoco import rollout
from scipy.optimize import least_squares

OUT = Path(__file__).resolve().parents[2] / 'outputs/wuji_multiagent/bandage_v0'
XML = OUT / 'joint_spool_grasp_static_z0p78_axisx_root0p55_rooty0p1_rootyawm30p0_spoolz0p702_handle_variant.xml'


def bench(kind, gravity_axis=None):
    dressing = kind == 'dressing'
    manifest = 'joint_dressing_pickup_sustained_one_second_demo_manifest.json' if dressing else 'joint_handle_pickup_20mm_joint_pass_manifest.json'
    record = json.loads((OUT / manifest).read_text())
    stem = Path(record['source_pilot' if dressing else 'source_report']).stem
    seed = np.load(OUT / (stem+'_final_state.npz'))
    obj = 'dressing_pad' if dressing else 'bandage_spool'
    prefix = 'g1_a/wuji_right/r_' if dressing else 'g1_b/wuji_left/l_'
    wrist = prefix + 'wrist'
    full = mj.MjModel.from_xml_path(str(XML))
    orig = mj.MjData(full)
    orig.qpos[:] = seed['qpos']
    orig.qvel[:] = seed['qvel']
    mj.mj_forward(full,orig)
    root = ET.parse(XML).getroot()
    world = root.find('worldbody')
    hand = world.find(f".//body[@name='{wrist}']")
    item = world.find(f".//body[@name='{obj}']")
    world.clear()
    world.extend([hand,item])
    needed_meshes={g.get('mesh') for g in world.iter('geom') if g.get('mesh')}
    assets=root.find('asset')
    for asset in list(assets):
        if asset.tag=='mesh' and asset.get('name') not in needed_meshes: assets.remove(asset)
    root.find('size').attrib={'memory':'8M'}
    hand.set('mocap','true')
    for key,vec in [('pos',orig.body(wrist).xpos),('quat',orig.body(wrist).xquat)]:
        hand.set(key,' '.join(map(str,vec)))
    for tag in ('sensor','tendon'):
        node=root.find(tag)
        if node is not None: root.remove(node)
    contact=root.find('contact')
    for entry in list(contact):
        if not all(entry.get(k,'').startswith(prefix) for k in ('body1','body2')):
            contact.remove(entry)
    acts=root.find('actuator')
    for a in list(acts):
        if not a.get('joint','').startswith(prefix): acts.remove(a)
    sensors=ET.SubElement(root,'sensor')
    for digit in ('thumb','index_finger'):
        for part in ('middle','distal','tip_sensor_frame'):
            body=hand.find(f".//body[@name='{prefix+digit}_{part}']")
            site=digit+'_'+part+'_touch'
            ET.SubElement(body,'site',name=site,size='.06')
            ET.SubElement(sensors,'touch',site=site)
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    start=mj.MjData(m)
    for j in range(m.njnt):
        n=m.joint(j).name
        start.joint(n).qpos[:]=orig.joint(n).qpos
        start.joint(n).qvel[:]=orig.joint(n).qvel
    mj.mj_forward(m,start)
    if gravity_axis is not None:
        axis=np.eye(3)[abs(gravity_axis)-1]*np.sign(gravity_axis)
        m.opt.gravity[:]=9.81*start.body(wrist).xmat.reshape(3,3)@axis
        mj.mj_forward(m,start)
    actuators=m.actuator_trnid[:,0]
    q,v=m.jnt_qposadr[actuators],m.jnt_dofadr[actuators]
    item_id=m.body(obj).id
    obj_geoms=set(np.flatnonzero(m.geom_bodyid==item_id))
    contacts=[]
    for digit in ('thumb','index_finger'):
        samples=[]
        for i,c in enumerate(start.contact):
            if not obj_geoms.intersection(c.geom): continue
            g=next(g for g in c.geom if g not in obj_geoms)
            b=m.geom_bodyid[g]
            if not m.body(b).name.startswith(prefix+digit+'_'): continue
            n=c.frame[:3]*(1 if c.geom[0] in obj_geoms else -1)
            samples.append((c.dist,b,c.pos.copy(),n.copy()))
        _,b,pos,n=min(samples,key=lambda s:s[0])
        contacts.append((b,start.xmat[b].reshape(3,3).T@(pos-start.xpos[b]),pos-start.xpos[item_id],n))
    direction=orig.geom('wound_target_visual').xpos-orig.body(obj).xpos
    direction/=np.linalg.norm(direction)
    rows=[]
    # Find an equilibrium where the free object needs zero external wrench.
    # Use inverse contact dynamics only to choose bounded finger references.
    equilibrium=mj.MjData(m)
    equilibrium.qpos[:]=start.qpos
    digits=[i for i,j in enumerate(actuators) if any(k in m.joint(j).name for k in ('thumb_','index_finger_'))]
    dof=m.body(obj).dofadr[0]
    def residual(delta):
        equilibrium.qpos[q[digits]]=start.qpos[q[digits]]+delta
        mj.mj_inverse(m,equilibrium)
        wrench=equilibrium.qfrc_inverse[dof:dof+6]
        return np.r_[wrench[:3],wrench[3:]/.035,.008*delta]
    fits=[]
    for offset in (0.,.018,-.018):
        bounds=m.jnt_range[actuators[digits]].T-start.qpos[q[digits]]
        fit=least_squares(residual,np.clip(np.full(len(digits),offset),*bounds),bounds=bounds,max_nfev=140)
        err=np.linalg.norm(residual(fit.x)[:6])
        nominal=equilibrium.qpos[q]+equilibrium.qfrc_inverse[v]/m.actuator_gainprm[:,0]
        fits.append((err,nominal.copy()))
    err,balanced=min(fits,key=lambda f:f[0])
    state_spec=mj.mjtState.mjSTATE_FULLPHYSICS
    state=np.empty(mj.mj_stateSize(m,state_spec))
    mj.mj_getState(m,start,state,state_spec)
    rng=np.random.default_rng(9241)
    workers=[mj.MjData(m) for _ in range(6)]
    center=start.xpos[item_id].copy()
    adr=1+m.jnt_qposadr[m.body(obj).jntadr[0]]
    tuned=start.qpos[q].copy()
    control_spec=int(mj.mjtState.mjSTATE_CTRL)|int(mj.mjtState.mjSTATE_MOCAP_POS)|int(mj.mjtState.mjSTATE_MOCAP_QUAT)
    for horizon,spread in ((150,.30),(350,.20),(650,.13),(1100,.09),(1900,.05),(2500,.025)):
        u=np.clip((np.arange(horizon)*m.opt.timestep-.35)/1.5,0,1)
        xyz=.075*(u*u*(3-2*u))[:,None]*direction
        for generation in range(12):
            population=np.tile(tuned,(32,1))
            population[1:,digits]+=rng.normal(0,spread,(31,len(digits)))
            population=np.clip(population,*m.actuator_ctrlrange.T)
            controls=np.empty((32,horizon,m.nu+7))
            controls[:,:,:m.nu]=population[:,None,:]
            controls[:,:,m.nu:m.nu+3]=start.mocap_pos[0]+xyz
            controls[:,:,m.nu+3:]=start.mocap_quat[0]
            states,sensed=rollout.rollout(m,workers,state,controls,control_spec=control_spec,persistent_pool=True)
            dist=np.linalg.norm(states[:,:,adr:adr+3]-center-xyz,axis=2)
            quat_dist=1-np.abs(states[:,:,adr+3:adr+7]@start.xquat[item_id])
            load=np.minimum(sensed[:,:,:3].sum(axis=2),sensed[:,:,3:].sum(axis=2))
            valid=(dist<.0045)&(quat_dist<.007)&(load>.05)
            cost=(np.mean(np.minimum(dist,.05)+.2*np.minimum(quat_dist,.1),axis=1)
                  -.07*np.mean(valid,axis=1)-.12*np.mean(np.logical_and.accumulate(valid[:,5:],axis=1),axis=1))
            tuned=population[np.argmin(cost)].copy()
    for goal in (.4,1.,2.,3.,5.,0.,-1.,-2.):
        d=mj.MjData(m)
        d.qpos[:]=start.qpos
        d.qvel[:]=start.qvel
        mj.mj_forward(m,d)
        t0=d.mocap_pos[0].copy()
        center=d.xpos[item_id].copy()
        worst=0.
        worst_angle=0.
        longest=streak=0.
        last=d.time
        step=0
        online=tuned.copy()
        forecast_rng=np.random.default_rng(820)
        while d.time<2.5:
            u=np.clip((d.time-.35)/1.5,0,1)
            shift=.075*u*u*(3-2*u)*direction
            d.mocap_pos[0]=t0+shift
            desired=center+shift
            tau=d.qfrc_bias[v].copy()
            for b,local,offset,normal in contacts:
                p=d.xpos[b]+d.xmat[b].reshape(3,3)@local
                jac=np.zeros((3,m.nv))
                mj.mj_jac(m,d,jac,None,p,b)
                force=-goal*normal-.5*m.body_mass[item_id]*m.opt.gravity+75*(desired+offset-p)
                tau+=jac[:,v].T@force
            ctrl=start.qpos[q]+tau/m.actuator_gainprm[:,0]
            if goal==-2 and step%25==0:
                h=120
                u_pred=np.clip((d.time+np.arange(h)*m.opt.timestep-.35)/1.5,0,1)
                shift_pred=.075*(u_pred*u_pred*(3-2*u_pred))[:,None]*direction
                mj.mj_getState(m,d,state,state_spec)
                pop=np.tile(online,(30,1))
                pop[1]=tuned
                pop[2:,digits]+=forecast_rng.normal(0,1,(28,len(digits)))*np.linspace(.025,.25,28)[:,None]
                pop=np.clip(pop,*m.actuator_ctrlrange.T)
                us=np.empty((len(pop),h,m.nu+7))
                us[:,:,:m.nu]=pop[:,None,:]
                us[:,:,m.nu:m.nu+3]=t0+shift_pred
                us[:,:,m.nu+3:]=d.mocap_quat[0]
                xs,ss=rollout.rollout(m,workers,state,us,control_spec=control_spec,persistent_pool=True)
                dist=np.linalg.norm(xs[:,:,adr:adr+3]-center-shift_pred,axis=2)
                angle=2*np.arccos(np.clip(np.abs(xs[:,:,adr+3:adr+7]@start.xquat[item_id]),0,1))
                loads=np.minimum(ss[:,:,:3].sum(axis=2),ss[:,:,3:].sum(axis=2))
                cost=np.mean(dist/.005+angle/.26+2*np.maximum(0,.10-loads)/.10,axis=1)
                online=pop[np.argmin(cost)].copy()
            d.ctrl[:]=np.clip(online if goal==-2 else (tuned if goal<0 else (ctrl if goal else balanced)),*m.actuator_ctrlrange.T)
            step+=1
            mj.mj_step(m,d)
            drift=1000*np.linalg.norm(d.xpos[item_id]-desired)
            angle=np.degrees(2*np.arccos(np.clip(abs(d.xquat[item_id]@start.xquat[item_id]),0,1)))
            worst_angle=max(worst_angle,angle)
            worst=max(worst,drift)
            loads=np.zeros(2)
            normals=np.zeros((2,3))
            for i,c in enumerate(d.contact):
                if not obj_geoms.intersection(c.geom): continue
                g=next(g for g in c.geom if g not in obj_geoms)
                name=m.body(m.geom_bodyid[g]).name
                for k,digit in enumerate(('thumb','index_finger')):
                    if name.startswith(prefix+digit+'_'):
                        f=np.zeros(6)
                        mj.mj_contactForce(m,d,i,f)
                        loads[k]+=f[0]
                        normals[k]+=f[0]*c.frame[:3]*(1 if c.geom[0] in obj_geoms else -1)
            good=min(loads)>.05 and normals[0]@normals[1]<-.5*np.prod(np.linalg.norm(normals,axis=1)) and drift<5 and angle<15
            streak=streak+d.time-last if good else 0.
            longest=max(longest,streak)
            last=d.time
            if drift>25 or any(d.warning.number): break
        rows.append(dict(force_goal_n=goal if goal>0 else None,controller='receding horizon' if goal==-2 else ('rollout fit' if goal<0 else ('inverse equilibrium' if not goal else 'Cartesian pinch')),
                         fitted_reference=tuned.tolist() if goal<0 else None,
                         equilibrium_residual=err if not goal else None,end_s=d.time,max_drift_mm=worst,max_angle_deg=worst_angle,
                         longest_opposed_s=longest,passed=bool(longest>=2.49 and not any(d.warning.number))))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gravity-axis',type=int,choices=(-3,-2,-1,1,2,3))
    axis=parser.parse_args().gravity_axis
    results={name:bench(name,axis) for name in ('dressing','reel')}
    results['scope']='Separate free objects, prescribed wrist translation 75 mm with 1.5 s smooth motion. No other hand, tray, or attachment.'
    results['gravity_axis_in_wrist_frame']=axis
    suffix='' if axis is None else f'_gravity{axis}'
    (OUT/f'moving_wrist_opposed_grip{suffix}.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))
