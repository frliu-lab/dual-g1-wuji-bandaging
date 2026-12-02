"""Moving-wrist bench from loaded MuJoCo checkpoints; objects remain free under gravity."""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco as mj
from mujoco import rollout
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parents[2] / 'outputs/wuji_multiagent/bandage_v0'
XML = OUT / 'joint_spool_grasp_static_z0p78_axisx_root0p55_rooty0p1_rootyawm30p0_spoolz0p702_handle_variant.xml'


def bench(kind, gravity_axis=None,center_grasp=False,travel_mm=75.,face_pinch=False,dynamic_wrist=False,bank=None,refine=False,collar_mm=None,hanging_reel=False,flat_handle=False,orbit=False,pair_feedback=False,tripod=False):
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
    if flat_handle and not dressing:
        handle=item.find("geom[@name='bandage_handle_prototype']")
        handle.set('type','box')
        handle.set('size','.008 .018 .040')
    if collar_mm is not None and not dressing:
        ET.SubElement(item,'geom',name='upper_grip_collar',type='cylinder',size='.020 .002',
                      pos=f'0 0 {.065+.001*collar_mm}',mass='.003',friction='1 .005 .0001')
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
    if dynamic_wrist:
        hand.attrib.pop('mocap')
        hand.insert(0,ET.Element('freejoint',name='bench_wrist_free'))
        ET.SubElement(world,'body',name='bench_wrist_reference',mocap='true',
                      pos=hand.get('pos'),quat=hand.get('quat'))
        eq=ET.SubElement(root,'equality')
        ET.SubElement(eq,'weld',body1=wrist,body2='bench_wrist_reference',solref='.005 1')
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
    if pair_feedback:
        for digit in ('thumb','index_finger'):
            for part in ('middle','distal','tip_sensor_frame'):
                body=hand.find(f".//body[@name='{prefix+digit}_{part}']")
                surface=next(g for g in body.findall('geom') if g.get('contype','1')!='0')
                if not surface.get('name'): surface.set('name',digit+'_'+part+'_contact_mesh')
                ET.SubElement(sensors,'contact',geom1=('dressing_pad_contact' if dressing else 'bandage_handle_prototype'),
                              geom2=surface.get('name'),data='force',reduce='netforce')
    m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    start=mj.MjData(m)
    for j in range(m.njnt):
        n=m.joint(j).name
        if n=='bench_wrist_free': continue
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
    shift_seed=np.zeros(3)
    grasp_fit=None
    if face_pinch:
        grip_digits=('thumb','index_finger','middle_finger') if tripod and not dressing else ('thumb','index_finger')
        tips=[next(g for g in range(m.ngeom) if m.geom_contype[g] and
                   m.body(m.geom_bodyid[g]).name==prefix+digit+'_tip_sensor_frame') for digit in grip_digits]
        tips_xyz=start.geom_xpos[tips].copy()
        z=tips_xyz[0]-tips_xyz[1]
        z/=np.linalg.norm(z)
        x=start.xmat[item_id].reshape(3,3)[:,0].copy()
        x-=z*(x@z)
        x/=np.linalg.norm(x)
        R=np.column_stack((x,np.cross(z,x),z))
        if not dressing:
            # The reel hangs below the spindle pinch, with gravity projected into
            # the plane perpendicular to the thumb/index opposition direction.
            up=-m.opt.gravity/np.linalg.norm(m.opt.gravity)
            shaft=up-z*(z@up)
            shaft/=np.linalg.norm(shaft)
            R=np.column_stack((z,np.cross(shaft,z),shaft))
        initial=start.joint(obj+'_free').qpos.copy()
        seed_q=start.qpos[q].copy()
        finger_ids=[i for i,j in enumerate(actuators) if any(k+'_' in m.joint(j).name for k in grip_digits)]
        inds=q[finger_ids]
        mid=tips_xyz[:2].mean(axis=0)
        jpos=start.joint(obj+'_free').qpos
        mj.mju_mat2Quat(jpos[3:],R.ravel())
        geom=m.geom('dressing_pad_contact' if dressing else 'bandage_handle_prototype').id
        mid-=R@m.geom_pos[geom]
        other=[g for g in range(m.ngeom) if g not in obj_geoms and m.geom_contype[g] and g not in tips]
        def fit_face(params):
            start.qpos[inds]=params[:-3]
            jpos[:3]=mid+params[-3:]
            mj.mj_forward(m,start)
            errs=[]
            for index,(sign,tip) in enumerate(zip((1,-1,-1),tips)):
                points=np.zeros(6)
                gap=mj.mj_geomDistance(m,start,geom,tip,.3,points)
                local=R.T@(points[:3]-start.geom_xpos[geom])
                if dressing:
                    errs.extend([3*(gap+.0003),.12*local[0],.12*local[1],local[2]-sign*m.geom_size[geom,2]])
                else:
                    axial=-.016 if index==2 else (.010 if len(tips)==3 and index==1 else 0.)
                    errs.extend([3*(gap+.0003),.15*local[1],.15*(local[2]-axial),local[0]-sign*m.geom_size[geom,0]])
            errs.extend(min(0,mj.mj_geomDistance(m,start,g,h,.01,None)+.0004) for g in other for h in obj_geoms)
            return np.r_[errs,.0008*(params[:-3]-seed_q[finger_ids]),.01*params[-3:]]
        bounds=m.jnt_range[actuators[finger_ids]].T
        rng=np.random.default_rng(27)
        fits=[]
        for noise in (0.,.025,.08,.15):
            seed_angles=np.clip(seed_q[finger_ids]+rng.normal(0,noise,len(finger_ids)),*bounds)
            fits.append(least_squares(fit_face,np.r_[seed_angles,np.zeros(3)],
                        bounds=(np.r_[bounds[0],[-.06]*3],np.r_[bounds[1],[.06]*3]),max_nfev=140))
        fit=min(fits,key=lambda f:f.cost)
        fit_face(fit.x)
        shift_seed=jpos[:3]-initial[:3]
        grasp_fit=dict(cost=fit.cost,gaps_mm=[1000*mj.mj_geomDistance(m,start,geom,tip,.3,None) for tip in tips],
                       maximum_overlap_mm=max([0.]+[-1000*c.dist for c in start.contact]))
        if max(grasp_fit['gaps_mm'])>0 or grasp_fit['maximum_overlap_mm']>1.5:
            return [dict(controller='face pose screen',passed=False,longest_opposed_s=0.,grasp_fit=grasp_fit)]
        if hanging_reel and not dressing:
            m.opt.gravity[:]=-9.81*R[:,2]
            mj.mj_forward(m,start)
    if center_grasp:
        sites=[]
        for digit in ('thumb','index_finger'):
            opposing=[]
            for c in start.contact:
                if not obj_geoms.intersection(c.geom): continue
                other=next(g for g in c.geom if g not in obj_geoms)
                if m.body(m.geom_bodyid[other]).name.startswith(prefix+digit+'_'):
                    opposing.append(c.pos.copy())
            sites.append(np.mean(opposing,axis=0))
        if dressing:
            # Slide within the grasp plane, keeping the two occupied faces parallel.
            delta=np.mean(sites,axis=0)-start.xipos[item_id]
            axes=start.xmat[item_id].reshape(3,3)
            pinch=np.array(sites[0])-sites[1]
            face_axis=axes[:,np.argmax(np.abs(axes.T@pinch))]
            delta-=face_axis*(delta@face_axis)
        else:
            # Reach deeper along the shaft, bounded by the existing drum geometry.
            axis=start.xmat[item_id].reshape(3,3)[:,2]
            delta=.016*axis
        initial_pose=start.joint(obj+'_free').qpos.copy()
        for fraction in np.linspace(1,0,26):
            start.joint(obj+'_free').qpos[:3]=initial_pose[:3]+fraction*delta
            mj.mj_forward(m,start)
            object_contacts=[c for c in start.contact if obj_geoms.intersection(c.geom)]
            bodies=[m.body(m.geom_bodyid[next(g for g in c.geom if g not in obj_geoms)]).name for c in object_contacts]
            if (all(any(name.startswith(prefix+k+'_') for name in bodies) for k in ('thumb','index_finger'))
                    and min(c.dist for c in object_contacts)>=-.0015):
                shift_seed=fraction*delta
                break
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
    active_digits=('thumb_','index_finger_','middle_finger_') if tripod and not dressing else ('thumb_','index_finger_')
    digits=[i for i,j in enumerate(actuators) if any(k in m.joint(j).name for k in active_digits)]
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
    schedule=((150,.30),(350,.20),(650,.13),(1100,.09),(1900,.05),(2500,.025))
    if bank is not None:
        tuned=np.array(next(row['fitted_reference'] for row in bank[kind] if row['controller']=='rollout fit'))
        schedule=((2500,.07),(2500,.035),(2500,.018)) if refine else ()
        if refine and orbit: schedule=((3000,.09),(4500,.05),(6000,.03),(6000,.015))
        if refine:
            digits=[i for i,j in enumerate(actuators) if any(k in m.joint(j).name for k in ('thumb_','index_finger_','middle_finger_'))]
    for horizon,spread in schedule:
        u=np.clip((np.arange(horizon)*m.opt.timestep-.35)/1.5,0,1)
        xyz=.001*travel_mm*(u*u*(3-2*u))[:,None]*direction
        mocap_xyz=start.mocap_pos[0]+xyz
        mocap_quat=start.mocap_quat[0]
        object_quat=start.xquat[item_id]
        if orbit:
            axis=orig.geom('manikin_forearm').xmat.reshape(3,3)[:,2]
            radial=np.array([0.,0.,1.])-axis*axis[2]
            radial*=.075/np.linalg.norm(radial)
            u=np.clip((np.arange(horizon)*m.opt.timestep-.35)/5.,0,1)
            turns=Rotation.from_rotvec((2*np.pi*u*u*(3-2*u))[:,None]*axis)
            xyz=turns.apply(radial)-radial
            mocap_xyz=start.mocap_pos[0]+xyz
            if orbit!='fixed':
                mocap_xyz=center+xyz+turns.apply(start.mocap_pos[0]-center)
                mocap_quat=np.roll((turns*Rotation.from_quat(np.roll(start.mocap_quat[0],-1))).as_quat(),1,axis=1)
                object_quat=np.roll((turns*Rotation.from_quat(np.roll(start.xquat[item_id],-1))).as_quat(),1,axis=1)
        for generation in range(12):
            population=np.tile(tuned,(32,1))
            population[1:,digits]+=rng.normal(0,spread,(31,len(digits)))
            population=np.clip(population,*m.actuator_ctrlrange.T)
            controls=np.empty((32,horizon,m.nu+7))
            controls[:,:,:m.nu]=population[:,None,:]
            controls[:,:,m.nu:m.nu+3]=mocap_xyz
            controls[:,:,m.nu+3:]=mocap_quat
            states,sensed=rollout.rollout(m,workers,state,controls,control_spec=control_spec,persistent_pool=True)
            dist=np.linalg.norm(states[:,:,adr:adr+3]-center-xyz,axis=2)
            quat_dist=1-np.abs(np.sum(states[:,:,adr+3:adr+7]*object_quat,axis=2))
            load=np.minimum(sensed[:,:,:3].sum(axis=2),sensed[:,:,3:6].sum(axis=2))
            if pair_feedback:
                net=sensed[:,:,6:].reshape(32,horizon,2,3,3).sum(axis=3)
                load=np.linalg.norm(net,axis=-1).min(axis=-1)
            valid=(dist<.0045)&(quat_dist<.007)&(load>.05)
            cost=(np.mean(np.minimum(dist,.05)+.2*np.minimum(quat_dist,.1),axis=1)
                  -.07*np.mean(valid,axis=1)-.12*np.mean(np.logical_and.accumulate(valid[:,5:],axis=1),axis=1))
            tuned=population[np.argmin(cost)].copy()
    methods_to_test=(-1.,-2.) if bank is not None else (.4,1.,2.,3.,5.,0.,-1.,-2.,-3.)
    for goal in methods_to_test:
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
        first_loss=None
        best_interval=None
        duration=6. if orbit else 2.5
        while d.time<duration:
            u=np.clip((d.time-.35)/1.5,0,1)
            shift=.001*travel_mm*u*u*(3-2*u)*direction
            d.mocap_pos[0]=t0+shift
            desired=center+shift
            target_quat=start.xquat[item_id]
            if orbit:
                axis=orig.geom('manikin_forearm').xmat.reshape(3,3)[:,2]
                radial=np.array([0.,0.,1.])-axis*axis[2]
                radial*=.075/np.linalg.norm(radial)
                u=np.clip((d.time-.35)/5.,0.,1.)
                turn=Rotation.from_rotvec(axis*(2*np.pi*u*u*(3-2*u)))
                desired=center+turn.apply(radial)-radial
                d.mocap_pos[0]=desired+(t0-center if orbit=='fixed' else turn.apply(t0-center))
                if orbit!='fixed':
                    d.mocap_quat[0]=np.roll((turn*Rotation.from_quat(np.roll(start.mocap_quat[0],-1))).as_quat(),1)
                    target_quat=np.roll((turn*Rotation.from_quat(np.roll(start.xquat[item_id],-1))).as_quat(),1)
            tau=d.qfrc_bias[v].copy()
            for b,local,offset,normal in contacts:
                p=d.xpos[b]+d.xmat[b].reshape(3,3)@local
                jac=np.zeros((3,m.nv))
                mj.mj_jac(m,d,jac,None,p,b)
                force=-goal*normal-.5*m.body_mass[item_id]*m.opt.gravity+75*(desired+offset-p)
                tau+=jac[:,v].T@force
            ctrl=start.qpos[q]+tau/m.actuator_gainprm[:,0]
            if goal==-3 and step%5==0:
                blocks=[]
                torques=[]
                owners=[]
                for c in d.contact:
                    if not obj_geoms.intersection(c.geom): continue
                    other=next(g for g in c.geom if g not in obj_geoms)
                    body=m.geom_bodyid[other]
                    if not m.body(body).name.startswith(prefix): continue
                    normal=c.frame[:3]*(1 if c.geom[1] in obj_geoms else -1)
                    owner=m.body(body).name
                    axes=c.frame.reshape(3,3)[1:]
                    jac=np.zeros((3,m.nv))
                    mj.mj_jac(m,d,jac,None,c.pos,body)
                    for sign,axis in ((1,axes[0]),(-1,axes[0]),(1,axes[1]),(-1,axes[1])):
                        f=normal+sign*.7*axis
                        blocks.append(np.r_[f,np.cross(c.pos-d.xpos[item_id],f)/.03])
                        torques.append(jac[:,v].T@f)
                        owners.append(owner)
                online=tuned.copy()
                if blocks:
                    fingertip=np.array([[float(name.startswith(prefix+digit+'_')) for name in owners]
                                        for digit in ('thumb','index_finger')])
                    jacp=np.zeros((3,m.nv))
                    jacr=np.zeros_like(jacp)
                    mj.mj_jacBody(m,d,jacp,jacr,item_id)
                    err_rot=np.cross(d.xmat[item_id].reshape(3,3).T,start.xmat[item_id].reshape(3,3).T).sum(axis=0)/2
                    target_force=m.body_mass[item_id]*(-m.opt.gravity+450*(desired-d.xpos[item_id])-28*jacp@d.qvel)
                    target_moment=.03*err_rot-.002*jacr@d.qvel
                    A=np.vstack((np.array(blocks).T,.18*fingertip,.025*np.eye(len(blocks))))
                    target=np.r_[target_force,target_moment/.03,.18*np.full(2,2.),np.zeros(len(blocks))]
                    sol=lsq_linear(A,target,bounds=(0,3.),method='bvls',max_iter=60)
                    effort=np.array(torques).T@sol.x+d.qfrc_bias[v]
                    online=d.qpos[q]+effort/m.actuator_gainprm[:,0]+.20*(tuned-d.qpos[q])
            if goal==-2 and step%25==0:
                h=220 if pair_feedback else 120
                u_pred=np.clip((d.time+np.arange(h)*m.opt.timestep-.35)/1.5,0,1)
                shift_pred=.001*travel_mm*(u_pred*u_pred*(3-2*u_pred))[:,None]*direction
                mj.mj_getState(m,d,state,state_spec)
                pop=np.tile(online,(30,1))
                pop[1]=tuned
                pop[2:,digits]+=forecast_rng.normal(0,1,(28,len(digits)))*np.linspace(.025,.25,28)[:,None]
                pop=np.clip(pop,*m.actuator_ctrlrange.T)
                us=np.empty((len(pop),h,m.nu+7))
                us[:,:,:m.nu]=pop[:,None,:]
                us[:,:,m.nu:m.nu+3]=t0+shift_pred
                us[:,:,m.nu+3:]=d.mocap_quat[0]
                predicted_quats=np.broadcast_to(start.xquat[item_id],(h,4))
                if orbit:
                    uu=np.clip((d.time+np.arange(h)*m.opt.timestep-.35)/5.,0.,1.)
                    turns=Rotation.from_rotvec((2*np.pi*uu*uu*(3-2*uu))[:,None]*axis)
                    shift_pred=turns.apply(radial)-radial
                    us[:,:,m.nu:m.nu+3]=center+shift_pred+(t0-center if orbit=='fixed' else turns.apply(t0-center))
                    if orbit!='fixed':
                        us[:,:,m.nu+3:]=np.roll((turns*Rotation.from_quat(np.roll(start.mocap_quat[0],-1))).as_quat(),1,axis=1)
                        predicted_quats=np.roll((turns*Rotation.from_quat(np.roll(start.xquat[item_id],-1))).as_quat(),1,axis=1)
                xs,ss=rollout.rollout(m,workers,state,us,control_spec=control_spec,persistent_pool=True)
                dist=np.linalg.norm(xs[:,:,adr:adr+3]-center-shift_pred,axis=2)
                angle=2*np.arccos(np.clip(np.abs(np.sum(xs[:,:,adr+3:adr+7]*predicted_quats,axis=2)),0,1))
                loads=np.minimum(ss[:,:,:3].sum(axis=2),ss[:,:,3:].sum(axis=2))
                if pair_feedback:
                    net=ss[:,:,6:].reshape(len(pop),h,2,3,3).sum(axis=3)
                    magnitudes=np.linalg.norm(net,axis=-1)
                    loads=magnitudes.min(axis=-1)
                cost=np.mean(dist/.005+angle/.26+2*np.maximum(0,.10-loads)/.10,axis=1)
                if pair_feedback:
                    dot=np.sum(net[:,:,0]*net[:,:,1],axis=-1)/np.maximum(1.e-9,np.prod(magnitudes,axis=-1))
                    cost+=np.mean(2*np.maximum(0,dot+.4),axis=1)+.5*dist[:,-1]/.005
                online=pop[np.argmin(cost)].copy()
            d.ctrl[:]=np.clip(online if goal<=-2 else (tuned if goal<0 else (ctrl if goal else balanced)),*m.actuator_ctrlrange.T)
            step+=1
            mj.mj_step(m,d)
            drift=1000*np.linalg.norm(d.xpos[item_id]-desired)
            angle=np.degrees(2*np.arccos(np.clip(abs(d.xquat[item_id]@target_quat),0,1)))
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
            if streak>longest:
                longest=streak
                best_interval=[d.time-streak,d.time]
            if not good and first_loss is None:
                first_loss=dict(time_s=d.time,thumb_n=loads[0],index_n=loads[1],drift_mm=drift,
                                rotation_deg=angle,normal_dot=float(normals[0]@normals[1]/max(1.e-15,np.prod(np.linalg.norm(normals,axis=1)))))
            last=d.time
            if drift>25 or any(d.warning.number): break
        methods={-3.:'contact wrench feedback',-2.:'receding horizon',-1.:'rollout fit',0.:'inverse equilibrium'}
        rows.append(dict(force_goal_n=goal if goal>0 else None,controller=methods.get(goal,'Cartesian pinch'),
                         initial_object_shift_mm=(1000*shift_seed).tolist(),
                         initial_object_quat=start.xquat[item_id].tolist(),
                         initial_hand_q_rad={m.joint(j).name:float(start.qpos[m.jnt_qposadr[j]]) for j in actuators},
                         grasp_fit=grasp_fit,
                         first_failed_sample=first_loss,best_interval_s=best_interval,
                         fitted_reference=tuned.tolist() if goal<0 else None,
                         equilibrium_residual=err if not goal else None,end_s=d.time,max_drift_mm=worst,max_angle_deg=worst_angle,
                         longest_opposed_s=longest,passed=bool(longest>=duration-.01 and not any(d.warning.number))))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gravity-axis',type=int,choices=(-3,-2,-1,1,2,3))
    parser.add_argument('--center-grasp',action='store_true')
    parser.add_argument('--travel-mm',type=float,default=75.)
    parser.add_argument('--face-pinch',action='store_true')
    parser.add_argument('--dynamic-wrist',action='store_true')
    parser.add_argument('--bank',type=Path)
    parser.add_argument('--refine',action='store_true')
    parser.add_argument('--collar-mm',type=float,choices=(8.,12.,18.))
    parser.add_argument('--hanging-reel',action='store_true',help='Screen a reoriented wrist with gravity along the reel axis')
    parser.add_argument('--flat-handle',action='store_true',help='Use a mass-matched 16 x 36 mm flat prototype spindle grip')
    parser.add_argument('--pair-feedback',action='store_true',help='Score forecast forces on the object and each finger directly')
    parser.add_argument('--tripod',action='store_true',help='Stage and actuate a third fingertip on the spindle for torsional support')
    parser.add_argument('--orbit',choices=('rotate','fixed'),nargs='?',const='rotate',help='Held-out 75 mm radius orbit with rotating or fixed wrist attitude')
    args=parser.parse_args()
    axis=args.gravity_axis
    bank=json.loads(args.bank.read_text()) if args.bank else None
    if args.orbit and (not args.bank or not args.dynamic_wrist):
        parser.error("The orbit check requires a reference bank and dynamic wrist")
    results={name:bench(name,axis,args.center_grasp,args.travel_mm,args.face_pinch,args.dynamic_wrist,bank,args.refine,args.collar_mm,args.hanging_reel,args.flat_handle,args.orbit,args.pair_feedback,args.tripod) for name in ('dressing','reel')}
    results['scope']=f'Separate free objects, prescribed wrist translation {args.travel_mm:g} mm with 1.5 s smooth motion. No other hand, tray, or attachment.'
    results['gravity_axis_in_wrist_frame']=axis
    suffix='' if axis is None else f'_gravity{axis}'
    if args.center_grasp: suffix+='_center'
    if args.travel_mm!=75.: suffix+=f'_travel{args.travel_mm:g}'
    if args.face_pinch: suffix+='_face'
    if args.dynamic_wrist: suffix+='_dynamic'
    results['dynamic_wrist']=args.dynamic_wrist
    if args.bank:
        results['reference_bank']=args.bank.name
        suffix+='_refined' if args.refine else '_transfer'
    if args.collar_mm is not None:
        suffix+=f'_collar{args.collar_mm:g}'
        results['prototype_collar_height_above_handle_midpoint_mm']=args.collar_mm
    if args.hanging_reel:
        suffix+='_hanging'
        results['gravity_aligned_to_reel_axis']=True
    if args.flat_handle:
        suffix+='_flat'
        results['prototype_handle_full_size_mm']=[16,36,80]
    if args.orbit:
        suffix+='_orbit' if args.orbit=='rotate' else '_orbit_fixed'
        evidence='Calibrated on this orbit' if args.refine else 'Frozen reference tested on this orbit'
        results['scope']=f'{evidence}. Free object, circular translation of radius 75 mm in 5 s, 6 s total; wrist attitude mode {args.orbit}. No forearm or bandage strip.'
    if args.pair_feedback: suffix+='_pair'
    if args.tripod: suffix+='_tripod'
    (OUT/f'moving_wrist_opposed_grip{suffix}.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results))
