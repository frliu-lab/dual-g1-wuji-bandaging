"""Reduced-order contact dynamics. SI units. No reel pose servo or grasp equality."""
from bare import *
from nipcloth import Fabric
import time
def cross(a,b):
    return np.stack((a[...,1]*b[...,2]-a[...,2]*b[...,1],a[...,2]*b[...,0]-a[...,0]*b[...,2],a[...,0]*b[...,1]-a[...,1]*b[...,0]),axis=-1)
def dot(a,b):return (a*b).sum(-1)
def unit(a):return a/np.maximum(1.e-10,np.linalg.norm(a,axis=-1,keepdims=True))
def get_ik(qs):
    jacobs=[]
    for k,q in enumerate(qs):
        pose(q,reels[k])
        x=tips()
        J=np.vstack([pointjac(b,pad) for b,pad in zip(bodies.flat,x.reshape(6,3))])
        jacobs.append(J.T@np.linalg.inv(J@J.T+np.eye(18)*.000003**2))
    return np.array(jacobs)
def ease(grid):
    # Smooth start and stop of the robot over 160 ms. Video timestamps are unchanged.
    edge=4.
    for reverse in (False,True):
        x=(199-grid if reverse else grid)/edge
        f=edge*x**3*(6-8*x+3*x*x)
        grid=np.where(x<1,199-f if reverse else f,grid)
    return grid
from manual_plan import *
# No jig or stand in the dynamics. Former rails excluded, tabletop handled analytically.
for tag in ('rail-1','rail1'):
    g=m.geom(tag).id
    m.geom_contype[g]=m.geom_conaffinity[g]=0
from nipcloth import Fabric,lib,ct
pre=5.6
puttime=16.4
from dynamic_path import work as prev,old,tp,lift_time
import touchshear,finger_dynamics
from touchshear import Cutter
from wbc_drive import WholeDrive as Drive
seat_folder=out/'servo'
work=out/'feed'
work.mkdir(exist_ok=True)
def unload_time(t,delay=.18):
    if delay==0:return t
    # Decelerate, settle on the table, then open the fingers gradually.
    u=np.array([18.06,18.19,18.255,18.30,18.30+delay,18.46+delay,18.88,19.18])
    w=np.array([18.06,18.19,18.249,18.271,18.278,18.45,18.84,19.18])
    f=PchipInterpolator(u,w)
    # Match the derivative and curvature to the unwarped clock at both ends.
    w=smooth5((t-u[0])/.105)*smooth5((u[-1]-t)/.150)
    return t+w*(f(t)-t)
def trajectory(t,file='seat_best',delay=.18):
    original=t
    t=unload_time(t,delay)
    path=np.load(seat_folder/(file+'.npz'))
    ans=CubicSpline(np.arange(66),path['reach'][:,:29])(np.clip((t-8)*25,0,65))
    go=t>10.6
    ans[go]=CubicSpline(np.arange(217),path['q'][:,:29])(np.clip((t[go]-lift_time)*25+24,0,216))
    if delay>0:
        # Dwell at touchdown, then separate along the three local contact normals.
        ix=(original>18.295)&(original<18.74)
        ref0=CubicSpline(np.arange(217),path['q'][:,:29])((18.27-lift_time)*25+24)
        pose0=ref[-1].copy();pose0[:29]=ref0
        physical(pose0,reels[-1]+shift,axis)
        sig=np.array([1.,-1.,-1.])
        J=np.vstack([pointjac(b,p-s*.0095*tp.B0[:,0])[:,:20] for b,p,s in zip(bodies[0],tips()[0],sig)])
        D=np.linalg.lstsq(J,(sig[:,None]*tp.B0[:,0]).ravel(),rcond=None)[0]
        u=original[ix]
        opening=(u-18.38091)/.23
        dx=.0023*smooth5(opening)
        w=smooth5((u-18.295)/.06)*smooth5((18.74-u)/.16)
        # Compensate the small transverse roll of each pad on opening.
        offset=np.array([[0.,-9.5,2.5],[0.,31.,-54.2],[0.,35.6,-88.]])*1e-6
        unload=np.linalg.lstsq(J,(offset@tp.B0.T).ravel(),rcond=None)[0]
        new=ref0[:20]+dx[:,None]*D+smooth5((.01+.20*opening)/.09)[:,None]*unload
        ans[ix,:20]+=w[:,None]*(new-ans[ix,:20])
    return ans
def snip(C,R,a,web,swept):
    w=(web[55:57]-C)@R
    v=w[1]-w[0]
    f=-w[0,:,2]/np.where(abs(v[:,2])>1.e-9,v[:,2],1e-9)
    inter=w[0]+v*f[:,None]
    moving=inter[:,1]*np.tan(a)
    crossed=(f>=0)&(f<=1)&(inter[:,1]>.007)&(inter[:,1]<.170)&(inter[:,0]>=0)&(inter[:,0]>=moving)
    while swept<11 and crossed[int(swept)]:swept+=1
    return swept

a0=np.arange(12)*2*np.pi/12
def makeplan(times,qs,grid,path='seat_best'):
    pick=np.load(old/'left.npz')
    q0=pick['changed']
    nom=CubicSpline(T,qs)(grid)
    targets=CubicSpline(T,reels)(grid)
    a=times<0
    nom[a]=CubicSpline(np.arange(-50,1)/25,q0)(np.maximum(times[a],-2.))
    targets[a]=np.array([lead(max(t,-2.)) for t in times[a]])
    a=times<-2.
    g=np.clip(times[a]*25+135,0,85)
    nom[a]=CubicSpline(np.arange(86),pick['pickup'])(g)
    targets[a]=CubicSpline(np.arange(86),pick['x0'][:,:3])(g)
    a=times>8.
    nom[a]=CubicSpline(np.arange(26),pick['bridge'])(np.clip((times[a]-8)*25,0,25))
    targets[a]+=smooth5(times[a]-8)[:,None]*shift
    a=times>=puttime
    g=np.clip((times[a]-puttime)*25,0,85)
    nom[a]=CubicSpline(np.arange(86),pick['put'])(g)
    targets[a]=CubicSpline(np.arange(86),pick['x1'][:,:3])(g)
    nom[:,-4]+=.031*smooth5((times+2.26)/.42)*smooth5((.45-times)/.55)
    nom[:,-4]+=.024*smooth5((times-7.7)/.56)*smooth5((puttime+1.85-times)/.47)
    nom[:,-4]+=.014*np.exp(-((times-18.66)/.16)**2)
    nom[:,-4]+=.018*smooth5((times-19.12)/.37)
    a=times>8.
    if a.any():nom[a,:29]=trajectory(times[a],path)
    nom[:,24]-=.036*np.exp(-((times-10.94)/.135)**2)
    nom[:,25]-=.129*(np.exp(-((times-11.56)/.54)**4)+np.exp(-((times-18.27)/.54)**4))
    a=times>=19.24
    if a.any():
        pressing=np.load(prev/'press.npz')['q']
        nom[a,:29]=CubicSpline(np.arange(len(pressing)),pressing[:,:29])(np.clip((times[a]-19.24)*25,0,len(pressing)-1))

    # Blend spline joins with a short C2 transition to avoid discontinuous
    # wrist accelerations being transmitted to the driven phalanges.
    from scipy.ndimage import gaussian_filter1d
    dt=times[1]-times[0]
    for t0 in (-5.4,-2.,0.,8.,9.,10.6,puttime,puttime+3.4,19.24,24.04):
        ii=np.flatnonzero(abs(times-t0)<.085)
        if len(ii)<2:continue
        w=smooth5((.078-abs(times[ii]-t0))/.044)
        sm=gaussian_filter1d(nom[ii],.008/dt,axis=0,mode="nearest")
        nom[ii]+=w[:,None]*(sm-nom[ii])
    return nom,targets
def ikpath(nom):
    mat=[]
    for q in nom:
        d.qpos[qidx]=q
        mj.mj_fwdPosition(m,d)
        J=np.vstack([pointjac(b,pad) for b,pad in zip(bodies.flat,tips().reshape(6,3))])
        mat.append(J.T@np.linalg.inv(J@J.T+np.eye(18)*.000003**2))
    return np.array(mat)
def simulate(dt=.0005,save='base',end=26.4,inspect=True,probe=0.,head=380.,mass=.025,mu=1.17,brake=.25,finish=.26,boost=.18,
             split=1.6,stiffness=1.5,adhesion=85,bend=.15,inertia=.52,extra=.70,hem=60.,tab=1.,twist=75.,soft_k=26.,axfit=1.,feed=0.,receive=0.,bias=0.,blend=.0,strict=True,feedback=True,gain=1,do_press=True,mesh=1.,toolmass=.038,toolmu=.78,disturb=0.,resistance=.45,path='seat_best',shape='pick7_ref',density=7.,padding=.00045,guard=0.,unilateral=0.,grip_shear=1.,catch=0.,trim_force=0.,compensate=0.,steer=0.,tracking=0.,tilt=0.,decay=1.70,exit_angle=0.,return_angle=0.,second_start=1.89,peel=0.,share=0.,relax=0.,tctrl=0.,activation=0.,nip=0.,flap=0.,free_margin=.00085,mid_k=0.,mid_pad=.002,dist_k=0.,dist_pad=.002,balance=0.,thumb=0.,tp_l=.002,thumb_r=0.,tp_r=.002,edge_k=0.,edge_pad=.002,across=1.,diagonal=1.,along=1.,toe=.18,buckle=1.,zone=.018,pinky=.0017,vratio=1.,base_k=5.,gesture='',extra_q='',fit='',refine=0,mc_right=0.,end_gap=.000001,unload=0.,metacarpal=0.,landing=0.,transport=0,approach_predict_ms=0.,cushion_speed=0.,cushion_lead_ms=0.,index_yield=0.,pad_servo='',level_feedback=False,**params):
    d.qpos[:]=m.qpos0
    d.qvel[:]=0
    plan=mj.MjData(m)
    qs=np.load(folder/'curl.npz')['q']
    n=int(round((end+pre)/dt))
    warm=int(round(.12/dt))
    times=np.arange(-warm,n+1)*dt-pre
    grid=ease(np.clip(times,0,7.96)*25)
    nom,targets=makeplan(times,qs,grid,path)
    params_path=shape+'_ref' if shape in ('cup5','cup7') else shape
    fitted=np.load(out/'dex'/(params_path+'.npz'))
    nom+=CubicSpline(fitted['t'],fitted['dq'],bc_type='clamped')(np.clip(times+pre,0.,32.))
    for delta in [gesture,extra_q,*fit.split('+')]:
        if delta:
            suffix='_ref.npz' if delta in ('cover','cover2','cover3') else '.npz'
            if save and save+'.npz'==delta+suffix:
                raise ValueError('Choose a name distinct from the reference file')
            v=np.load(work/(delta+suffix))
            nom+=CubicSpline(v['t'],v['dq'],bc_type='clamped')(np.clip(times+pre,0.,32.))
    if not do_press:nom[times>=19.24,:29]=nom[np.searchsorted(times,19.24)-1,:29]
    from winding_support import TransferSupport
    dense_pads=params.pop('dense_pads',False)
    winding_review=params.pop('winding_review',None)
    pickup_review=params.pop('pickup_review',None)
    unload_review=params.pop('unload_review',None)
    support_loop=TransferSupport(params)
    if pad_servo:
        from relay_servo import receive as pad_receive, parse as pad_parse
        pad_params=pad_parse(pad_servo)
    if support_loop.wrist_space or support_loop.ease_place or support_loop.ease_donor or support_loop.ease_first or support_loop.thumb_margin or support_loop.palm_bias or support_loop.pregrasp_ms or support_loop.reach_ms:
        from velvet_place import ease_plan
        def left_tripod(q, jacobian):
            d.qpos[qidx]=q
            mj.mj_fwdPosition(m,d)
            pads=tips()[1]
            if not jacobian:return pads
            return pads,np.vstack([pointjac(b,p)[:,29:49] for b,p in zip(bodies[1],pads)])
        ease_plan(nom,times+pre,dt,support_loop.ease_place,left_tripod)
        for c,w in ((6.46,support_loop.ease_first),(10.46,support_loop.ease_donor)):
            ease_plan(nom,times+pre,dt,w,left_tripod,center=c,radius=.23)
        if support_loop.thumb_margin:
            from settle_plan import prepare
            prepare(nom,times+pre,left_tripod,support_loop)
        if support_loop.palm_bias or support_loop.pregrasp_ms or support_loop.reach_ms:
            from reserve_plan import prepare as reserve_space
            reserve_space(nom,times+pre,dt,left_tripod,support_loop)
        if support_loop.wrist_space:
            from reed_clearance import prepare as wrist_plan
            def normal_gradient():
                ends=np.zeros(6)
                w=m.geom('left_wrist_pitch_link').id
                dist=mj.mj_geomDistance(m,d,m.geom('torso_link').id,w,.05,ends)
                if not 1.e-9<abs(dist)<.05:
                    raise ValueError('wrist normal unavailable')
                return (ends[3:]-ends[:3])/dist@pointjac(m.geom_bodyid[w],ends[3:])[:,29:49]
            wrist_plan(nom,times+pre,dt,support_loop,left_tripod,normal_gradient)
    if support_loop.ease_finish or support_loop.ease_receiver or support_loop.ease_tool:
        # Round the right-hand closing and reopening around the final press.
        # Keep all three planned pad centres and the press clock unchanged.
        from velvet_place import ease_plan
        def right_tripod(q,jacobian):
            d.qpos[qidx]=q
            mj.mj_fwdPosition(m,d)
            pads=tips()[0]
            if not jacobian:return pads
            return pads,np.vstack([pointjac(b,p)[:,:29] for b,p in zip(bodies[0],pads)])
        for center_time,radius in [(26.5,.34),(28.18,.24)]:
            ease_plan(nom,times+pre,dt,support_loop.ease_finish,right_tripod,
                      center=center_time,start=0,radius=radius,joints=29)
        for c,w in ((10.51,support_loop.ease_receiver),(17.12,support_loop.ease_tool)):
            ease_plan(nom,times+pre,dt,w,right_tripod,center=c,start=0,radius=.26,joints=29)
    support_loop.clear_tail(nom,times+pre)
    rotation=None
    if support_loop.thumb_turn:
        from feather_thumb import PadRotation,turn
        rotation=PadRotation(m,qidx,padids[1,0])
    slip_log=[]
    release_trace=[]
    dense_web=[]
    dense_rows=[]
    drive=Drive(dt,nom,**params,**{k:support_loop.opts[k] for k in support_loop.servo_options})
    drive.touch_ms=support_loop.touch_ms
    drive.seat_tau_ms=support_loop.seat_tau_ms
    drive.seat_fade=support_loop.seat_fade
    drive.carry_blend=support_loop.carry_blend
    drive.seat_blend=support_loop.seat_blend
    if support_loop.body_sway or support_loop.body_reach or support_loop.body_wrap or support_loop.body_finish or support_loop.body_flow:
        if support_loop.body_follow:
            from birch_posture import prepare
        elif support_loop.body_bridge:
            from willow_posture import prepare
        elif support_loop.body_flow:
            from cedar_posture import prepare
        else:
            from maple_posture import prepare
        prepare(drive,m,support_loop,qidx[finger_dynamics.ai])
    drive.rate_damping=support_loop.rate_damping
    skip=round(.04/dt)
    ik=ikpath(nom[warm::skip])
    d.mocap_pos[2]=np.array([0.,0.,-1.])
    X=home.copy()
    V=np.zeros(3)
    A=upZ.copy();W=np.zeros(3)
    ground=np.zeros((12,3))
    stand=0.
    cutter=None;previous=None;opening=.205;dynamics=[];trace=[]
    carry=[];blade=0.;cut_time=-1.;start_cut=-1.;logkey=[];rack=[]
    seat_history=[]
    seat_start,seat_stop=(warm+round(t/dt) for t in (23.90,24.60))
    holdmin=100.; lost=0
    rotor=np.zeros(2);spin=0.;paid=0.
    side=np.repeat([-1.,1.],3)
    ax=.038*side
    prevP=None;prevM=None
    shear=np.zeros((6,2))
    cmd=np.zeros(6)
    sense=np.zeros(6)
    Q=np.zeros(58); Q1=Q.copy()
    grip=np.zeros(2)
    req=np.zeros((2,len(grid)))
    for i in range(2):
        gap=np.min([np.maximum(a-grid,grid-b) for a,b in windows[i]],axis=0)
        req[i]=np.clip(-gap/2.1,0,1)
    req[1,grid<5]=1.
    req[1,grid>194]=1.
    req[1]*=np.clip((times+4.16)/.16,0,1)*(1-np.clip((times-puttime-2.08)/.16,0,1))
    kval=6200.*stiffness
    load=np.tile([5.67,3.,3.],2)
    Jt=mass*(.125**2/12+.027**2/4)
    Jroll=mass*.027**2*inertia
    origin=phase[0]-np.arccos(.074/radius_track[0])
    free0=np.sqrt(radius_track[0]**2-.074**2)
    from nipcloth import Fabric,lib,ct,basis
    from scipy.spatial.transform import Rotation
    lib.density(ct.c_double(density),ct.c_double(padding),ct.c_double(guard))
    lib.reinforcement(thumb,tp_l,thumb_r,tp_r,edge_k,edge_pad)
    lib.activation(activation)
    lib.nip(nip)
    lib.cylinder(unilateral)
    lib.transport(transport)
    lib.flap(flap,free_margin)
    lib.support(mid_k,mid_pad,dist_k,dist_pad)
    lib.weave(across,diagonal,along,toe,buckle)
    lib.blend(zone,pinky,vratio,base_k)
    lib.edge_gap(ct.c_double(end_gap))
    lib.tessellation(int(refine))
    lib.subdivide(ct.c_double(split))

    lib.digits(0,None,None)
    lib.twist_stiffness(ct.c_double(twist))
    lib.tab(ct.c_double(tab))
    lib.hem(ct.c_double(hem))
    lib.compliance(ct.c_double(soft_k))
    if extra:
        gg=np.repeat([g for g in range(m.ngeom) if m.geom_contype[g] and label(g).endswith(('_DP','_MP','_PP','_elastomer'))],2)
        bid=m.geom_bodyid[gg]
        local=m.geom_pos[gg]+Rotation.from_quat(np.roll(m.geom_quat[gg],-1,axis=1)).as_matrix()[:,:,2]*(m.geom_size[gg,2]*np.tile([-.40,.40],len(gg)//2))[:,None]
        radii=np.ascontiguousarray(extra*m.geom_size[gg,:2].mean(1)+.0005)
        if metacarpal:
            # Add a contact quadrature on the radial side of both thumbs.
            ids=np.repeat([m.geom(h+'_thumb_MC').id for h in ('left','right')],5)
            line=Rotation.from_quat(np.roll(m.geom_quat[ids],-1,axis=1)).as_matrix()[:,:,2]
            offsets=np.tile(np.linspace(-.56,.56,5),2)
            local=np.vstack((local,m.geom_pos[ids]+line*(m.geom_size[ids,2]*offsets)[:,None]))
            bid=np.r_[bid,m.geom_bodyid[ids]]
            radii=np.r_[radii,.70*np.repeat([metacarpal,mc_right or metacarpal],5)*m.geom_size[ids,0]+.0005]
        # Resolve the slack side of the cut with denser left finger samples.
        fine=np.repeat([g for g in range(m.ngeom) if m.geom_contype[g] and label(g).startswith('left_') and label(g).endswith(('_DP','_MP','_PP'))],5)
        offsets=np.tile(np.linspace(-.625,.625,5),len(fine)//5)
        basepts=m.geom_pos[fine]+Rotation.from_quat(np.roll(m.geom_quat[fine],-1,axis=1)).as_matrix()[:,:,2]*(m.geom_size[fine,2]*offsets)[:,None]
        bid=np.r_[bid,m.geom_bodyid[fine]]
        local=np.vstack([local,basepts])
        radii=np.r_[radii,mesh*(m.geom_size[fine,:2].mean(1)+.00225)]
        # Refine free-flap contact only once both pieces are mechanically separate.
        loaded_radii=radii.copy()
        loaded_radii[-len(fine):]=0.
        assert len(bid)<=160
        lib.fine(len(fine))
    lib.setbend(ct.c_double(bend))
    strip=None
    lib.fix_head(ct.c_double(head))
    free0=.0105
    pressed=0.;lock=None;pressure=[];elapsed=0.;startpay=0.
    contact=0.;leadN=radial(origin)
    phis=[]
    uncut_projection=[]
    sheets=[];bonds=[];rows=[];diag=[];seam=-1
    prevL=0.
    prevPhase=phase[0]
    logs=[];stable=np.zeros(2)
    # The left thumb metacarpal moves relative to the palm through only
    # these two axes. Preserve every actual integration state for clearance.
    cmc_history=np.empty((len(times)-warm,2))
    fourth_left=[]
    unload_left=[]
    # Both hand-back windows use native states with 20 ms of padding.
    first1,stop1,first3,stop3=[warm+round(t/dt) for t in (6.38,6.62,10.38,10.62)]
    first4,stop4=[warm+round(t/dt) for t in (11.68,12.72)]
    fouls=[];ncheck=0;slip_event=np.zeros(4);max_slip=0.;peak_comp=0.;minhold=100.;min_tension=100.;max_tension=0.;peak_load=0.;weak_at=0.
    if inspect:m.geom_margin[:]=0
    tactile=np.zeros(6)
    # Feed-forward correction fitted to previous contact-induced departures.
    # Columns are nominal time, carrier shift in mm, and axis tilt in mrad.
    if compensate or steer:
        data_ff=np.array([[.79,0,0,0,0,0],[.85,-.26,-.09,.32,5,3],
            [.925,-.95,-.53,2.16,49,14],[1.,-1.35,-1.,3.85,88,26],
            [1.28,-1.5,-1.02,3.66,91,34],[1.63,-.84,-1.,3.52,90,26],
            [1.91,.16,-.99,3.24,85,-4],[2.15,.63,-.75,1.82,54,-16],
            [2.36,.61,-.56,.4,25,-19],[2.59,.42,-.44,.12,18,-14],
            [2.74,.32,-.35,.1,12,-9],[2.96,0,0,0,0,0]])
        plan_ff=CubicSpline(data_ff[:,0],data_ff[:,1:]*.001,bc_type='clamped')(
            np.clip(times,.79,2.96))+CubicSpline(data_ff[:,0],data_ff[:,1:]*.001,bc_type='clamped')(np.clip(times-4.,.79,2.96))
    offset=np.zeros(3);trim=np.zeros(3)
    t_mem=0.;peak_norm=0.;peak_t=-10.;force_stats=[];scl=1.
    for j,(time_s,k,q) in enumerate(zip(times,grid,nom)):
        i=min(int(k),198);frac=k-i
        if j%max(1,round(.002/dt))==0:
            des=req[:,j].copy()
            stable=np.where(sense.reshape(2,3).min(1)>.8,stable+.002,0.)
            for hand in range(2):
                other=1-hand
                if strict and feedback and time_s<7.96 and grip[hand]>.75 and des[hand]<=.75 and stable[other]<.08:
                    raise RuntimeError(f'Abort transfer at {time_s:.4f}, receiver not loaded for 80 ms')
            grip=des
            goal=np.repeat(grip,3)*load*(1+boost*np.clip((time_s-5.75)/.24,0,1)*np.clip((6.41-time_s)/.18,0,1)+finish*support_loop.ramp(time_s)*np.clip((7.95-time_s)/.26,0.,1.))
            # Transfer the squeeze gradually. Keep both tripods engaged.
            demand=float(grip.sum())
            phase_mix=smooth5((time_s+.8)/.5)*smooth5((8.3-time_s)/.45)
            relief=np.clip((t_mem-.54)*tctrl,0.,.21)
            target_share=1.-phase_mix*(relax+share*max(0.,demand-1.)+relief)
            scl+=.002/(.002+.018)*(max(.54,target_share)-scl)
            goal*=scl
            if level_feedback and abs(time_s-17.54)<.0001:
                from relay_servo import level_fraction
                seat_fraction=level_fraction(A[1])
                old_level,old_trim=support_loop.level_deg,support_loop.place_trim
                support_loop.level_deg=old_level+.24*seat_fraction
                support_loop.place_trim=old_trim+.19*seat_fraction
            if level_feedback and abs(time_s-19.)<.0001:
                support_loop.level_deg,support_loop.place_trim=old_level,old_trim
            support_loop.load(time_s,t_mem,goal,stable)
            if (support_loop.arrival_trim or support_loop.late_arrival or support_loop.late_thumb) and 6.283<time_s<6.458:
                gap_mm=release_trace[-round(.002/dt)][3]
                if approach_predict_ms and abs(time_s-6.284)<.0001:
                    from occl_approach import approach_gap
                    gap_mm=approach_gap(release_trace[-round(.006/dt)][3],gap_mm,approach_predict_ms)
                support_loop.approach_clearance(time_s,gap_mm)
                if cushion_speed:
                    from occl_approach import thumb_braking
                    support_loop.soft_touch+=thumb_braking(time_s,cushion_speed,stable[0],cushion_lead_ms)
                if index_yield:
                    from occl_approach import yield_to_roll
                    support_loop.index_open+=yield_to_roll(time_s,support_loop.late_error,index_yield)
                if pad_servo:
                    pad_receive(support_loop,pad_params,time_s,gap_mm,stable[0],sense[4])
            if catch or trim_force:
                # Preserve axial traction when one hand releases and the
                # uncoiling web exerts an off-centre load on the other.
                def support(t):
                    return smooth5((t-.65)/.17)*smooth5((1.61-t)/.41)
                portion=support(time_s)+support(time_s-4.)
                goal[:3]*=1.+catch*portion
                goal[1]+=trim_force*portion
                goal[2]-=trim_force*portion
            # Combine common squeeze with individual pad pressure feedback.
            common=(goal-sense).reshape(2,3).sum(axis=1).repeat(3)*load/12
            err=common.copy()
            # Close the load-sharing loop on each digit during overlap.
            if balance:
                err+=balance*max(0.,demand-1.)*(goal-sense-common)
            if .38<time_s<.85:err[:3]+=blend*(goal[:3]-sense[:3]-common[:3])
            if feedback:
                if support_loop.hold_filter_ms:
                    support_loop.steady_error(time_s,err,stable)
                tactile=np.clip(tactile+.041*gain*err,-.9,.9)*(goal>0)
                command=(goal+tactile+.16*gain*err)*(goal>0)
            else:command=goal
            cmd=np.clip(command,0,8.)/kval
            # Compute a reference offset for the torque servos, without changing their state.
            plan.qpos[qidx]=q
            mj.mj_kinematics(m,plan)
            p=plan.xpos[bodies.ravel()]+np.einsum('ijk,ik->ij',plan.xmat[bodies.ravel()].reshape(-1,3,3),m.geom_pos[padids.ravel()])
            r=p-X
            normal=unit(r-dot(r,A)[:,None]*A)
            if .34<time_s<1.05:
                more=bias*np.clip((time_s-.34)/.14,0,1)*np.clip((1.05-time_s)/.24,0,1)
                cmd[1]+=more;cmd[2]-=more*.48
            if 2.24<time_s<2.81:
                more=feed*np.clip((time_s-2.24)/.13,0,1)*np.clip((2.81-time_s)/.21,0,1)
                cmd[5]+=more;cmd[4]-=more*.45
            if 6.24<time_s<6.90+support_loop.extend_trim:
                more=receive*smooth5((time_s-6.24)/.115)*smooth5((6.90+support_loop.extend_trim-time_s)/(.20+support_loop.extend_trim))
                cmd[5]+=more;cmd[4]-=more*.45
            correction=-cmd[:,None]*normal
            support_loop.guide(correction,A,normal)
            if support_loop.web_lead and 6.095 < time_s < 6.30:
                if abs(time_s-6.096)<.0001:
                    support_loop.lead_in(release_trace[-round(.002/dt)][3])
                if support_loop.lead_fraction:
                    t0=support_loop.web_onset or 6.125
                    tug=.001*(support_loop.web_lead*support_loop.lead_fraction)*smooth5((time_s-t0)/.048)*smooth5((t0+.129-time_s)/.066)
                    correction[:3]+=tug*radial(phi+np.pi/2)
            if support_loop.stretch_guide:
                correction+=support_loop.stretch_guide*radial(phi+np.pi/2)
            if support_loop.draw_m or support_loop.cut_angle:
                support_loop.guide_cut(correction,A,radial(phi+np.pi/2),r[3:])
            if support_loop.seat_m or support_loop.handle_m:
                # Advance only the right tripod along the last measured blade axis.
                support_loop.guide_shear(correction,R[:,0])
            if landing:
                # Lead the final position by the measured settling error.
                # All three pad targets translate together. Neither the
                # roll pose nor the evaluation reference is shifted.
                guide=smooth5((time_s-17.23)/.79)*smooth5((19.12-time_s)/.42)
                correction[3:,1]+=landing*guide
            if unload:
                # Open the releasing left fingers before the lateral withdrawal
                # carries their contact patches across the rim. Preserve the
                # delayed contact gate and do not unload during a transfer.
                def spread(u):
                    return smooth5((u-.815)/.116)*smooth5((1.29-u)/.21)
                if grip[1]<.05 and stable[0]>.08:
                    outward=unload*(spread(time_s)+spread(time_s-4.))
                    correction[4:6]+=outward*normal[4:6]
            if compensate or steer:
                u=plan_ff[j]
                correction[:3]+=compensate*u[:3]+np.cross(steer*np.array([u[3],0.,u[4]]),p[:3]-targets[j])
            if tracking:
                # Low-pass the measured reel translation; translate the carrying
                # tripod together without changing normal load set points.
                def present(t):
                    return smooth5((t-.77)/.10)*smooth5((2.74-t)/.20)
                miss=targets[j]-X
                move=tracking*miss*(present(time_s)+present(time_s-4.))
                move*=min(1.,.004/(np.linalg.norm(move)+1e-10))
                offset+=.002/(.017+.002)*(move-offset)
                correction[:3]+=offset
            if tilt:
                # During the donor's release, use the measured roll tilt to
                # turn the receiving tripod. Only joint torques act on the hand.
                dtake=(time_s-.79)%4.
                active=smooth5(dtake/.18)*smooth5((1.94-dtake)/.37) if .79<=time_s<6.85 else 0.
                theta=np.cross(A,axis)
                want=theta*tilt*active
                want*=min(1.,.082/(1e-10+np.linalg.norm(want)))
                trim+=.002/(.002+.064)*(want-trim)
                correction[:3]+=np.cross(trim,r[:3])
            if time_s<-3.:
                correction[3:]+=np.array([-.00054,.00038,.00019])[:,None]*upZ*axfit*smooth5((time_s+pre+.12)/.075)*np.clip((-3.-time_s)/.9,0,1)
            vindex=max(0.,(j-warm)/skip)
            idx=min(int(vindex),len(ik)-2);f=np.clip(vindex-idx,0,1)
            direction=(1-f)*ik[idx]+f*ik[idx+1]
            Qcmd=direction@correction.ravel()
            if support_loop.spread_wrist:support_loop.distribute(direction,time_s,A,normal,Qcmd)
            support_loop.finger_target(Qcmd)
            if rotation:rotation.project(q,Qcmd,turn(time_s,support_loop.thumb_turn))
        if support_loop.pad_lag_ms and 6.324<time_s<7.32:
            support_loop.ease_pads(time_s,Q1,Qcmd,dt)
        elif support_loop.open_lag_ms:
            support_loop.approach_target(Q1,Qcmd,dt,time_s+pre)
        else:
            Q1+=dt/(.0015+dt)*(Qcmd-Q1)
        Q+=dt/(.0025+dt)*(Q1-Q)
        target=np.clip(q+Q,lo+.00018,hi-.00018)
        target[41]=max(target[41],lo[41]+.00085)
        qact=drive.pose(target)
        P=d.xpos[bodies.ravel()]+np.einsum('ijk,ik->ij',d.xmat[bodies.ravel()].reshape(-1,3,3),m.geom_pos[padids.ravel()])
        vel=np.zeros((6,3)) if prevP is None else (P-prevP)/dt
        prevP=P
        r=P-X
        h=r@A
        radialv=r-h[:,None]*A
        rho=np.linalg.norm(radialv,axis=1)
        N=unit(radialv);U=cross(A,N)
        inside=abs(h)<.059
        penetration=np.where(inside,.0365-rho,0.)
        pnt=h[:,None]*A+.027*N
        velrel=vel-V-cross(W,pnt)-.027*spin*U
        fn=np.where(penetration>0,np.clip(kval*penetration-9.*dot(velrel,N),0,60),0.)

        tang=np.column_stack([velrel@A,dot(velrel,U)])
        if time_s<-1.8 or seam>0:
            # The contact is at the inner pad surface, not the pad centre.
            # Estimate pad rotation from the transporting tripod frame.
            u=unit(P[4]-P[3]);w=unit(np.cross(u,P[5]-P[3]))
            M=np.stack([u,np.cross(w,u),w],axis=1)
            if prevM is not None:
                stepM=M@prevM.T
                wp=(stepM[[2,0,1],[1,2,0]]-stepM[[1,2,0],[2,0,1]])/(2*dt)
                tangv=velrel-cross(wp,N)*.0095
                tang=np.column_stack([tangv@A,dot(tangv,U)])
            prevM=M
        else:prevM=None
        shear+=dt*tang
        ft=4700.*stiffness*shear+5.*tang
        if grip_shear!=1.:
            # Change the tangential compliance of the finger pad, without
            # changing either friction cone or bypassing slip.
            ft[:,0]=4700.*stiffness*grip_shear*shear[:,0]+5.*grip_shear**.5*tang[:,0]
        # Orthotropic Coulomb friction, with sliding along the winding direction.
        friction=np.column_stack((mu*fn,fn*(.65 if time_s<-1.8 or seam>0 else brake/6)))
        factor=np.minimum(1.,friction/np.maximum(abs(ft),1.e-9))
        if 0.<=time_s<7.96:
            # Accumulate relative motion along the axis only, at actual contact.
            # Do not confuse the required payout speed with unwanted pad slip.
            sat=(factor[:,0]<.999)&(fn>.5)
            slip_log.append((np.abs(tang[:,0])*sat*(dt*1000.),sat*dt*1000.))
            # Keep light and sliding contacts even below the 0.5 N load gate.
            # The signed gap is radial to the infinite cylinder, independent
            # of the finite contact model's axial cutoff.
            release_trace.append((grip[1],fn[4],h[4]*1000.,(rho[4]-.0365)*1000.,
                                  tang[4,0]*1000.,factor[4,0]))
        ft*=factor;shear*=factor
        forces=-fn[:,None]*N+ft[:,0,None]*A+ft[:,1,None]*U
        # Filtered and quantized normal force at each simulated fingertip
        sense+=dt/(.005+dt)*(np.round(fn/.025)*.025-sense)
        torque=cross(pnt,forces).sum(axis=0)
        force=forces.sum(axis=0)+mass*np.array([0.,0.,-9.81])
        rel=X-center;depth=axis@rel
        distance=np.linalg.norm(rel-axis*depth)
        if distance<.069 or np.linalg.norm(X-targets[j])>.020:
            print("escaped",time_s,X,targets[j],A,fn);break
        angle=np.arctan2(rel@front,rel@up)
        angle+=np.rint((prevPhase-angle)/(2*np.pi))*2*np.pi
        prevPhase=angle
        phi=origin if time_s<-.22 else angle-np.arccos(min(1.,.074/distance))
        contact=0.
        if -2.<=time_s<-.4:
            face=rel@leadN-.027
            contact=max(0.,(.04655-face)*1500.-3.*(V@leadN)) if face<.04655 else 0.
            force+=contact*leadN
            if contact>.2:
                elapsed+=dt
                if elapsed>=.018 and strip is None:
                    lock=time_s
                    startpay=paid
                    strip=Fabric(origin,X,adhesion)
                pressed=max(pressed,contact)
        normal=radial(phi);direction=radial(phi+np.pi/2)
        # Web extension includes change of the departure point on both cylinders.
        L=.074*(phi-origin)+(rel@back if time_s<-.22 else np.sqrt(max(0.,distance**2-.074**2)))-free0
        speed=(L-prevL)/dt
        prevL=L
        stretch=L-paid+brake/185.
        tension=max(0.,185.*stretch+.6*(speed-.027*spin)) if stretch>0 else 0.
        # Only the three right distal pad poses drive external grasp forces.
        Rpad=d.xmat[bodies[0]].reshape(3,3,3)
        if cutter is None:
            cutter=Cutter(dt,tp.C0,tp.B0,P[:3],toolmass,toolmu)
            previous=Rpad.copy()
        rot=Rpad@previous.transpose(0,2,1)
        previous=Rpad
        spinpad=np.ascontiguousarray((rot[:,[2,0,1],[1,2,0]]-rot[:,[1,2,0],[2,0,1]])*(.5/dt))
        cutting=blade>0 and blade<11
        data=cutter.advance(P[:3],spinpad,resistance if cutting else 0.,
                             [0,0,-disturb if 13.62<=time_s<13.78 else 0.])
        C=data[:3];R=data[3:12].reshape(3,3);alpha=data[12]
        held=bool(data[13:16].min()>.25 and data[22]<.01)
        if time_s>=8. and alpha<.19 and alpha<opening and blade<11 and strip.rows>=56:
            xx,bb=strip.read()
            blade=snip(C,R,alpha,xx,blade)
            if blade>0 and start_cut<0:start_cut=time_s
            if blade==11:
                seam=55;cut_time=time_s
        opening=alpha
        if 10.5<time_s<19.1:trace.append(data.copy())
        if time_s>lift_time+3.61 and seam<0:
            print("incomplete shear",blade,alpha)
            print(((xx[55:57]-C)@R*1e3).round(1))
            break
        if time_s>=-1.12 and (strip is None or lib.anchored()<9):break
        if strip is not None:

            lib.probe_load(ct.c_double(probe if 24.65<=time_s<24.81 else 0.))
            if extra:
                G=np.ascontiguousarray((d.xpos[bid]+np.einsum('ijk,ik->ij',d.xmat[bid].reshape(-1,3,3),local)-center)@basis)
                lib.digits(len(G),G.ctypes.data,(radii if seam>=0 else loaded_radii).ctypes.data)
            strip.extra_angle=peel*smooth5((time_s+.845)/.72)*smooth5((8.08-time_s)/.81)
            if exit_angle:
                # Finite departure sector when the loaded middle fingers
                # divert the web away from its nominal tangent.
                def ramp_at(t):
                    return smooth5((t+.19)/.47)*smooth5((decay-t)/.86)
                strip.extra_angle+=exit_angle*(ramp_at(time_s)+ramp_at(time_s-4.))
            if return_angle:
                # The second exchange starts at a different azimuth.
                def sector(t):
                    return smooth5((t-second_start)/.46)*smooth5((3.73-t)/.67)
                strip.extra_angle+=return_angle*(sector(time_s)+sector(time_s-4.))
            pull,web_torque,aux=strip.step(dt,phi,paid-startpay,X,A,P,seam,blade)
            cell=lib.loadcell()
            tension=-direction@pull
            t_mem+=dt/(.011+dt)*(tension-t_mem)
            if 0<=time_s<7.96:
                mag=float(np.linalg.norm(pull))
                if mag>peak_norm:peak_norm=mag;peak_t=time_s+pre
                force_stats.append((time_s+pre,tension,mag,t_mem,scl,strip.extra_angle))
            elif time_s>=7.96 and blade<11:
                uncut_projection.append(tension)
            force+=pull
            torque+=web_torque
            if not np.isfinite(tension) or abs(tension)>10:
                print('web divergence',time_s,aux);break
        else:
            tension=0.
        cloth=None
        if strip is not None:
            lib.reactions(ct.c_void_p(drive.reaction.ctypes.data))
            cloth=(G@basis.T+center,bid,basis)
        drive.update(j,P,data,forces,X+pnt,cloth,j>=warm and (j-warm)%round(.002/dt)==0)
        if j>=warm and (j-warm)%round(.01/dt)==0:
            if strip is None:
                xx=np.zeros((160,11,3))
                orient=unit(np.cross(A,front))
                xx[:2]=X-.027*orient+.0118*np.arange(-5,6)[:,None]*A
                xx[0]-=.0105*back
                bb=np.full((160,11),-1)
                nr=1;aux=np.zeros(10)
            else:
                xx,bb=strip.read()
                nr=strip.rows
            if support_loop.edge_follow and j-warm==round(20.30/dt) and nr>=57 and blade==0:
                support_loop.observe_edge(C,R,xx[55:57])
            sheets.append(xx.copy());bonds.append(bb.astype('i'));rows.append(nr);diag.append(aux)
            pressure.append((contact,lib.anchored() if strip is not None else 0))
        if dense_pads and j>=warm and (j-warm)%round(.002/dt)==0:
            # Keep the four missing intermediate snapshots per 10 ms,
            # including the cuts and both releases. No interpolated geometry.
            frame_no=(j-warm)//round(.002/dt)
            if frame_no%5:
                if strip is not None:panel,_=strip.read()
                else:
                    panel=np.zeros((2,11,3))
                    panel[:]=X-.027*unit(np.cross(A,front))+.0118*np.arange(-5,6)[:,None]*A
                    panel[0]-=.0105*back
                count=strip.rows if strip is not None else 1
                dense_web.append(panel[:count+1].copy())
                dense_rows.append(count)
        stand=0.
        if X[2]<table+.079:
            a1=unit(front-A*(A@front))
            a2=cross(A,a1)
            edge=-.059*A+.027*(np.cos(a0)[:,None]*a1+np.sin(a0)[:,None]*a2)
            ht=X[2]+edge[:,2]-table
            speed=V+cross(W+spin*A,edge)
            loadN=np.where(ht<0,np.maximum(0,-1350*ht-1.2*speed[:,2]),0)
            speed[:,2]=0.
            ground+=dt*speed
            vect=810*ground+speed*.75
            fac=np.minimum(1.,.62*loadN/(np.linalg.norm(vect,axis=1)+1e-12))
            ground*=fac[:,None]
            ff=loadN[:,None]*upZ-vect*fac[:,None]
            force+=ff.sum(0);torque+=cross(edge,ff).sum(0);stand=loadN.sum()
        if seat_start <= j < seat_stop:
            seat_history.append((time_s+pre,stand,fn[3:].sum(),V[2]))
        if -4.0<time_s<puttime+2.08:
            hold=max(min(fn[0],fn[1]+fn[2]),min(fn[3],fn[4]+fn[5]))
            holdmin=min(holdmin,hold)
            lost+=int(hold<.5)
        gyro=spin*Jroll
        if j>=warm and 0<=time_s<7.96:
            min_tension=min(min_tension,tension)
            max_tension=max(max_tension,tension)
            current_hold=max(min(fn[0],fn[1]+fn[2]),min(fn[3],fn[4]+fn[5]))
            if current_hold<minhold:minhold=current_hold;weak_at=time_s
            peak_load=max(peak_load,fn.max())
            peak_comp=max(peak_comp,penetration.max())
            drift=np.abs(h-axial.ravel()*.001)*(fn>.5)
            if drift.max()>max_slip:
                digit=int(drift.argmax())
                max_slip=drift[digit]
                slip_event=np.array([time_s+pre,digit,fn[digit],max_slip*1000])
        if inspect:
            m.geom_size[arm,0]=.046 if time_s>19.2 else .049
            physical(qact,X,A)
            ncheck+=1
            for c in d.contact:
                if c.dist<0 and check(c):
                    fouls.append((-float(c.dist)*1000,float(time_s),*[label(g) for g in c.geom]))
        spin+=dt*(torque@A)/Jroll
        paid+=dt*.027*spin
        # Native-rate measurements with padding for centred third differences.
        if j>=warm:
            cmc_history[j-warm]=qact[36:38]
        if first1 <= j < stop1 or first3 <= j < stop3:
            unload_left.append(qact[36:58].copy())
        if first4 <= j < stop4:
            fourth_left.append(qact[36:58].copy())
        if j>=warm and (j-warm)%round(.002/dt)==0:
            phis.append(phi)
            carry.append(np.r_[data[:13],float(held)])
            dynamics.append(data.copy())
            logkey.append(np.r_[stand,lib.loadcell() if strip else 0.,blade,targets[j]])
            rack.append(stand)
            logs.append((time_s,X.copy(),A.copy(),qact.copy(),fn.copy(),ft.copy(),tension,paid,angle,grip.copy(),penetration.copy(),h.copy(),spin,sense.copy(),factor.copy(),V.copy(),W.copy(),rotor.copy(),stretch,L))
            if pickup_review is not None and j-warm==round(1.8/dt):
                pickup_review(np.asarray([item[3] for item in logs]),list(fouls))
            if unload_review is not None and j-warm==round(13.6/dt):
                unload_review(save,dt,np.asarray(unload_left),np.asarray(fourth_left))
            if winding_review is not None and j-warm==round(13.6/dt):
                if fouls:
                    print(save, "first and deepest contacts", fouls[0], max(fouls), flush=True)
                winding_review(save,dt,minhold,max_slip*1000,peak_load,len(fouls),
                    np.asarray(force_stats),np.asarray(slip_log),np.asarray(release_trace),
                    {k:np.asarray([x[i] for x in logs]) for k,i in [('fn',4),('grip',9),('sense',13)]})
        V+=dt*force/mass;X+=dt*V
        W+=dt*(torque-A*(A@torque)-gyro*cross(W,A))/Jt
        A=unit(A+dt*cross(W,A));W-=A*(A@W)
    if not logs:raise RuntimeError('lost at settling')
    z={key:np.array(val) for key,val in zip('t x axis q fn ft tension paid angle grip depth h spin sense factor vel omega rotor stretch demand'.split(),zip(*logs))}
    z.update(drive.export())
    z['fourth_left']=np.asarray(fourth_left)
    z['unload_left']=np.asarray(unload_left)
    z['uncut_projection']=np.asarray(uncut_projection)
    z['cmc_history']=cmc_history[:max(0,j+1-warm)]
    z['rack']=np.array(rack)
    z['seat_history']=np.asarray(seat_history)
    actual_radius=np.linalg.norm((z['x']-center)-((z['x']-center)@axis)[:,None]*axis,axis=1)
    z.update(tool=np.array(carry),dynamics=np.array(dynamics),trace=np.array(trace),toolmu=toolmu,toolmass=toolmass,disturb=disturb,resistance=resistance,split=split,boost=boost,logkey=np.array(logkey),lost=lost,holdmin=holdmin,cut_time=cut_time,start_cut=start_cut,phi=np.array(phis),press=np.array(pressure),peak_start=pressed,lock=lock or -99.,startpay=startpay)
    z['unwound']=z['paid']-startpay-.027*(z['phi']-origin)
    z.update(fit=fit,refine=refine,mc_right=mc_right,end_gap=end_gap,transport=transport,landing=landing,unload=unload,metacarpal=metacarpal,slip_event=slip_event)
    z.update(activation=activation,nip=nip,flap=flap,free_margin=free_margin,mid_k=mid_k,mid_pad=mid_pad,dist_k=dist_k,dist_pad=dist_pad,balance=balance,thumb=thumb,tp_l=tp_l,thumb_r=thumb_r,tp_r=tp_r,edge_k=edge_k,edge_pad=edge_pad,across=across,diagonal=diagonal,along=along,toe=toe,buckle=buckle,zone=zone,pinky=pinky,vratio=vratio,base_k=base_k,force_stats=np.array(force_stats),peak_norm=peak_norm,peak_t=peak_t,feed=feed,receive=receive,grip_shear=grip_shear,compensate=compensate,steer=steer,tracking=tracking,catch=catch,trim_force=trim_force,tilt=tilt,decay=decay,exit_angle=exit_angle,return_angle=return_angle,second_start=second_start,peel=peel,share=share,relax=relax,tctrl=tctrl,gesture=gesture,extra_q=extra_q)
    z.update(dt=dt,density=density,padding=padding,guard=guard,unilateral=unilateral,shape=shape,mass=mass,mu=mu,brake=brake,stiffness=stiffness,checked_steps=ncheck,
             bad_pairs=len(fouls),max_loaded_axial_mm=max_slip*1000,max_compression_mm=peak_comp*1000,
             min_pinch=minhold,weak_at=weak_at,max_load=peak_load,tension_low=min_tension,tension_high=max_tension)
    if fouls:print(len(fouls),'worst',max(fouls),'first',fouls[0],'last',fouls[-1])
    z.update(finish=finish,soft_k=soft_k,twist=twist,tab=tab,hem=hem,extra=extra,probe=probe,bend=bend,inertia=inertia,adhesion=adhesion,web=np.array(sheets),bonds=np.array(bonds),rows=np.array(rows),seam=seam,diag=np.array(diag))
    z.update(support_loop.export(),slip_log=np.asarray(slip_log),dense_pads=dense_pads)
    z['edge_shift_mm']=support_loop.edge_shift_mm
    z['release_trace']=np.asarray(release_trace)
    if approach_predict_ms:z['approach_predict_ms']=approach_predict_ms
    if cushion_speed:z.update(cushion_speed=cushion_speed,cushion_lead_ms=cushion_lead_ms)
    if index_yield:z['index_yield']=index_yield
    if pad_servo:z['pad_servo']=pad_servo
    if level_feedback:z.update(level_feedback=True,seat_fraction=seat_fraction)
    if dense_pads:
        z.update(fine_nodes=np.concatenate(dense_web),fine_rows=np.asarray(dense_rows))
    if save:np.savez_compressed(work/(save+'.npz'),**z)
    return z
def review(z):
    for k in ['body_peaks','body_peak_times','body_min','body_min_times']:print(k,z[k].round(7))
    print('drive',z['drive_peaks'],'stops',z['limits_hit']);print('end',z['t'][-1],'hold',z['holdmin'],'lost',z['lost'],'range',z['tension_low'],z['tension_high'],'slip',z['max_loaded_axial_mm'],'dev',np.max(np.linalg.norm(z['x']-z['logkey'][:,3:6],axis=1))*1000,'bad',z['bad_pairs'],'lock',z['lock'])
if __name__=='__main__':review(simulate(end=-1.))
