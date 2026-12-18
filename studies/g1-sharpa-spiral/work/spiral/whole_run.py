"""Reduced-order contact dynamics. SI units. No reel pose servo or grasp equality."""
from bare import *
from full_fabric import Fabric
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
from press_key import lead,pre,dest,back,Fend,key,smooth
def simulate(file='curl',dt=.0005,mass=.025,mu=.90,brake=.25,save='finish',end=13.56,key_on=True,stroke=.04685,feedback=True,drop=False,split=1.60,boost=.18,finish=.26,gain=1,blend=.0,stiffness=1.5,inspect=False,cloth=True,adhesion=85,head=380.,strict=True,bend=.15,inertia=.52,probe=0.,untack=False,extra=.70,hem=60.,tab=1.,twist=75.,soft_k=26.):
    qs=np.load(folder/(file+'.npz'))['q']
    ik=get_ik(qs)
    first=np.load(dest/'intro.npz')['q']
    ik0=get_ik(first)
    n=int(round((end+pre)/dt))
    warm=int(round(.25/dt))
    times=np.arange(-warm,n+1)*dt-pre
    from letgo import rest
    grid=ease(np.clip(times,0,7.96)*25)
    release_time=11.20
    activation=-99.;travel=0.;blade=0.;cell=0.;dwell=0.;logkey=[];trigger=0.;cut_time=-1.;start_cut=-1.
    libkey=None
    pressing=np.load(dest/'press.npz')['q']

    rail_force=0.
    restX=restA=None
    rail_shear=np.zeros((4,3));rack=[]
    d.mocap_pos[2]=np.array([0.,0.,-1.])
    nom=CubicSpline(T,qs)(grid)
    nom[times<0]=CubicSpline(np.arange(-50,1)/25,first)(np.maximum(times[times<0],-pre))
    if key_on:nom+=CubicSpline(np.arange(len(pressing)),pressing-pressing[0])(np.clip((times-8.)*25,0,len(pressing)-1))
    path=np.load(folder/'withdraw.npz')['q']
    nom+=CubicSpline(np.arange(len(path)),path-path[0])(np.clip((times-release_time)*25,0,len(path)-1))
    # cylindrical geometry and local tangential bristle history
    X=lead(-pre)
    V=np.zeros(3)
    A=axis.copy(); W=np.zeros(3)
    rotor=np.zeros(2);spin=0.;paid=0.
    side=np.repeat([-1.,1.],3)
    ax=.038*side
    prevP=None
    shear=np.zeros((6,2))
    cmd=np.zeros(6)
    sense=np.zeros(6)
    Q=np.zeros(58)
    grip=np.zeros(2)
    req=np.zeros((2,len(grid)))
    for i in range(2):
        gap=np.min([np.maximum(a-grid,grid-b) for a,b in windows[i]],axis=0)
        req[i]=np.clip(-gap/2.1,0,1)
    req[1,grid<5]=1.
    req[1,grid>194]=1.
    req[1]*=1-np.clip((times-11.04)/.16,0,1)
    kval=6200.*stiffness
    load=np.tile([5.67,3.,3.],2)
    Jt=mass*(.125**2/12+.027**2/4)
    Jroll=mass*.027**2*inertia
    origin=phase[0]-np.arccos(.074/radius_track[0])
    free0=np.sqrt(radius_track[0]**2-.074**2)
    from full_fabric import lib,ct,basis
    from scipy.spatial.transform import Rotation
    lib.subdivide(ct.c_double(split))
    lib.tool(.28,0.)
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
        assert len(gg)<=80
    lib.setbend(ct.c_double(bend))
    strip=None
    lib.fix_head(ct.c_double(head))
    free0=.0105
    pressed=0.;lock=None;pressure=[];elapsed=0.;startpay=0.
    contact=0.;leadN=radial(origin)
    phis=[]
    sheets=[];bonds=[];rows=[];diag=[];seam=-1
    prevL=0.
    prevPhase=phase[0]
    logs=[];stable=np.zeros(2)
    fouls=[];ncheck=0;max_slip=0.;peak_comp=0.;minhold=100.;min_tension=100.;max_tension=0.;peak_load=0.;weak_at=0.
    if inspect:m.geom_margin[:]=0
    tactile=np.zeros(6)
    for j,(time_s,k,q) in enumerate(zip(times,grid,nom)):
        i=min(int(k),198);frac=k-i
        if j%max(1,round(.002/dt))==0:
            des=req[:,j].copy()
            stable=np.where(sense.reshape(2,3).min(1)>.8,stable+.002,0.)
            for hand in range(2):
                other=1-hand
                if feedback and strict and time_s<7.96 and grip[hand]>.75 and des[hand]<=.75 and stable[other]<.08:
                    raise RuntimeError(f'Abort transfer at {time_s:.4f}, receiver not loaded for 80 ms')
            grip=des
            goal=np.repeat(grip,3)*load*(1+boost*np.clip((time_s-5.75)/.24,0,1)*np.clip((6.41-time_s)/.18,0,1)+finish*np.clip((time_s-6.79)/.20,0.,1.)*np.clip((7.95-time_s)/.26,0.,1.))
            # Combine common squeeze with individual pad pressure feedback.
            common=(goal-sense).reshape(2,3).sum(axis=1).repeat(3)*load/12
            err=blend*(goal-sense)+(1-blend)*common
            if feedback:
                tactile=np.clip(tactile+.041*gain*err,-.9,.9)*(goal>0)
                command=(goal+tactile+.16*gain*err)*(goal>0)
            else:command=goal
            cmd=np.clip(command,0,8.)/kval
            # Displace the three actual distal links of each hand to squeeze.
            d.qpos[qidx]=q
            mj.mj_kinematics(m,d)
            p=d.xpos[bodies.ravel()]+np.einsum('ijk,ik->ij',d.xmat[bodies.ravel()].reshape(-1,3,3),m.geom_pos[padids.ravel()])
            r=p-X
            normal=unit(r-dot(r,A)[:,None]*A)
            correction=-cmd[:,None]*normal
            if time_s<0:
                f=max(0.,50+time_s*25);idx=min(int(f),49)
                Qcmd=((1-(f-idx))*ik0[idx]+(f-idx)*ik0[idx+1])@correction.ravel()
            else:Qcmd=((1-frac)*ik[i]+frac*ik[i+1])@correction.ravel()
        Q+=dt/(.004+dt)*(Qcmd-Q)
        qact=np.clip(q+Q,lo,hi)
        d.qpos[qidx]=qact
        mj.mj_kinematics(m,d)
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
        if drop and time_s>=1.:fn[:]=0.
        tang=np.column_stack([velrel@A,dot(velrel,U)])
        shear+=dt*tang
        ft=4700.*stiffness*shear+5.*tang
        # Orthotropic Coulomb friction, with sliding along the winding direction.
        friction=np.column_stack((mu*fn,fn*brake/6))
        factor=np.minimum(1.,friction/np.maximum(abs(ft),1.e-9))
        ft*=factor;shear*=factor
        forces=-fn[:,None]*N+ft[:,0,None]*A+ft[:,1,None]*U
        # Filtered and quantized normal force at each simulated fingertip
        sense+=dt/(.005+dt)*(np.round(fn/.025)*.025-sense)
        torque=cross(pnt,forces).sum(axis=0)
        force=forces.sum(axis=0)+mass*np.array([0.,0.,-9.81])
        rel=X-center;depth=axis@rel
        distance=np.linalg.norm(rel-axis*depth)
        if distance<.069 or distance>.20 or abs(depth)>.13:break
        angle=np.arctan2(rel@front,rel@up)
        angle+=np.rint((prevPhase-angle)/(2*np.pi))*2*np.pi
        prevPhase=angle
        phi=origin if time_s<-.22 else angle-np.arccos(min(1.,.074/distance))
        contact=0.
        if time_s<-.4:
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
        # A compliant plunger under the right index triggers the guarded press.
        relkey=(P[1]-center)@Fend.T-key
        button=np.clip(.0095+relkey[0],0,.005) if np.linalg.norm(relkey[1:])<.008 else 0.
        keyforce=button*210.
        if activation<0 and time_s>7.96:
            trigger=trigger+dt if keyforce>.50 and min(sense[3:])>.8 and strip is not None else 0.
            if trigger>.055:activation=time_s
        height=.28
        if activation>0:
            a=time_s-activation
            height=.28+(.052-.28)*smooth(a/.32)+(stroke-.052)*smooth((a-.32)/.13)
            if seam<0:
                dwell=dwell+dt if cell>.15 else 0.
                if dwell>=.042 and start_cut<0 and keyforce>.5:
                    xx,bb=strip.read()
                    guide=(xx[52:54]-center)@Fend.T
                    # Allow the shear to close only across the exposed free span.
                    if np.all((guide[0,:,2]<.011)&(guide[1,:,2]>.011)) and (bb[52]>=0).sum()>=7:
                        start_cut=time_s
                if start_cut>0:
                    blade=11*smooth((time_s-start_cut)/.17)
                    if blade>=11:
                        seam=52
                        cut_time=time_s
            if seam>0:
                lift=smooth((time_s-cut_time-.13)/.36)
                height+=(.28-height)*lift
            lib.tool(height,blade)
        if time_s>=-1.12 and (strip is None or lib.anchored()<9):break
        if strip is not None:
            if untack and time_s>=11.45:lib.remove_tack()
            lib.probe_load(ct.c_double(probe if 11.8<=time_s<11.96 else 0.))
            if extra:
                G=np.ascontiguousarray((d.xpos[bid]+np.einsum('ijk,ik->ij',d.xmat[bid].reshape(-1,3,3),local)-center)@basis)
                lib.digits(len(G),G.ctypes.data,radii.ctypes.data)
            pull,web_torque,aux=strip.step(dt,phi,paid-startpay,X,A,P,seam)
            cell=lib.loadcell()
            tension=-direction@pull
            force+=pull
            torque+=web_torque
            if not np.isfinite(tension) or abs(tension)>10:
                print('web divergence',time_s,aux);break
        else:
            tension=0.
        if j>=warm and (j-warm)%round(.01/dt)==0:
            if strip is None:
                xx=np.zeros((160,11,3))
                xx[:2]=X-.027*leadN+.0118*np.arange(-5,6)[:,None]*A
                xx[0]-=.0105*back
                bb=np.full((160,11),-1)
                nr=1;aux=np.zeros(10)
            else:
                xx,bb=strip.read()
                nr=strip.rows
            sheets.append(xx.astype('f'));bonds.append(bb.astype('i'));rows.append(nr);diag.append(aux)
            pressure.append((contact,lib.anchored() if strip is not None else 0))
        # A separate receiving stand slides underneath only after the wrap.
        if time_s>=10.4 and seam<0:break # inhibit stand and release
        if time_s>=10.44:
            if restX is None:
                restX=X.copy();restA=A.copy()
            origin_r,B=rest(restX,restA,time_s-2.40)
            # Normal and tangential compliance at four contacts on two rails.
            if time_s>=10.8:
                loc=origin_r+np.array([[-.006,-.045,0],[.006,-.045,0],[-.006,.016,0],[.006,.016,0]])@B.T
                rr=loc-X
                perp=rr-(rr@A)[:,None]*A
                rn=unit(perp)
                rc=rr-perp+.027*rn
                rv=V+cross(W+A*spin,rc)
                normal_speed=dot(rv,rn)
                nt=np.where(np.linalg.norm(perp,axis=1)<.0295,np.maximum(0,3200*(.0295-np.linalg.norm(perp,axis=1))+3*normal_speed),0.)
                vt=rv-normal_speed[:,None]*rn
                rail_shear+=vt*dt
                tang=rail_shear*1700+vt*2.
                fac=np.minimum(1,.72*nt/np.maximum(np.linalg.norm(tang,axis=1),1.e-9))
                rail_shear*=fac[:,None]
                ff=-rn*nt[:,None]-fac[:,None]*tang
                force+=ff.sum(axis=0)
                torque+=cross(rc,ff).sum(axis=0)
                rail_force=nt.sum()

        gyro=spin*Jroll
        if j>=warm and 0<=time_s<7.96:
            min_tension=min(min_tension,tension)
            max_tension=max(max_tension,tension)
            current_hold=max(min(fn[0],fn[1]+fn[2]),min(fn[3],fn[4]+fn[5]))
            if current_hold<minhold:minhold=current_hold;weak_at=time_s
            peak_load=max(peak_load,fn.max())
            peak_comp=max(peak_comp,penetration.max())
            max_slip=max(max_slip,(np.abs(h-axial.ravel()*.001)*(fn>.5)).max())
        if inspect:
            physical(qact,X,A)
            ncheck+=1
            for c in d.contact:
                if c.dist<0 and check(c):
                    fouls.append((-float(c.dist)*1000,float(time_s),*[label(g) for g in c.geom]))
        spin+=dt*(torque@A)/Jroll
        paid+=dt*.027*spin
        if j>=warm and (j-warm)%round(.002/dt)==0:
            phis.append(phi)
            logkey.append((keyforce,height,cell,blade,button))
            rack.append(np.r_[d.mocap_pos[2],d.mocap_quat[2],rail_force])
            logs.append((time_s,X.copy(),A.copy(),qact.copy(),fn.copy(),ft.copy(),tension,paid,angle,grip.copy(),penetration.copy(),h.copy(),spin,sense.copy(),factor.copy(),V.copy(),W.copy(),rotor.copy(),stretch,L))
        V+=dt*force/mass;X+=dt*V
        W+=dt*(torque-A*(A@torque)-gyro*cross(W,A))/Jt
        A=unit(A+dt*cross(W,A));W-=A*(A@W)
    if not logs:raise RuntimeError('lost at settling')
    z={key:np.array(val) for key,val in zip('t x axis q fn ft tension paid angle grip depth h spin sense factor vel omega rotor stretch demand'.split(),zip(*logs))}
    z['rack']=np.array(rack)
    actual_radius=np.linalg.norm((z['x']-center)-((z['x']-center)@axis)[:,None]*axis,axis=1)
    z.update(split=split,boost=boost,logkey=np.array(logkey),trigger=activation,cut_time=cut_time,start_cut=start_cut,phi=np.array(phis),press=np.array(pressure),peak_start=pressed,lock=lock or -99.,startpay=startpay)
    z['unwound']=z['paid']-startpay-.027*(z['phi']-origin)
    z.update(dt=dt,mass=mass,mu=mu,brake=brake,stiffness=stiffness,checked_steps=ncheck,
             bad_pairs=len(fouls),max_loaded_axial_mm=max_slip*1000,max_compression_mm=peak_comp*1000,
             min_pinch=minhold,weak_at=weak_at,max_load=peak_load,tension_low=min_tension,tension_high=max_tension)
    if fouls:print(len(fouls),'worst',max(fouls))
    if cloth:z.update(finish=finish,soft_k=soft_k,twist=twist,tab=tab,hem=hem,extra=extra,probe=probe,untack=untack,bend=bend,inertia=inertia,adhesion=adhesion,web=np.array(sheets),bonds=np.array(bonds),rows=np.array(rows),seam=seam,diag=np.array(diag))
    if save:np.savez_compressed(dest/(save+'.npz'),**z)
    return z
def review(z):
    print('key',z['trigger'],z['start_cut'],z['cut_time'],z['logkey'].max(0))
    print('time',z['t'][-1], 'lock',z['lock'],z['peak_start'],'anchor',z['press'][-1], 'range',z['tension_low'],z['tension_high'],'slip',z['max_loaded_axial_mm'],'pay',z['unwound'][-1], 'rows',z['rows'][-1], 'bad',z['bad_pairs'])
if __name__=='__main__': review(simulate(inspect=True))

