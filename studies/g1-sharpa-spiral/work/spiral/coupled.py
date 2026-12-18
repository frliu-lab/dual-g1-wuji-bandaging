"""Reduced-order contact dynamics. SI units. No reel pose servo or grasp equality."""
from bare import *
from fabric import Fabric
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
def simulate(file='curl',dt=.0005,mass=.025,mu=.90,brake=.25,save='wrap3',end=11.16,feedback=True,drop=False,finish=.18,gain=1,blend=.0,stiffness=1.5,inspect=False,cloth=True,adhesion=85,tear=7.96,strict=True,bend=.15,inertia=.52,probe=0.,untack=False,extra=.70,hem=60.,tab=1.,twist=75.,soft_k=26.):
    qs=np.load(folder/(file+'.npz'))['q']
    ik=get_ik(qs)
    n=int(round(end/dt))
    warm=int(round(.25/dt))
    times=np.arange(-warm,n+1)*dt
    from letgo import rest
    grid=ease(np.clip(times,0,7.96)*25)
    release_time=8.80
    rail_force=0.
    restX=restA=None
    rail_shear=np.zeros((4,3));rack=[]
    d.mocap_pos[2]=np.array([0.,0.,-1.])
    nom=CubicSpline(T,qs)(grid)
    path=np.load(folder/'withdraw.npz')['q']
    nom+=CubicSpline(np.arange(len(path)),path-path[0])(np.clip((times-release_time)*25,0,len(path)-1))
    # cylindrical geometry and local tangential bristle history
    X=reels[0].copy()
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
    req[1]*=1-np.clip((times-8.64)/.16,0,1)
    kval=6200.*stiffness
    load=np.tile([5.67,3.,3.],2)
    Jt=mass*(.125**2/12+.027**2/4)
    Jroll=mass*.027**2*inertia
    origin=phase[0]-np.arccos(.074/radius_track[0])
    free0=np.sqrt(radius_track[0]**2-.074**2)
    from fabric import lib,ct,basis
    from scipy.spatial.transform import Rotation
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
    strip=Fabric(origin,X,adhesion) if cloth else None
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
            goal=np.repeat(grip,3)*load*(1+finish*np.clip((time_s-6.79)/.20,0.,1.)*np.clip((7.95-time_s)/.26,0.,1.))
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
            Qcmd=((1-frac)*ik[i]+frac*ik[i+1])@correction.ravel()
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
        if distance<.07401 or distance>.20 or abs(depth)>.13:break
        angle=np.arctan2(rel@front,rel@up)
        angle+=np.rint((prevPhase-angle)/(2*np.pi))*2*np.pi
        prevPhase=angle
        phi=angle-np.arccos(.074/distance)
        normal=radial(phi);direction=radial(phi+np.pi/2)
        # Web extension includes change of the departure point on both cylinders.
        L=.074*(phi-origin)+np.sqrt(distance**2-.074**2)-free0
        speed=(L-prevL)/dt
        prevL=L
        stretch=L-paid+brake/185.
        tension=max(0.,185.*stretch+.6*(speed-.027*spin)) if stretch>0 else 0.
        if cloth:
            if time_s>=tear and seam<0:
                xx,_=strip.read()
                R=np.linalg.norm((xx[:strip.rows]-center)@np.column_stack([front,up]),axis=2)
                seam=94
                if strip.rows<=seam or R[seam].max()>.053:raise ValueError(('trim line out of contact',R[seam]))
            if untack and time_s>=9.:lib.remove_tack()
            lib.probe_load(ct.c_double(probe if 9.4<=time_s<9.56 else 0.))
            if extra and seam<0:
                G=np.ascontiguousarray((d.xpos[bid]+np.einsum('ijk,ik->ij',d.xmat[bid].reshape(-1,3,3),local)-center)@basis)
                lib.digits(len(G),G.ctypes.data,radii.ctypes.data)
            pull,web_torque,aux=strip.step(dt,phi,paid,X,A,P,seam)
            tension=-direction@pull
            force+=pull
            torque+=web_torque
            if not np.isfinite(tension) or abs(tension)>10:
                print('web divergence',time_s,aux);break
            if j>=warm and (j-warm)%round(.01/dt)==0:
                xx,bb=strip.read()
                sheets.append(xx.astype('f'));bonds.append(bb.astype('i'));rows.append(strip.rows);diag.append(aux)
        else:
            force-=tension*direction
            torque+=cross(-.027*normal,-tension*direction)
        # A separate receiving stand slides underneath only after the wrap.
        if time_s>=8.04:
            if restX is None:
                restX=X.copy();restA=A.copy()
            origin_r,B=rest(restX,restA,time_s)
            # Normal and tangential compliance at four contacts on two rails.
            if time_s>=8.4:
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
        if j>=warm and time_s<7.96:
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
            rack.append(np.r_[d.mocap_pos[2],d.mocap_quat[2],rail_force])
            logs.append((time_s,X.copy(),A.copy(),qact.copy(),fn.copy(),ft.copy(),tension,paid,angle,grip.copy(),penetration.copy(),h.copy(),spin,sense.copy(),factor.copy(),V.copy(),W.copy(),rotor.copy(),stretch,L))
        V+=dt*force/mass;X+=dt*V
        W+=dt*(torque-A*(A@torque)-gyro*cross(W,A))/Jt
        A=unit(A+dt*cross(W,A));W-=A*(A@W)
    if not logs:raise RuntimeError('lost at settling')
    z={key:np.array(val) for key,val in zip('t x axis q fn ft tension paid angle grip depth h spin sense factor vel omega rotor stretch demand'.split(),zip(*logs))}
    z['rack']=np.array(rack)
    actual_radius=np.linalg.norm((z['x']-center)-((z['x']-center)@axis)[:,None]*axis,axis=1)
    z['phi']=z['angle']-np.arccos(.074/actual_radius)
    z['unwound']=z['paid']-.027*(z['phi']-origin)
    z.update(dt=dt,mass=mass,mu=mu,brake=brake,stiffness=stiffness,checked_steps=ncheck,
             bad_pairs=len(fouls),max_loaded_axial_mm=max_slip*1000,max_compression_mm=peak_comp*1000,
             min_pinch=minhold,weak_at=weak_at,max_load=peak_load,tension_low=min_tension,tension_high=max_tension)
    if fouls:print(len(fouls),'worst',max(fouls))
    if cloth:z.update(finish=finish,soft_k=soft_k,twist=twist,tab=tab,hem=hem,extra=extra,probe=probe,untack=untack,bend=bend,inertia=inertia,adhesion=adhesion,web=np.array(sheets),bonds=np.array(bonds),rows=np.array(rows),seam=seam,diag=np.array(diag))
    if save:np.savez_compressed(folder/(save+'.npz'),**z)
    return z
def review(z):
    t=z['t']
    err=np.linalg.norm(z['x']-CubicSpline(T,reels)(ease(np.minimum(t,7.96)*25)),axis=1)*1000
    tilt=np.arccos(np.clip(z['axis']@axis,-1.,1.))*180/np.pi
    fn=z['fn'].reshape(-1,2,3)
    pinch=np.minimum(fn[:,:,0],fn[:,:,1:].sum(2))
    both=pinch.min(1)>.6
    periods=[(round(float(t[i]),3),round(float(t[j-1]),3)) for i,j in np.flatnonzero(np.diff(np.r_[False,both,False])).reshape(-1,2) if j-i>3]
    print('end',t[-1],'error mm',round(err.max(),2),round(t[err.argmax()],3),'tilt',round(tilt.max(),2),'T',z['tension'].min().round(3),z['tension'].max().round(3),'min pinch',pinch.max(1).min().round(3),'peak',fn.max().round(2),'both',periods,'pay',round(z['paid'][-1],3))
if __name__=='__main__':
    z=simulate(inspect=True)
    review(z)

