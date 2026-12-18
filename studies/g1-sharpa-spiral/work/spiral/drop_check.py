"""Isolate the shears and perturb the grip. No tool trajectory given to the integrator."""
from dynamic_path import *
from tool_audit import clearance
def open_grip(t,seq):
    # Move the three fingertips apart along the desired grip axis.
    # Use the computed joint path for FK, including angular pad velocities.
    q=ref[-1].copy()
    for j,x in enumerate(t):
        if x<12.85:continue
        q[:29]=seq[j]
        physical(q,reels[-1]+shift,axis)
        side=route(x-lift_time)[1][:,0]
        target=tips()[0]+np.array([1,-1,-1])[:,None]*side*.017*smooth5((x-12.85)/.23)
        stepik(q,target,False,q.copy(),reels[-1]+shift,axis,7,.00018)
        seq[j]=q[:29]
def fk(t,seq,dt):
    k=np.arange(len(t))
    q=ref[-1].copy()
    pos=[];ori=[]
    for row in seq:
        q[:29]=row
        d.qpos[qidx]=q
        mj.mj_kinematics(m,d)
        R=d.xmat[bodies[0]].reshape(3,3,3)
        pos.append(d.xpos[bodies[0]]+np.einsum('ijk,ik->ij',R,m.geom_pos[padids[0]]))
        ori.append(R)
    u=np.arange(round((t[-1]-t[0])/dt))*dt+t[0]
    p=CubicSpline(t,pos)(u)
    rot=CubicSpline(t,ori)(u)
    vel=rot[1:]@rot[:-1].transpose(0,1,3,2)
    w=np.zeros_like(p)
    w[1:]=(vel[:,:,[2,0,1],[1,2,0]]-vel[:,:,[1,2,0],[2,0,1]])*(.5/dt)
    return u,p,w
def inputs():
    ts=np.arange(251)/25+10.
    q=traj(ts)
    q[:,24]-=.036*np.exp(-((ts-10.94)/.135)**2)
    q[:,25]-=.129*(np.exp(-((ts-11.56)/.54)**4)+np.exp(-((ts-18.27)/.54)**4))
    pts=np.arange(10000,20001)/1000
    exact=traj(pts)
    q2=q.copy()
    open_grip(ts[:87],q2[:87])
    modified=exact+CubicSpline(ts,q2-q)(pts)
    return pts,exact,modified
def evaluate():
    pts,exact,modified=inputs()
    summary={}
    for dt in (.0005,.00025):
        t,p,w=fk(pts,exact,dt)
        _,released,spin=fk(pts[:3301],modified[:3301],dt)
        loads=np.zeros((len(t),4))
        loads[(t>14.89)&(t<15.014),0]=.45
        grip=(t>=11.65)&(t<=18.18)
        for name,mu,mass in [('reference',.78,.038),('lower_mu',.55,.038),('heavier',.78,.042),('open',.78,.038)]:
            pp,ww=(released,spin) if name=='open' else (p,w)
            v=Cutter(dt,tp.C0,tp.B0,pp[0],mass,mu).batch(pp,ww,loads[:len(pp)])
            u=t[:len(pp)]
            if name=='reference':reference=v
            if name=='open':
                i=np.argmin(abs(u-13.15))
                diff=reference[i,2]-v[i,2]
                result=dict(drop_mm=1000*float(diff),max_remaining_N=float(v[i,13:16].max()),time_s=18.75)
                assert diff>.05 and result['max_remaining_N']==0
            else:
                result=dict(min_normal_N=float(v[grip,13:16].min()),max_seat_offset_mm=float(np.hypot(v[grip,24:27],v[grip,27:30]).max()*1000),
                       min_blade_clearance_mm=float(clearance(v).min()),max_support_N=float(v[grip,22].max()),min_angle_rad=float(v[grip,12].min()))
                if name=='reference':
                    assert result['min_normal_N']>.4 and result['max_support_N']==0 and result['min_blade_clearance_mm']>10
            summary[str(dt)+'_'+name]=result
            print(name,result,flush=True)
    (work/'tool_controls.json').write_text(json.dumps(summary,indent=2))
if __name__=='__main__':evaluate()

