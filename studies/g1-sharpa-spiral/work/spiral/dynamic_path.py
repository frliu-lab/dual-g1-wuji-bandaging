from shear_contact import *
from free_tool import Cutter
old=work
work=out/'dynamic'
work.mkdir(exist_ok=True)
def optimize(offset=(.043,-.112,-.0465),squeeze=.00044,ratio=.65,save='hand',bias=(0,0,0)):
    path=dict(np.load(old/'safer.npz'))
    errors=[];bad=[]
    for k,q in enumerate(path['q']):
        x=(k-24)/25
        C,R,a,w,h=route(x)
        if x<-.42 or x>7.14:continue
        scale=smooth5((min(x,6.71-x)-1.65)/.48)
        p=C+scale*(center+Bcut@offset-pivot)
        preload=smooth5((min(x,6.71-x)+.23)/.19)
        t=pads(a,w)
        t[:,0]+=np.array([-1.,ratio,ratio])*squeeze*preload
        target=p+t@R.T+upZ*h+scale*Bcut@bias
        e=stepik(q,target,False,q.copy(),reels[-1]+shift,axis,8,.00016)
        errors.append((e,k))
        for c in d.contact:
            if check(c) and c.dist<0:bad.append((-c.dist,k,label(c.geom1),label(c.geom2)))
    print('ik',max(errors),'collision',max(bad,default=None),'speed',abs(np.diff(path['q'],axis=0)).max()*25)
    np.savez(work/(save+'.npz'),**path)
    (work/(save+'_pad.npz')).unlink(missing_ok=True)
    return path
def traj(t,file='hand'):
    path=np.load(work/(file+'.npz'))
    ans=CubicSpline(np.arange(66),path['reach'][:,:29])(np.clip((t-8)*25,0,65))
    go=t>10.6
    ans[go]=CubicSpline(np.arange(217),path['q'][:,:29])(np.clip((t[go]-lift_time)*25+24,0,216))
    return ans
def motion(t,file='hand'):
    Q=traj(t,file)
    q=ref[-1].copy()
    pad=[];rots=[]
    for r in Q:
        q[:29]=r
        d.qpos[qidx]=q
        mj.mj_kinematics(m,d)
        R=d.xmat[bodies[0]].reshape(3,3,3)
        rots.append(R.copy())
        pad.append(d.xpos[bodies[0]]+np.einsum("ijk,ik->ij",R,m.geom_pos[padids[0]]))
    return np.array(pad),np.array(rots)
def trial(file='hand',dt=.0005,mass=.038,mu=.78,detail=True,save=True):
    t=np.arange(round(9./dt))*dt+10.4
    ts=np.arange(9001)/1000+10.4
    if (work/(file+'_pad.npz')).exists():
        a=dict(np.load(work/(file+'_pad.npz')))
        p,R=a['p'],a['rot']
    else:
        p,R=motion(ts,file)
        np.savez(work/(file+'_pad.npz'),p=p,rot=R)
    p=CubicSpline(ts,p)(t)
    rot=CubicSpline(ts,R)(t)
    spin=Rotation.from_matrix((rot@np.swapaxes(np.roll(rot,1,axis=0),2,3)).reshape(-1,3,3)).as_rotvec().reshape(-1,3,3)/dt
    spin[0]=0.
    forces=np.zeros((len(t),4))
    forces[(t>14.87)&(t<15.05),0]=.45
    c=Cutter(dt,tp.C0,tp.B0,p[0],mass,mu)
    z=c.batch(p,spin,forces)
    sel=(t>=11.56)&(t<=18.27)
    if save:np.savez(work/(file+'_dyn.npz'),tool=z,t=t,p=p)
    print('normal',z[sel,13:16].min(0),z[sel,13:16].max(0),'slip',z[sel,19:22].sum(0)*dt,'offset',abs(z[sel,27:30]).max(0)*1000)
    if detail:
        for ti in [11.5,11.56,11.67,12.,13.8,14.7,14.95,15.12,15.3,16.,17.,18.2,18.27,18.4,19.3]:
            i=np.argmin(abs(t-ti))
            v=z[i];C,R,a,*_=route(ti-lift_time)
            b=v[3:12].reshape(3,3)
            print(ti, v[13:16].round(2),'table',round(v[22],2),'a',round(v[12],4),'err',((v[:3]-C)@R*1000).round(2),'tilt',Rotation.from_matrix(R.T@b).as_rotvec().round(4))
    return t,p,z
if __name__=='__main__':
    optimize()
    trial()

