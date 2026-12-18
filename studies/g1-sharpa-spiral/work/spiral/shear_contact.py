"""Quasistatic three-pad reconstruction of the hand-held spring shears."""
from hands import *
lift_time=11.56
def recover(P):
    # Body Y axis follows the two moving grip contacts. The rigid handle
    # separation encodes the angle of the sliding finger saddle.
    mid=(P[1]+P[2])*.5
    y=unit(P[1]-P[2]); x0=P[0]-mid
    x=unit(x0-(x0@y)*y);z=np.cross(x,y)
    R=np.column_stack([x,y,z])
    spread=x0@x
    a=np.arccos(np.clip((.116-spread)/np.hypot(.063,.073),-1,1))-np.arctan2(.073,.063)
    C=P[0]-R@np.array([.101,-.079,0])
    return C,R,a,spread
def toolpose(t,P):
    c,R,a,dist=recover(P)
    if t<lift_time-1.e-9 or t>lift_time+6.71+1.e-9:
        return tp.C0,tp.B0,jaw,False
    return c,R,np.clip(a,0,jaw),True
def snip(C,R,a,web,swept):
    # Test material segments against the plane swept by the moving cutting edge.
    w=(web[53:55]-C)@R
    v=w[1]-w[0]
    f=-w[0,:,2]/np.where(abs(v[:,2])>1.e-9,v[:,2],1e-9)
    inter=w[0]+v*f[:,None]
    moving=inter[:,1]*np.tan(a)
    crossed=(f>=0)&(f<=1)&(inter[:,1]>.007)&(inter[:,1]<.170)&(inter[:,0]>=0)&(inter[:,0]>=moving)
    while swept<11 and crossed[int(swept)]:swept+=1
    return swept
def digits(q):
    d.qpos[qidx]=q;mj.mj_kinematics(m,d)
    return d.xpos[bodies[0]]+np.einsum('ijk,ik->ij',d.xmat[bodies[0]].reshape(-1,3,3),m.geom_pos[padids[0]])
def trajectory(t):
    path=np.load(work/'manual_grip.npz')
    start=8.
    ans=CubicSpline(np.arange(66),path['reach'][:,:29])(np.clip((t-start)*25,0,65))
    go=t>10.6
    ans[go]=CubicSpline(np.arange(217),path['q'][:,:29])(np.clip((t[go]-lift_time)*25+24,0,216))
    return ans
def sample():
    t=np.arange(1156,1828)/100
    qs=trajectory(t)
    x=ref[-1].copy()
    E=[];angles=[];gap=[];low=[]
    for ti,q in zip(t,qs):
        x[:29]=q
        C,R,a,_=toolpose(ti,digits(x))
        target,B,ang,*_=route(ti-lift_time)
        E.append([np.linalg.norm(C-target),np.linalg.norm(C+.17*R[:,1]-target-.17*B[:,1])])
        angles.append(abs(a-ang))
        for p in [C,C+.171*R[:,1],C+.171*(R[:,1]*np.cos(a)+R[:,0]*np.sin(a))]:
            low.append((1000*(p[2]-table),ti))
        for l in np.linspace(.0,.17,24):
            r=C+l*R[:,1]-center
            gap.append((1000*(np.linalg.norm(r-axis*(r@axis))-.046),ti))
    print('peak',np.max(E,axis=0)*1000,max(angles),'min blade clearance',min(gap),min(low))
if __name__=='__main__':sample()

