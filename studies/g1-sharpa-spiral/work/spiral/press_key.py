from bare_start import *
Fend=np.array([radial(np.deg2rad(565)),axis,radial(np.deg2rad(655))])
# End effector uses the right index to depress a spring-return key.
key=np.array([-.101,-.215,-.090])
def panel(x):return center+x@Fend
def press_path():
    q0=ref[-1].copy()
    x=reels[-1]
    pose(q0,x)
    start=(tips()[0,1]-center)@Fend.T
    knots=[0,.32,.56,.84,1.46,1.72,2.04,2.32]
    point=[start,key+[-.051,0,0],key+[-.022,0,0],key+[-.0055,0,0]]
    path=PchipInterpolator(knots,np.array(point+point[::-1]))
    q=q0.copy()
    qs=[]
    for k in range(59):
        a=k*.04
        target=panel(path(a))
        for _ in range(8):
            pose(q,x)
            J=pointjac(bodies[0,1],tips()[0,1])
            C,f=avoid(.00045)
            W=np.diag(np.r_[np.ones(7)*.002,np.ones(22)*.007,np.ones(29)*.2])
            dq=qp(np.vstack([J,W]),np.r_[target-tips()[0,1],W@(q0-q)],C,f,q,.08)
            q+=.84*dq
        qs.append(q.copy())
    qs=np.array(qs)
    qs[:,29:]=q0[29:]
    print('return',abs(qs[-1]-q0).max(),'vel',abs(np.diff(qs,axis=0)).max()*25)
    qs[-1]=q0
    for k in [0,8,14,21,36,56]:
        pose(qs[k],x)
        print(k,np.round(((tips()[0]-center)@Fend.T-key)*1000,2))
    np.savez(dest/'press.npz',q=qs)
if __name__=='__main__':press_path()

