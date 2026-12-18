from snips import *
from scipy.spatial.transform import Slerp
from scipy.ndimage import gaussian_filter1d
B0=Rotation.from_rotvec([0.,0.,1.2]).as_matrix()
centre0=np.array([.386,-.205,table+.026])
C0=centre0-B0@np.array([.063,-.074,0])
def pads(a,space=0):
    # Sliding pads on the spring handles. The fingers close across the gap.
    inward=.063*np.cos(a)-.073*np.sin(a)-.015-space
    return np.array([[.101+space,-.079,0],[inward,-.067,0],[inward,-.091,0]])
def route(x):
    # x in seconds from pickup
    travel=[0.,.64,1.45,2.12,3.10]
    behind=pivot-axis*.161
    knots=[C0,C0+upZ*.099,[.299,-.227,.887],behind,pivot]
    e=x if x<=3.1 else 3.1 if x<3.61 else max(0.,6.71-x)
    u=smooth5((e-.2)/1.79)
    R=Rotation.from_rotvec(Rotation.from_matrix(Bcut@B0.T).as_rotvec()*u).as_matrix()@B0
    if e<2.12:p=linepath(e,travel[:4],knots[:4])
    else:p=behind+axis*.161*smooth5((e-2.12)/.98)
    angle=jaw*(1-smooth5((x-3.15)/.40)+smooth5((x-4.65)/.55))
    space=.014*max(smooth5(-x/.32),smooth5((x-6.71)/.32))
    approach=.10*max(smooth5((-x-.32)/.60),smooth5((x-7.03)/.60))
    return p,R,angle,space,approach
def solvepath():
    guess=ref[0].copy()
    pos=reels[-1]+shift
    start=-.96
    q=guess.copy()
    physical(q,pos,axis)
    l=tips()[0].copy()
    p,R,a,space,h=route(start)
    for k in range(32):
        u=smooth5(k/31)
        e=stepik(q,(1-u)*l+u*(p+pads(a,space)@R.T+upZ*h),False,guess,pos,axis,6)
    print('start',e,q[:7].round(2))
    seq=[];bad=[];err=[];clear=[]
    for k,x in enumerate(np.arange(-24,193)/25):
        p,R,a,space,h=route(x)
        goal=p+pads(a,space)@R.T+upZ*h
        e=stepik(q,goal,False,guess,pos,axis,9,.00032)
        if k%15==0:print(round(x,3),round(e,3),q[:7].round(1))
        err.append(e)
        for c in d.contact:
            if c.dist<0 and check(c):bad.append((-c.dist*1e3,k,*[label(g) for g in c.geom]))
        for g in range(m.ngeom):
            if m.geom_contype[g] and label(g).startswith('right_') and d.geom_xpos[g,0]>.17:
                clear.append((round(1000*(d.geom_xpos[g,2]-table-m.geom_rbound[g]),1),k,label(g)))
        seq.append(q.copy())
    print('max',max(err),np.argmax(err),'bad',len(bad),max(bad,default=0),'low',min(clear),'speed',abs(np.diff(seq,axis=0)).max()*25)
    np.savez(work/'snip.npz',q=seq)
if __name__=='__main__':solvepath()

