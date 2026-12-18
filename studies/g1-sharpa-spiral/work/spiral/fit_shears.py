import tool_path as tp
from tool_path import *
def reset(angle,side=1,x=.34,y=-.22,z=.026):
    B=Rotation.from_rotvec([0.,0.,angle]).as_matrix()@np.diag([side,1,side])
    centre=np.array([x,y,table+z])
    tp.B0=B;tp.C0=centre-B@np.array([.063,-.074,0])
def fit(q,x,prior,it=6):
    p,R,a,space,h=route(x)
    goal=p+pads(a,space)@R.T+upZ*h
    return stepik(q,goal,False,prior,reels[-1]+shift,axis,it,.00024)
def evaluate(seq):
    err=[];low=[];bad=[];entry=[]
    for k,q in enumerate(seq):
        x=(k-24)/25
        p,R,a,space,h=route(x)
        goal=p+pads(a,space)@R.T+upZ*h
        physical(q,reels[-1]+shift,axis)
        err.append(np.linalg.norm(goal-tips()[0],axis=1).max()*1000)
        for c in d.contact:
            if check(c) and c.dist<0:bad.append((round(-c.dist*1e3,3),k,*[label(g) for g in c.geom]))
        for g in range(m.ngeom):
            if m.geom_contype[g] and label(g).startswith('right_') and d.geom_xpos[g,0]>.17:
                low.append((round(1000*(d.geom_xpos[g,2]-table-m.geom_size[g].min()),1),k,label(g)))
        entry.append((round((p[2]+min(R[2,1]*.171,R[2,0]*.063-R[2,1]*.074)-table)*1000,2),k))
    print('err',np.round([max(err),max(err[24:]),np.argmax(err)],3),'bad',len(bad),max(bad,default=0),'low',min(low,default=0),'tool',min(entry),'speed',round(abs(np.diff(seq,axis=0)).max()*25,2),flush=True)
def rev(seed):
    q=seed.copy()
    out=[]
    for i in range(102,-1,-1):
        x=(i-24)/25
        fit(q,x,ref[0])
        out.append(q.copy())
    return np.array(out[::-1])
if __name__=='__main__':
    seed=np.load(work/'snip.npz')['q'][102]
    for j,(a,b) in enumerate([(0,-1),(-.6,-1),(.6,-1),(1.2,1),(.6,1),(0,1)]):
        reset(a,b)
        seq=rev(seed)
        evaluate(seq)
        np.savez(work/f'rv{j}.npz',q=seq)

