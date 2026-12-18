"""Small physically simulated trials and independent hand checks."""
from feed_sim import *
from pathlib import Path
import sys
def report(key,z):
    f=z['fn']
    mask=f>.5
    n=len(f)
    overlaps=np.flatnonzero(np.diff(np.r_[False,f.min(1)>.8,False])).reshape(-1,2)
    delta=np.abs(z['h']-axial.ravel()*.001)*1e3
    gap=np.linalg.norm(z['x']-z['logkey'][:,3:6],axis=1)*1000
    stats=z['force_stats']
    print(key,'s',n/500,'ax',round(float(delta[mask].max(initial=0)),3),'err',round(float(gap.max()),3),'overlap',np.diff(overlaps,axis=1).ravel()*2,'tension',np.round([z['tension_low'],z['tension_high'],z['peak_norm'],z['peak_t']],4),'bad',int(z['bad_pairs']),'bonds',int(np.sum(z['bonds'][-1,55]>=0)),flush=True)
def check(key,z,grid=5,hz=10,begin=5.6,end=15.1):
    import hand_tool
    n=len(z['t'])
    m0=m;d0=d
    old=m.geom_size[arm,0]
    q=[]
    for k in range(int(round(begin*hz)),min(int(np.floor(end*hz))+1,(n-1)//(500//hz)+1)):
        j=k*(500//hz)
        d.qpos[:]=z['body_q'][j]
        mj.mj_fwdPosition(m,d)
        last=(0.,'-',k/hz)
        for side in ['left','right']:
            for name,b,kind,p,N,gap in hand_tool.closest(m,d,z['web'][j//5],z['rows'][j//5],z['logkey'][j,2],side,grid):
                last=max(last,(-gap*1000.,name,k/hz))
        q.append(last)
    a=np.array([r[0] for r in q])
    print(key,'web',len(q),np.sum(a>0),np.sum(a>1),round(float(a.sum()),2),sorted(q,reverse=True)[:3],flush=True)
if __name__=='__main__':
    name=sys.argv[1];opt=json.loads(sys.argv[2]) if len(sys.argv)>2 else None
    if opt is not None:z=simulate(save=name,**opt)
    else:z=dict(np.load(work/(name+'.npz')))
    report(name,z)
    if len(sys.argv)<4:check(name,z)

