"""Extra surface veto on all five 500 Hz phases including the 100 Hz frames."""
from pathlib import Path
import numpy as np
from nip_exact import Links,work,m,d,mj
from nip_surface import frame
import hashlib,json,sys

def audit(name,sample=False):
    path=work/(name+'.npz')
    with np.load(path) as f:
        b=f['body_q']
        x=f['x']
        a=f['axis']
        cut=f['logkey'][:,2]
        base=f['web']
        rows=f['rows']
        refine=int(f['refine'])
        extra=f['fine_nodes']
        fine=f['fine_rows']
    if len(b)!=16001 or len(fine)!=12800 or len(base)!=3201 or refine<4:raise ValueError(name)
    end=np.cumsum(fine+1)
    if len(extra)!=end[-1] or not np.isfinite(extra).all():raise ValueError('Missing dense data')
    hands=[Links(side) for side in ('left','right')]
    i=0
    for j in range(16001):
        if j%5==0:
            panel,n=base[j//5],int(rows[j//5])
        else:
            n=int(fine[i])
            panel=extra[end[i]-n-1:end[i]]
            i+=1
        if sample and not (3730<=j<=4100 or 5730<=j<=6360 or 13000<=j<=13400):continue
        d.qpos[:]=b[j]
        mj.mj_fwdPosition(m,d)
        V,F=frame(panel,n,int(cut[j]),x[j],a[j],refine)
        V=np.ascontiguousarray(V,dtype=np.float64)
        F=np.ascontiguousarray(F,dtype=np.int64)
        if not np.isfinite(V).all() or F.max()>=len(V) or F.min()<0:raise ValueError(j)
        lo,hi=V.min(0),V.max(0)
        for hand in hands:
            hand.check(j,V,F,lo,hi)
    report=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),samples=len(b),
                hz=500,extra=i,refine=refine,clear=True,hands={})
    for hand in hands:
        bad={str(k):v for k,v in hand.events.items() if v}
        report['hands'][hand.token]=dict(narrow=hand.narrow,crossings_by_link=bad)
        if bad:report['clear']=False
    if sample:
        print('partial check',name,report['hands'],flush=True)
        return
    (work/(name+'_dense.json')).write_text(json.dumps(report,indent=2))
    print(name,report,flush=True)
    if not report['clear']:raise SystemExit(2)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name!='--sample':audit(name,'--sample' in sys.argv)
