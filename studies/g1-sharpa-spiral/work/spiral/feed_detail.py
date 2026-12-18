"""Estimate signed depth at CGAL-positive timestamps, including between movie frames."""
import sys
import numpy as np
from feed_sim import work,m,d,mj
from feed_validate import digest,write,read
from hand_tool import closest

def detail(name,grid=30):
    path=work/(name+'.npz')
    sha=digest(path)
    summary={}
    with np.load(path) as z:
        body,web,rows,key=[z[k] for k in ('body_q','web','rows','logkey')]
    for side in ('left','right'):
        report=read(name+'_'+side)
        assert report['sha256']==sha and report['samples']==len(web)==3201
        steps=set(j for times in report['crossings_by_link'].values() for j in times)
        assert len(steps)==report['intersecting_samples']
        best={}
        for i in sorted(steps):
            j=5*i
            d.qpos[:]=body[j]
            mj.mj_fwdPosition(m,d)
            for link,_,_,_,_,gap in closest(m,d,web[i],rows[i],key[j,2],side,grid):
                if gap<0 and i in report['crossings_by_link'].get(link,[]):
                    depth=-1000*gap
                    if link not in best or depth>best[link]['depth_mm']:
                        best[link]=dict(depth_mm=float(depth),sample=int(i),elapsed_s=i*.01)
        summary[side]=dict(crossing_samples=len(steps),peak_by_link=best)
    write(name+'_detail',dict(sha256=sha,hz=100,grid=grid,estimates=summary))
    peak=max((p['depth_mm'] for v in summary.values() for p in v['peak_by_link'].values()),default=0.)
    print(name,'peak sampled depth',round(peak,4))
if __name__=='__main__':
    for tag in sys.argv[1:]:detail(tag)

