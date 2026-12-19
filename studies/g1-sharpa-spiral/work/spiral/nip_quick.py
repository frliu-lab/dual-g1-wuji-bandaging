"""Triage the two thumb transfers before the exhaustive regression tests."""
from nip_exact import Links,work,m,d,mj,np
from nip_surface import surface
from wbc_check import metrics
import sys,zipfile
hands=[Links('left'),Links('right')]
for key in sys.argv[1:]:
    path=work/(key+'.npz')
    if not zipfile.is_zipfile(path):continue
    with np.load(path) as src:
        z={k:src[k] for k in ('web','body_q','logkey','rows','x','axis','refine','force_stats','bad_pairs','limits_hit','max_loaded_axial_mm')}
        t=z['force_stats']
        gates=[]
        if len(z['web'])==3201:
            gates=[k for k,v in metrics(dict(src))['gates'].items() if not v]
    print(key,len(z['body_q']),int(z['bad_pairs']),int(z['limits_hit']),np.round([z['max_loaded_axial_mm'],t[:,1].min(),t[t[:,1].argmin(),0],t[:,1].max()],5),gates,flush=True)
    for h in hands:
        for a in h.events.values(): a.clear()
    for k in np.r_[738:841,1150:1271]:
        if k>=len(z['web']):break
        d.qpos[:]=z['body_q'][k*5]
        mj.mj_fwdPosition(m,d)
        V,F=surface(z,k)
        lo,hi=V.min(0),V.max(0)
        for h in hands:h.check(k,V,F,lo,hi)
    print(key,{a.replace('_visual',''):(len(b),min(b),max(b)) for h in hands for a,b in h.events.items() if b},flush=True)
