"""Score short paired controller sweeps via isolated relay_probe workers."""
import json
import time
from pathlib import Path
import numpy as np
from relay_plan import OUT


def probe(key,hz,name,cfgs,stop=6.431):
    path=OUT/'probe'/(key+'_'+str(hz))
    packet=[dict(cfg=k,stop=stop) for k in cfgs]
    req=path/('input'+name+'.json')
    if req.exists():
        if json.loads(req.read_text())!=packet:raise ValueError('duplicate sweep')
    else:
        temp=req.with_suffix('.tmp')
        temp.write_text(json.dumps(packet))
        temp.replace(req)
    resp=path/('out'+name+'.json')
    deadline=time.time()+430.
    while not resp.exists():
        if (path/'done').exists() or time.time()>deadline:raise TimeoutError(str(resp))
        time.sleep(.15)
    return [(c,r) for c,r in zip(cfgs,json.loads(resp.read_text()),strict=True)]


def display(rows,n=5):
    for k,r in sorted(rows,key=lambda q:q[1]['peak'])[:n]:
        print(' '.join('%s=%.6g'%(x,y) for x,y in k.items()),'stage',
           np.round(r.get('stages',[])).astype(int).tolist(),
           'F',round(r.get('force',100.),4),'I',round(r.get('impulse',100),3),flush=True)
