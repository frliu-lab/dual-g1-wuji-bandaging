"""Process-local approach search. Read trial settings only from experiment JSON."""
from relay_window import Window,OUT
from relay_plan import config
import json,os,sys,time
from pathlib import Path
import numpy as np


def commit(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,allow_nan=False))
    temp.replace(path)


def serve(key,hz,slot=None):
    work=OUT/'probe'/((slot or key)+'_'+str(hz))
    work.mkdir(parents=True,exist_ok=True)
    start=time.time()
    ctl=Window(config(key),hz)
    a=ctl.eval({})
    b=ctl.eval({})
    if a!=b:raise ValueError('window drift')
    ref=ctl.state
    g=np.asarray(ref['release_trace'])[:,3]
    a.update(key=key,hz=hz,pre=g[np.rint(np.array([6.094,6.2,6.26,6.27,6.278,6.282])*hz).astype(int)].tolist(),
        previous_fouls=len(ref['fouls']),axial=float(ref['max_slip']*1000),
        min_tension=float(ref['min_tension']),s=time.time()-start)
    commit(work/'base.json',a)
    print(key,hz,a,flush=True)
    if a['previous_fouls'] or a['min_tension']<=0 or a['axial']>=5:return
    deadline=time.time()+2200
    while time.time()<deadline:
        if (work/'done').exists():return
        for request in sorted(work.glob('input*.json')):
            reply=work/('out'+request.stem[5:]+'.json')
            if reply.exists():continue
            tasks=json.loads(request.read_text(encoding='utf-8-sig'))
            results=[]
            for line in tasks:
                if (work/'done').exists():return
                try:results.append(ctl.eval(line['cfg'],line.get('stop',6.431)))
                except (ValueError,RuntimeError) as e:results.append(dict(error=str(e),peak=1.e9))
            commit(reply,results)
        time.sleep(.18)


if __name__=='__main__':
    serve(sys.argv[1],int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else None)
