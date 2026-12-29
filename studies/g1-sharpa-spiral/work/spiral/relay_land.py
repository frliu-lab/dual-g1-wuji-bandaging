"""Two-clock local reel set-down screening. No branch is an acceptance run.

Run one worker per frequency. Requests live in relay/land/<name>.in.json.
Submit with submit(name, params), collect with pair(name). The worker
does not change solver gains until the selected prefix has been restored.
"""
import argparse
import json
import os
import re
import time
import zipfile
import numpy as np
from relay_cut import _build, _branch, Snapshot
from relay_plan import OUT, FEED, config

ROOT=OUT/'land'
ROOT.mkdir(exist_ok=True)
START=23.14
STOP=24.70
OPTIONS=('set_down','set_clear','place_trim','place_rise','level_deg')
RATES=(2000,4000)


def path(name,suffix):
    if not re.fullmatch('[a-zA-Z0-9_-]+',name):
        raise ValueError('invalid trial name')
    return ROOT/f'{name}.{suffix}.json'


def write(p, data, replace=True):
    tmp=p.with_suffix('.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False),encoding='utf-8')
    if replace:
        tmp.replace(p)
    else:
        tmp.rename(p)


def parameters(params):
    if not isinstance(params,dict) or any(key not in OPTIONS for key in params):
        raise ValueError('invalid landing parameters')
    result={k:float(v) for k,v in params.items()}
    if not all(np.isfinite(v) for v in result.values()):
        raise ValueError('nonfinite setting')
    return result


def submit(name,params,stop=STOP):
    p=path(name,'in')
    if p.exists():
        raise FileExistsError(p)
    write(p,dict(params=parameters(params),stop=float(stop)),False)
    return p


def _endpoints(tool):
    mat=tool[:,3:12].reshape(-1,3,3)
    angle=tool[:,12:13]
    axis=np.sin(angle)*mat[:,:,0]+np.cos(angle)*mat[:,:,1]
    pt=tool[:,:3]
    return np.stack([pt,pt+.17*mat[:,:,1],pt+.17*axis],1)


def pair(name):
    files=[path(name,hz) for hz in RATES]
    if not all(p.exists() for p in files):
        return None
    a,b=[json.loads(p.read_text()) for p in files]
    if 'error' in a or 'error' in b:
        return dict(integrity=False,errors=[row.get('error') for row in (a,b)])
    if a['params']!=b['params'] or a['stop']!=b['stop']:
        raise ValueError('mismatched clocks')
    x,y=[np.asarray(row.pop('x')) for row in (a,b)]
    u,v=[np.asarray(row.pop('tool')) for row in (a,b)]
    delta=1000.*np.linalg.norm(x-y,axis=1)
    tool=1000.*np.linalg.norm(u-v,axis=2)
    return dict(params=a['params'],max_reel_delta_mm=float(delta.max()),
                max_tool_delta_mm=float(tool.max()),peak_s=float(START+delta.argmax()/500),
                integrity=a['integrity'] and b['integrity'],
                end_mm=float(delta[-1]),coarse=a,fine=b)


class Window:
    def __init__(self,hz,loaded=None):
        if hz not in RATES:
            raise ValueError('clock')
        self.hz=hz
        if loaded is None:
            s,b,lib=_build()
            s['_relay_start']=START
            state=s['simulate'](dt=1/hz,save='',**config('rly2'))
        else:
            s,b,lib,state=loaded
        if (not state or abs(state['time_s']-17.54)>1e-8 or state['blade']!=11
                or state['seam']!=55 or state['fouls'] or state['lost']):
            raise RuntimeError('failed before landing')
        self.state=state
        self.lib=lib
        self.gain=state['support_loop']
        self.base={k:float(getattr(self.gain,k)) for k in OPTIONS}
        self.branch=_branch(s,state,b)
        self.snap=Snapshot(state,lib)
        self.ctrl=state['drive'].controller
        self.qp=self.ctrl.qpinfo.copy()
        d,plan=s['d'],state['plan']
        self.extra=[]
        for arr in (self.ctrl.wlog[state['j']:],state['cmc_history'][state['j']-state['warm']:],
                    d.qpos,d.qvel,d.mocap_pos,d.mocap_quat,plan.qpos,plan.qvel,s['m'].geom_size):
            self.extra.append((arr,arr.copy()))
        self.first=len(state['logs'])
        if self.first!=round(START*500):
            raise RuntimeError('bad prefix clock')

    def eval(self,params,stop=STOP):
        values={**self.base,**parameters(params)}
        if not 24.20<=stop<=32. or abs(stop*500-round(stop*500))>1e-7:
            raise ValueError('stop must lie on the 500 Hz clock between 24.20 and 32')
        self.snap.reset()
        self.ctrl.qpinfo.clear()
        self.ctrl.qpinfo.update(self.qp)
        for arr,ref in self.extra:
            arr[...]=ref
        for k,v in values.items():
            setattr(self.gain,k,v)
        last=self.state['warm']+round(stop*self.hz)+1
        cut,start,blade,seam,lost,checks=self.branch(self.state,last)
        if (checks!=last or self.ctrl.steps!=last or blade!=11 or seam!=55
                or len(self.state['logs'])!=round(stop*500)+1):
            raise RuntimeError('incomplete landing')
        logs=self.state['logs'][self.first:]
        x=np.array([r[1] for r in logs])
        tool=_endpoints(np.asarray(self.state['carry'][self.first:]))
        seat=np.asarray(self.state['seat_history'])
        sample=(seat[:,0]>=24.05-1e-8)&(seat[:,0]<=24.16+1e-8)
        on=np.flatnonzero(seat[:,1]>.001)
        i=round((24.1-START)*500)
        fouls=len(self.state['fouls'])
        anchored=int(self.lib.anchored())
        return dict(params=values,hz=self.hz,stop=stop,
                    stand_min_N=float(seat[sample,1].min()),
                    first_stand_s=float(seat[on[0],0]) if len(on) else None,
                    zero_stand_ms=float((seat[sample,1]<=.001).sum()*1000/self.hz),
                    max_drop_mm=float((x[i,2]-x[i:,2].min())*1000),
                    peak_vz=float(abs(seat[:,3]).max()),collisions=fouls,lost=int(lost),
                    anchored=anchored,integrity=bool(not fouls and not lost and anchored>=9),
                    x=x.tolist(),tool=tool.tolist())

    def verify(self):
        filename=FEED/('rly2'+('Half' if self.hz==4000 else '')+'.npz')
        with np.load(filename) as z:
            for key,arr in (('x',[r[1] for r in self.state['logs']]),
                            ('q',[r[3] for r in self.state['logs']]),
                            ('tool',self.state['carry']),('seat_history',self.state['seat_history']),
                            ('tension',[r[6] for r in self.state['logs']]),
                            ('body_q',[r[0] for r in self.ctrl.frames]),
                            ('web',self.state['sheets']),('wbc_updates',self.ctrl.updates)):
                np.testing.assert_array_equal(arr,z[key][:len(arr)],err_msg=key)


def serve(hz,loaded=None):
    w=Window(hz,loaded)
    print('worker ready',hz,w.base,flush=True)
    write(path('ready',hz),dict(pid=os.getpid(),hz=hz,params=w.base))
    while not path('exit',hz).exists():
        priority={'base.in.json':0,'rly3.in.json':1}
        requests=sorted(ROOT.glob('*.in.json'),key=lambda p:(priority.get(p.name,2),p.stat().st_mtime_ns))
        for request in requests:
            name=request.name[:-8]
            out=path(name,hz)
            if out.exists():
                continue
            print('begin',name,flush=True)
            try:
                data=json.loads(request.read_text(encoding='utf-8-sig'))
                result=w.eval(data['params'],data.get('stop',STOP))
                if name=='base' or data.get('verify',False):
                    try:
                        w.verify()
                        result['exact']=True
                    except (FileNotFoundError, zipfile.BadZipFile):
                        result['exact']=None
                write(out,result)
            except Exception as exc:
                write(out,dict(error=repr(exc)))
            print('finished',out.name,flush=True)
            break
        else:
            time.sleep(.3)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hz',type=int,choices=RATES)
    serve(p.parse_args().hz)
