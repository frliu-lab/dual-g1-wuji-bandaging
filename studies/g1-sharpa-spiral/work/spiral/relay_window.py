"""Fast local controller design. Never used to generate accepted simulation logs.

Build the diagnostic textile with zig cc -O3 -fno-math-errno -shared
occl_cloth.c -o occl_cloth.dll. The solver loop below is sourced from the
project's own nip_sim.py, with only its iteration range changed. A complete
fresh simulation in the original engine is mandatory after screening.
"""
import ctypes as ct
import sys
import types
import numpy as np
from auto_plan import HERE,FEED,config as old_config
OUT=FEED.parent/'relay'
OUT.mkdir(exist_ok=True)
START=6.280


def engine():
    cloth=types.ModuleType('_occl_model')
    src=(HERE/'nipcloth.py').read_text(encoding='utf-8-sig')
    exec(compile(src.replace('nip5.dll','occl_cloth.dll'),'occl_model','exec'),cloth.__dict__)
    sys.modules[cloth.__name__]=cloth
    src=(HERE/'nip_sim.py').read_text(encoding='utf-8-sig')
    src=src.replace('from nipcloth import','from _occl_model import')
    loop='    for j,(time_s,k,q) in enumerate(zip(times,grid,nom)):\n'
    assert src.count(loop)==1
    prefix,rest=src.split(loop)
    body=rest.split("    if not logs:raise RuntimeError")[0]
    scope={'__name__':'_occl_prefix','__file__':str(HERE/'nip_sim.py')}
    cutoff='        if j==warm+round((5.60+6.28)/dt):return locals().copy()\n'
    exec(compile(prefix+loop+cutoff+body,'occl_prefix','exec'),scope)
    return scope,body,cloth.lib


class Snapshot:
    def __init__(self,state,lib):
        # Keep immutable spline tables in place. Restore mutable buffers
        # preserving aliases and truncate output-only histories on each trial.
        self.arrays=[]
        self.objects=[]
        self.lists=[]
        seen=set()
        def remember(x):
            if id(x) in seen:return
            seen.add(id(x))
            if isinstance(x,np.ndarray):
                if x.flags.writeable and x.size<150000:self.arrays.append((x,x.copy()))
            elif isinstance(x,list):
                self.lists.append((x,len(x)))
            elif isinstance(x,dict):
                for v in x.values():remember(v)
            elif type(x).__module__ in ('wbc_balance','wbc_drive','winding_support','_occl_model',
                    'ash_feed','feather_thumb','touchshear','finger_dynamics'):
                self.objects.append((x,vars(x).copy()))
                for v in vars(x).values():remember(v)
        remember(state)
        self.buf=ct.create_string_buffer(4000000)
        self.copy=lib.experiment_state
        self.copy.argtypes=[ct.c_void_p,ct.c_int]
        self.size=self.copy(self.buf,0)
        if not 0<self.size<=len(self.buf):raise ValueError('state size')

    def reset(self):
        if self.copy(self.buf,1)!=self.size:raise ValueError('restore size')
        for x,v in self.objects:
            x.__dict__.clear()
            x.__dict__.update(v)
        for x,n in self.lists:del x[n:]
        for x,v in self.arrays:x[...]=v


class Window:
    def __init__(self,cfg,hz):
        self.hz=hz
        scope,body,lib=engine()
        state=scope['simulate'](dt=1/hz,save='',**cfg)
        if 'X' not in state:raise ValueError('failed before approach')
        self.state=state
        self.snap=Snapshot(state,lib)
        keys=sorted(name for name in state if name.isidentifier() and name!='_')
        init=''.join('    '+k+'=_initial['+repr(k)+']\n' for k in keys)
        trial=('def branch(_initial,_stop):\n'+init+
               '    for j in range(j,_stop):\n        time_s,k,q=times[j],grid[j],nom[j]\n'+body+
               "    return j+1==_stop\n")
        exec(compile(trial,'occl_test_window','exec'),scope)
        self.run=scope['branch']
        self.gap=state['release_trace'][-round(.002*hz)][3]
        self.first=len(state['fourth_left'])
        self.j0=state['j']
        self.gain=state['support_loop']
        self.pad=state.get('pad_params')
        self.modifiers={name:state[name] for name in ('cushion_speed','cushion_lead_ms','index_yield','approach_predict_ms')}

    def eval(self,params,stop=6.431):
        self.snap.reset()
        params=dict(params)
        if self.pad:
            from relay_servo import KEYS,parse
            if 'travel' in params or 'buffer' in params:
                lo,hi,x,y=self.pad
                m=params.pop('travel',0.),params.pop('buffer',0.)
                self.state['pad_params']=(lo,hi,x[:5]+m,y[:5]+m)
            elif 'pad_servo' in params:
                self.state['pad_params']=parse(params.pop('pad_servo'))
            elif any(k in params for k in KEYS):
                values=[params.pop(k,0.) for k in KEYS]
                self.state['pad_params']=parse(','.join(map(str,[.73,.77]+values*2)))
            else:self.state['pad_params']=self.pad
        for option,value in self.modifiers.items():
            self.state[option]=params.pop(option,value)
        for k,v in params.items():
            if k not in ('late_onset','arrival_gate','arrival_trim','late_middle','late_arrival','late_thumb',
                 'close_gain','close_middle','seat_opposition','seat_cushion','seat_rise_ms','rise_lag_ms',
                 'seat_follow','late_return_ms','close_limit','pad_ease','return_ms','mid_brake'):
                raise ValueError('parameter not supported by window')
            if k=='mid_brake':raise ValueError('control precedes the saved state')
            setattr(self.gain,k,v)
        if not self.run(self.state,self.j0+round((stop-START)*self.hz)):
            raise RuntimeError('short run')
        q=np.asarray(self.state['fourth_left'])
        trace=np.asarray(self.state['release_trace'][-(len(q)-self.first):])
        jerk=np.abs(np.diff(q,n=3,axis=0))*float(self.hz)**3
        t=11.68+(np.arange(len(jerk))+1.5)/self.hz
        stages=[float(jerk[(t>=a)&(t<b)].max(initial=0.)) for a,b in
                ((11.7,11.91),(11.91,11.94),(11.94,12.02),(12.02,12.7))]
        ix=np.flatnonzero(trace[:,1]>0)
        if not len(ix):return dict(peak=1.e8,force=50.,impulse=50.,stages=stages)
        i=ix[0]
        valid=(np.diff(ix)==1).all() and not self.state['fouls']
        mx=np.unravel_index(jerk.argmax(),jerk.shape)
        return dict(peak=max(stages) if valid else 1.e8,stages=stages,force=float(trace[i,1]),
            joint=int(mx[1]),time_s=float(t[mx[0]]),
            impulse=float(trace[i:i+self.hz//50,1].sum()*1000/self.hz),
            early=float(trace[i:i+self.hz//100,1].sum()*1000/self.hz),
            gap=float(self.state['release_trace'][round(6.282*self.hz)][3]),
            touch=float(i/self.hz+11.88),min_N=float(self.state['force_stats'][-1][1]))


def check(hz):
    w=Window(old_config('avx41'),hz)
    a=w.eval({})
    w.eval(dict(arrival_trim=.76,late_middle=-.07))
    b=w.eval({})
    print('first',a,'repeat',a==b,flush=True)
    suffix='Half' if hz==4000 else ''
    with np.load(FEED/('avx41'+suffix+'.npz')) as z:
        q=np.asarray(w.state['fourth_left'])
        exact=z['fourth_left'][:len(q)]
        print('discrepancy',abs(q-exact).max(),abs(q[:w.first]-exact[:w.first]).max(),flush=True)
        np.testing.assert_array_equal(q,exact)
    assert a==b

if __name__=='__main__':check(int(sys.argv[1]))
