"""Local force screening, never a replacement for a fresh paired simulation.

The first step of the replay is at 20.480 s on the full recording clock.
cut_time follows nip_sim (the winding clock). cut_time_s includes the
5.6 s preparatory segment. Only closure parameters inactive at the
snapshot may vary. Use one window per process, with no concurrent solver.
"""
import argparse
import types
import numpy as np
from occl_window import Snapshot
from occl_plan import HERE, FEED, config

START, STOP = 20.480, 20.680
OPTIONS = ('cut_draw', 'cut_finish', 'finish_draw')


def _build():
    # Keep the solver edits local to these dictionaries, including the
    # diagnostic textile module. Nothing is registered in sys.modules.
    cloth = types.ModuleType('_occl_model')
    src = (HERE/'nipcloth.py').read_text(encoding='utf-8-sig')
    if src.count('nip5.dll') != 1:
        raise ValueError('unrecognized textile loader')
    exec(compile(src.replace('nip5.dll','occl_cloth.dll'), 'relay_fabric', 'exec'),
         cloth.__dict__)
    src = (HERE/'nip_sim.py').read_text(encoding='utf-8-sig')
    lines = []
    for line in src.splitlines(keepends=True):
        if line.lstrip().startswith('from nipcloth import '):
            names = line.split('from nipcloth import ',1)[1].strip().split(',')
            indent = line[:len(line)-len(line.lstrip())]
            line = ''.join(f'{indent}{s.strip()}=_relay_cloth.{s.strip()}\n' for s in names)
        lines.append(line)
    source = ''.join(lines)
    loop = '    for j,(time_s,k,q) in enumerate(zip(times,grid,nom)):\n'
    marker = "    if not logs:raise RuntimeError"
    if source.count(loop)!=1 or source.count(marker)!=1:
        raise ValueError('unrecognized simulation loop')
    prefix, rest = source.split(loop)
    body = rest.split(marker)[0]
    scope = {'__name__':'_relay_cut', '__file__':str(HERE/'nip_sim.py'),
             '_relay_cloth':cloth, '_relay_start':START}
    checkpoint = '        if j==warm+round(_relay_start/dt):return locals().copy()\n'
    exec(compile(prefix + loop + checkpoint + body, 'relay_prefix', 'exec'), scope)
    return scope, body, cloth.lib


def _branch(scope, state, body):
    keys = sorted(k for k in state if k.isidentifier() and k!='_')
    init = ''.join(f'    {key}=_initial[{key!r}]\n' for key in keys)
    src = ('def branch(_initial,_stop):\n'+init+
           '    for j in range(j,_stop):\n'
           '        time_s,k,q=times[j],grid[j],nom[j]\n'+body+
           '    else:\n'
           '        return cut_time,start_cut,blade,seam,lost,ncheck\n'
           '    raise RuntimeError(f"early exit from control branch at {time_s+pre:.6f}")\n')
    exec(compile(src,'relay_closure','exec'), scope)
    return scope['branch']


class Window:
    def __init__(self, config_dict, hz):
        if hz not in (2000,4000):
            raise ValueError('expected 2000 or 4000 Hz')
        cfg = dict(config_dict)
        if not cfg.get('inspect',True) or any(k in cfg for k in
                ('save','dt','pickup_review','unload_review','winding_review')):
            raise ValueError('requires collision checks and no external callbacks')
        self.hz = int(hz)
        scope, body, lib = _build()
        state = scope['simulate'](dt=1/self.hz, save='', **cfg)
        if state is None or state['strip'] is None or state['blade'] or state['seam']!=-1:
            raise RuntimeError('expected intact fabric before cut')
        self.pre = scope['pre']
        if abs(state['time_s']-14.88)>1e-8 or state['fouls'] or state['lost']:
            raise RuntimeError('incomplete or invalid prefix')
        self.state = state
        self.gain = state['support_loop']
        self.base = {key:float(getattr(self.gain,key)) for key in OPTIONS}
        self.run = _branch(scope,state,body)
        self.stop = state['warm']+round(STOP*self.hz)+1
        if self.stop>len(state['times']):
            raise ValueError('truncated nominal trajectory')
        self.snap = Snapshot(state,lib)
        # Snapshot skips large reference tables. Also restore the actual
        # overwritten history slices, global pose buffers and nested QP map.
        self.controller = state['drive'].controller
        self.qpinfo = self.controller.qpinfo.copy()
        d, plan = scope['d'], state['plan']
        self.extra = []
        for arr in (self.controller.wlog[state['j']:self.stop],
                    state['cmc_history'][state['j']-state['warm']:self.stop-state['warm']],
                    d.qpos,d.qvel,d.mocap_pos,d.mocap_quat,plan.qpos,plan.qvel,
                    scope['m'].geom_size):
            self.extra.append((arr,arr.copy()))
        self.lib = lib
        self.first = len(state['uncut_projection'])

    def _parameters(self, params):
        if any(k not in OPTIONS for k in params):
            raise ValueError('only cut_draw, cut_finish and finish_draw may branch')
        data = {**self.base, **{k:float(v) for k,v in params.items()}}
        draw, final, finish = [data[k] for k in OPTIONS]
        hold = self.gain.cut_hold
        if not (0<=draw and 0<=final<=min(draw,.45) and 0<=finish<=.25
                and 0<=hold and draw+hold+finish<=2.5):
            raise ValueError('invalid closure travel in mm')
        return data

    def eval(self, params):
        values = self._parameters(params)
        self.snap.reset()
        self.controller.qpinfo.clear()
        self.controller.qpinfo.update(self.qpinfo)
        for target,original in self.extra:
            target[...] = original
        for name,value in values.items():
            setattr(self.gain,name,value)
        cut, start, blade, seam, lost, checks = self.run(self.state,self.stop)
        samples = np.asarray(self.state['uncut_projection'])
        expected = round((cut-7.96)*self.hz)
        if (not 0<=start<cut or blade!=11 or seam!=55 or checks!=self.stop
                or self.controller.steps!=self.stop or len(samples)!=expected
                or expected<=self.first or not np.isfinite(samples).all()):
            raise RuntimeError('incomplete cut or missing samples')
        anchored = int(self.lib.anchored())
        fouls = len(self.state['fouls'])
        return dict(min_N=float(samples.min()),cut_time=float(cut),
                    cut_time_s=float(cut+self.pre),start_cut=float(start),
                    window_min_N=float(samples[self.first:].min()),
                    min_time_s=float(7.96+self.pre+samples.argmin()/self.hz),
                    samples=len(samples),seam=int(seam),anchored=anchored,
                    collisions=fouls,lost=int(lost),integrity=bool(
                        anchored>=9 and not fouls and not lost and samples.min()>0))


def check(hz=2000):
    w = Window(config('ors5'),hz)
    print('prefix ready',w.base,flush=True)
    a = w.eval({})
    print('baseline',a,flush=True)
    b = w.eval(dict(cut_draw=.652,cut_finish=.122,finish_draw=.209))
    print('perturbed',b,flush=True)
    again = w.eval({})
    if again!=a or b==a:
        raise AssertionError((a,b,again))
    with np.load(FEED/('ors5'+('Half' if hz==4000 else '')+'.npz')) as z:
        np.testing.assert_array_equal(a['cut_time'],z['cut_time'])
        np.testing.assert_array_equal(a['start_cut'],z['start_cut'])
        np.testing.assert_array_equal(w.state['uncut_projection'],z['uncut_projection'])
        for key,arr in (('q',[row[3] for row in w.state['logs']]),
                        ('tension',[row[6] for row in w.state['logs']]),
                        ('web',w.state['sheets']),('trace',w.state['trace']),
                        ('body_q',[row[0] for row in w.controller.frames]),
                        ('wbc_updates',w.controller.updates)):
            np.testing.assert_array_equal(arr,z[key][:len(arr)],err_msg=key)
    print('exact ors5 replay and repeat',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('hz',type=int,nargs='?',default=2000)
    check(parser.parse_args().hz)
