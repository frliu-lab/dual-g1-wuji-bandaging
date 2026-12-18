"""Offline narrow-phase screening of cloth variants on a recorded trajectory.

Interpolates the 500 Hz measured robot and reel states back to the solver
rate. The web is integrated from initial contact with the original substeps.
No controller is run and no force is fed back to the recorded trajectory.
Only an actual coupled rollout can validate a promising parameter set.

    python feed_replay.py --module dexcloth --save replay_pick7
    python feed_replay.py --end 14 --set density=9

Run separate DLL instances in separate processes, since the cloth kernel
stores its current trajectory in global state.
"""
from pathlib import Path
from importlib import import_module
from time import perf_counter
import argparse
import ctypes as ct
import json
import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from bare import m, padids, label
from scene import center, axis, front, up, out

DEFAULT = out/'dex'/'pick7.npz'
FOLDER = out/'feed'
PARAMETERS = dict(head=380., mesh=1., adhesion=85., probe=0., density=0.,
                  padding=.00045, guard=0., split=1.6, twist=75., tab=1.,
                  hem=60., soft_k=26., extra=.70, bend=.15)


def spheres(extra, mesh):
    """The same phalange and post-cut free-flap samples as dex_sim."""
    def samples(tags, offsets, prefix=''):
        ids = np.repeat([g for g in range(m.ngeom) if m.geom_contype[g]
                         and label(g).startswith(prefix) and label(g).endswith(tags)], len(offsets))
        dirs = Rotation.from_quat(np.roll(m.geom_quat[ids],-1,axis=1)).as_matrix()[:,:,2]
        shift = m.geom_size[ids,2]*np.resize(offsets,len(ids))
        return ids, m.geom_pos[ids]+dirs*shift[:,None]

    links = ('_DP','_MP','_PP')
    gg,x = samples(links+('_elastomer',),[-.4,.4])
    fine,y = samples(links,np.linspace(-.625,.625,5),'left_')
    radii = np.r_[extra*m.geom_size[gg,:2].mean(1)+.0005,
                  mesh*(m.geom_size[fine,:2].mean(1)+.00225)]
    loaded = radii.copy()
    loaded[len(gg):] = 0.
    if len(radii)>160:
        raise ValueError('Too many digit samples for the cloth kernel')
    ids = np.r_[padids.ravel(),gg,fine] if extra else padids.ravel()
    local = np.vstack((m.geom_pos[padids.ravel()],x,y)) if extra else m.geom_pos[ids]
    return m.geom_bodyid[ids],local,radii,loaded,len(fine) if extra else 0


def setup(module, p, configure):
    lib = module.lib
    lib.digits(0,None,None)
    lib.density(*[ct.c_double(p[k]) for k in ('density','padding','guard')])
    for fn,k in [('subdivide','split'),('twist_stiffness','twist'),('tab','tab'),
                 ('hem','hem'),('compliance','soft_k'),('setbend','bend'),('fix_head','head')]:
        getattr(lib,fn)(ct.c_double(p[k]))
    bid,local,radii,loaded,nfine = spheres(p['extra'],p['mesh'])
    lib.fine(nfine)
    if configure:
        configure(module)
    return bid,local,radii,loaded


def crossings(tool, web, blade):
    """Evaluate the moving blade against both current cloth rows."""
    w = (web[55:57]-tool[:3])@tool[3:12].reshape(3,3)
    v = w[1]-w[0]
    f = -w[0,:,2]/np.where(abs(v[:,2])>1.e-9,v[:,2],1e-9)
    inter = w[0]+v*f[:,None]
    x,y = inter[:,:2].T
    hit = (f>=0)&(f<=1)&(y>.007)&(y<.170)&(x>=0)&(x>=y*np.tan(tool[12]))
    while blade<11 and hit[blade]:
        blade += 1
    return blade


def discrepancy(z, ref):
    """Compare material nodes only where both runs have instantiated them."""
    n = len(z['rows'])
    rows = ref['rows'][:n]
    error = np.linalg.norm(z['web']-ref['web'][:n],axis=-1)*1000
    valid = np.arange(160)[None,:]<=np.minimum(rows,z['rows'])[:,None]
    common = error[valid].astype(float)
    peak = np.unravel_index(np.where(valid[:,:,None],error,-1.).argmax(),error.shape)
    err = z['tension']-ref['tension'][:len(z['t'])]
    return dict(common_rms_mm=float(np.sqrt(np.mean(common**2))),
                common_p99_mm=float(np.percentile(common,99)),
                common_max_mm=float(common.max()),
                worst_frame_row_col=[int(k) for k in peak],
                changing_row_count_frames=int(np.sum(z['rows']!=rows)),
                terminal_max_mm=float(error[-1,55].max()) if min(rows[-1],z['rows'][-1])>=55 else None,
                final_bond_count=int((z['bonds'][-1,55]>=0).sum()),
                tension_rms_N=float(np.sqrt(np.mean(err**2))),
                tension_peak_error_N=float(np.abs(err).max()),
                peak_thumb_N=float(z['logkey'][:,1].max()),
                cut_video_s=float(z['cut_time']-z['t'][0]) if z['seam']>=0 else None,
                cut_time_error_ms=float((z['cut_time']-ref['cut_time'])*1000) if z['seam']>=0 else None,
                cut_columns=int(z['logkey'][-1,2]))


def interpolate(ref,times,dt,exact):
    """Recover one-step neighbors implied by the semi-implicit updates.

    The logs contain velocities just before integration. These recover
    the preceding position exactly, most importantly when the lock falls
    one step before a logged sample. Payout is instead logged post-update.
    """
    t=ref['t']
    def curve(v,prev=None,nxt=None):
        if not exact:
            return CubicSpline(t,v)(times)
        points=[v]
        offsets=[0.]
        if prev is not None:
            points.insert(0,prev)
            offsets.insert(0,-dt)
        if nxt is not None:
            points.append(nxt)
            offsets.append(dt)
        x=(t[:,None]+offsets).ravel()
        y=np.stack(points,axis=1).reshape((-1,)+v.shape[1:])
        return CubicSpline(x,y)(times)
    X=curve(ref['x'],prev=ref['x']-dt*ref['vel'])
    a=ref['axis']
    w=ref['omega']*dt
    a0=a-np.cross(w,a)+w*np.sum(w*a,axis=1,keepdims=True)
    a0/=np.linalg.norm(a0,axis=1,keepdims=True)
    A=curve(a,prev=a0)
    A/=np.linalg.norm(A,axis=1,keepdims=True)
    paid=curve(ref['paid']-.027*dt*ref['spin'],nxt=ref['paid'])-float(ref['startpay'])
    paid[0]=0.
    q=ref['body_q']
    prev=q.copy()
    nxt=q.copy()
    if exact:
        for v,q0 in zip(ref['body_v'],prev):
            mj.mj_integratePos(m,q0,v,-dt)
        for v,q1 in zip(ref['body_v']+dt*ref['body_acc'],nxt):
            mj.mj_integratePos(m,q1,v,dt)
    Q=curve(q,prev=prev,nxt=nxt)
    Q[:,3:7]/=np.linalg.norm(Q[:,3:7],axis=1,keepdims=True)
    return X,A,paid,Q


def replay(source=DEFAULT,module='dexcloth',*,end=32.,configure=None,save=None,peel=None,
           recover=True,before_step=None,**overrides):
    """Return a hand_tool-compatible dictionary for a full 32 s run.

    'end' is video time in seconds. Short runs are for parameter screening.
    'module' names a dexcloth-compatible library or is that module object.
    Optional configure(module) runs after the shared material setters.
    before_step(strip, time_s) uses time relative to the start of winding.
    For feedcloth, peel in degrees follows feed_sim's original window.
    """
    then = perf_counter()
    if overrides.keys()-PARAMETERS.keys():
        raise ValueError(f'Unknown material options {overrides.keys()-PARAMETERS.keys()}')
    if isinstance(module,str):
        module = import_module(module)
    if save and (not str(save).startswith('replay') or Path(save).name!=str(save)):
        raise ValueError('save must be a replay* basename')
    with np.load(source,allow_pickle=False) as f:
        keys = 't x axis paid spin angle phi body_q tool trace logkey dt lock startpay web rows bonds press tension cut_time vel omega body_v body_acc'.split()
        ref = {k:f[k] for k in keys}
        p = {k:float(f[k]) if k in f else v for k,v in PARAMETERS.items()}
    p.update(overrides)
    lib = module.lib
    bid,local,radii,loaded = setup(module,p,configure)
    basis = module.basis
    d = mj.MjData(m)
    dt = float(ref['dt'])
    factor = round(.002/dt)
    if not np.isclose(factor*dt,.002) or not np.allclose(np.diff(ref['t']),.002):
        raise ValueError('Expected 500 Hz source and integer solver substeps')
    t0 = ref['t'][0]
    start = int(round((float(ref['lock'])-t0)/dt))
    n = int(round(end*100))*5+1
    if n>len(ref['t']) or (n-1)*factor<start or start<0:
        raise ValueError('end must be between attachment time and the last recorded frame')
    j = np.arange(start,(n-1)*factor+1)
    times = j*dt+t0
    def sample(v):
        return CubicSpline(ref['t'],v)(times)
    X,A,paid,Q = interpolate(ref,times,dt,recover and factor>2)
    origin = ref['phi'][0]
    rel = X-center
    dist = np.linalg.norm(rel-(rel@axis)[:,None]*axis,axis=1)
    angle = np.arctan2(rel@front,rel@up)
    angle += np.rint((sample(ref['angle'])-angle)/(2*np.pi))*2*np.pi
    phi = np.where(times<-.22,origin,angle-np.arccos(np.minimum(1.,.074/dist)))
    direction = np.cos(phi[:,None])*front-np.sin(phi[:,None])*up
    # The trace contains the full-rate passive scissor coordinates.
    full_t = np.arange((len(ref['t'])-1)*factor+1)*dt+t0
    sel = np.flatnonzero((full_t>10.5)&(full_t<19.1))
    trace = ref['trace']
    if times[-1]<=10.5:
        blades={}
    elif not len(sel) or len(trace)<np.count_nonzero(sel<=j[-1]):
        raise ValueError('Misaligned scissor trace')
    else:
        trace=trace[:len(sel)]
        closing = np.flatnonzero((trace[:,12]<.19)&(np.diff(trace[:,12],prepend=.205)<0))
        blades = dict(zip(sel[closing],trace[closing]))
    k = (n-1)//5+1
    z = {key:ref[key][:n] for key in ('t','body_q','tool','axis','x')}
    z.update({key:ref[key][:k].copy() for key in ('web','rows','bonds','press')})
    z.update(dt=dt,logkey=ref['logkey'][:n].copy(),tension=np.zeros(n),diag=np.zeros((k,10)),
             start_cut=-1.,cut_time=-1.,seam=-1,offline_replay=True,
             module=module.__name__,source=Path(source).name,**p)
    z['logkey'][:,1:3]=0.
    strip = module.Fabric(origin,X[0],p['adhesion'])
    z['recover']=recover
    if peel is not None:
        if not hasattr(strip,'extra_angle'):
            raise ValueError('peel requires a variant with Fabric.extra_angle')
        def smooth(x):
            x=np.clip(x,0.,1.)
            return x**3*(10-15*x+6*x*x)
        angles=peel*smooth((times+.845)/.72)*smooth((8.08-times)/.81)
        z['peel']=peel
    blade=0
    probe=-1.
    force=np.empty((len(j),3))
    tensions=np.empty(len(j))
    begin = perf_counter()
    for i,step in enumerate(j):
        d.qpos[:] = Q[i]
        mj.mj_kinematics(m,d)
        pos = d.xpos[bid]+np.einsum('ijk,ik->ij',d.xmat[bid].reshape(-1,3,3),local)
        if blade<11 and step in blades and strip.rows>=56:
            blade = crossings(blades[step],strip.read()[0],blade)
            if blade and z['start_cut']<0:
                z['start_cut']=times[i]
            if blade==11:
                z['seam']=55
                z['cut_time']=times[i]
        value = p['probe'] if 24.65<=times[i]<24.81 else 0.
        if probe!=value:
            probe=value
            lib.probe_load(ct.c_double(probe))
        if p['extra']:
            G = np.ascontiguousarray((pos[6:]-center)@basis)
            lib.digits(len(G),G.ctypes.data,(radii if z['seam']>=0 else loaded).ctypes.data)
        if peel is not None:
            strip.extra_angle=angles[i]
        if before_step:
            before_step(strip,times[i])
        pull,_,aux = strip.step(dt,phi[i],paid[i],X[i],A[i],pos[:6],z['seam'],blade)
        tension = -direction[i]@pull
        force[i]=pull
        tensions[i]=tension
        if not np.isfinite(tension) or abs(tension)>10:
            raise ArithmeticError(f'Web divergence at video {step*dt:.5f} s, {tension} N')
        if step%factor==0:
            frame = step//factor
            z['logkey'][frame,1:3]=lib.loadcell(),blade
            z['tension'][frame]=tension
            if frame%5==0:
                idx=frame//5
                z['web'][idx],z['bonds'][idx] = strip.read()
                z['rows'][idx] = strip.rows
                z['diag'][idx] = aux
                z['press'][idx,1] = lib.anchored()
    elapsed=perf_counter()
    report=discrepancy(z,ref)
    winding=(times>=0.)&(times<7.96)
    if winding.any():
        mag=np.linalg.norm(force[winding],axis=1)
        z.update(peak_norm=float(mag.max()),peak_t=float(times[winding][mag.argmax()]-t0),
                 tension_low=float(tensions[winding].min()),tension_high=float(tensions[winding].max()))
        report.update({key:z[key] for key in ('peak_norm','peak_t','tension_low','tension_high')})
    z.update(force_start_step=start,web_force=force)
    report.update(module=module.__name__,end_s=float((n-1)*.002),steps=len(j),
                  solve_s=elapsed-begin,load_and_solve_s=elapsed-then,offline_replay=True,
                  source=z['source'],recover=recover,peel=peel,material=p)
    z['replay_report']=json.dumps(report,indent=2)
    if save:
        FOLDER.mkdir(parents=True,exist_ok=True)
        path=(FOLDER/save).with_suffix('.npz')
        np.savez_compressed(path,**z)
        path.with_suffix('.json').write_text(z['replay_report'])
    return z


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=DEFAULT)
    parser.add_argument('--module',default='dexcloth')
    parser.add_argument('--end',type=float,default=32.)
    parser.add_argument('--save')
    parser.add_argument('--peel',type=float)
    parser.add_argument('--plain-spline',dest='recover',action='store_false')
    parser.add_argument('--set',action='append',default=[],metavar='key=value')
    opts = vars(parser.parse_args())
    material = dict(x.split('=',1) for x in opts.pop('set'))
    result=replay(**opts,**{k:float(v) for k,v in material.items()})
    print(result['replay_report'])

