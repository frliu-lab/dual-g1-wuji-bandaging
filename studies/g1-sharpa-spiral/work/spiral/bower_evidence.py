"""Cross-check full-run thumb clearance, tension minima and short impacts offline."""
import hashlib
import sys
import numpy as np
from catch_evidence import EDGES, WINDOW, ROOT, high_rms, read, measure, verify as prior

BASE = 'sailix1'


def tension(force,dt):
    """Use the first occurrence of the absolute minimum. Do not low-pass the trace."""
    if dt not in (.0005,.00025) or force.shape!=(round(7.96/dt),):
        raise ValueError('wrong winding sample count')
    if not np.isfinite(force).all() or (force<=0.).any():
        raise ValueError('lost tension')
    j = int(force.argmin())
    a,b = [round((t-5.6)/dt) for t in (11.68,11.82)]
    k = a+int(force[a:b].argmin())
    return dict(min_N=float(force[j]),time_s=5.6+j*dt,
                approach_min_N=float(force[k]),approach_time_s=5.6+k*dt,
                below_012_ms=float((force<.12).sum()*dt*1000),
                p01_N=float(np.quantile(force,.01)),std_N=float(force.std()),max_N=float(force.max()))


def cut_projection(x, hz, cut_s):
    # This is the signed reel reaction along the web, not a local fibre stress.
    if (hz not in (2000,4000) or not 19. < cut_s < 22. or
            x.shape!=(round((cut_s-13.56)*hz),) or not np.isfinite(x).all()):
        raise ValueError('incomplete pre-separation trace')
    j=int(x.argmin())
    return dict(samples=len(x),hz=hz,end_exclusive_s=cut_s,min_N=float(x[j]),
                common_min_N=float(x[::hz//500].min()),time_s=13.56+j/hz,
                nonpositive_steps=int((x<=0.).sum()))


def improves(pair):
    a,b = pair['before'],pair['after']
    return dict(clearance=b['gap_mm']>a['gap_mm'] and pair['solver_gap_mm']>a['gap_mm'],
                fine_tension=(pair['dt_ms']==.5 or b['min_N']>a['min_N']),
                tension=.11<b['min_N'] and b['p01_N']>.12 and b['std_N']<.130 and b['max_N']<=.85,
                native=pair['after_native']['peak'] < pair['before_native']['peak'],
                right=b['path_mm'][1]<4.41 and pair['after_right_mm'][0]<2.11,
                left=b['path_mm'][4]<.11 and b['index']['third_mm']<=.001,
                axial=b['drift_mm']<2.90)


def surface(name,hz,cmc,row):
    result = read(name+'_cmc')
    if (result['name']!=name or result['sha256']!=row['sha256'] or
            result['geoms']!=['left_thumb_MC_visual','left_hand_C_MC_visual'] or
            cmc.shape!=(hz*32+1,2) or not np.isfinite(cmc).all() or
            result['cmc_sha256']!=hashlib.sha256(cmc.tobytes()).hexdigest() or
            result['hz']!=hz or result['frames']!=len(cmc) or result['exact']<=0 or
            result['exact']+result['bounded']!=len(cmc) or not result['clear'] or
            not 0<=result['frame']<len(cmc) or result['frame']/hz!=result['time_s'] or
            result['frames_intersecting']!=0 or not 0.<result['min_mm']<result['bound_mm'] or
            result['min_mm']>row['gap_mm']+1.e-8 or result['common_mm']!=row['gap_mm']):
        raise ValueError('native thumb clearance')
    return result['min_mm']


def verify(key):
    prior(key)
    doc = read(key+'_bower')
    if not (doc['case']==key and doc['baseline']==BASE and doc['passed']
            and tuple(doc['window_s'])==WINDOW and len(doc['pairs'])==2
            and doc['config']==read(key+'_catch')['config']):
        raise ValueError('missing paired trials')
    with np.load(ROOT/(key+'_bower.npz')) as extra:
        for i,suffix in enumerate(('', 'Half')):
            pair = doc['pairs'][i]
            hz = (2000,4000)[i]
            for role,case in (('before',BASE),('after',key)):
                name = case+suffix
                prev = read(case+'_catch')
                src = prev['pairs'][i]
                row = pair[role]
                if not (prev['passed'] and prev['case']==case and all(src['gates'].values())
                        and src['after']==row and src['dt_ms']==pair['dt_ms']==1000/hz):
                    raise ValueError('prior data mismatch')
                with (np.load(ROOT/(case+'_catch.npz')) as native,
                      np.load(ROOT/(case+'_left'+suffix+'.npz')) as pose,
                      np.load(ROOT/(case+'_poise.npz')) as log):
                    q = pose[name]
                    data = measure(q,native[name],log[name+'_slip'],1/hz)
                    for label,value in data.items():
                        if value!=pair[role+'_'+label] or value!=src['after_'+label]:
                            raise ValueError('mismatched peak or slip')
                    force = tension(log[name+'_force'],1/hz)
                    if force!=pair[role+'_load'] or any(force[k]!=row[k] for k in ('min_N','max_N','p01_N','std_N')):
                        raise ValueError('mismatched tension')
                    if role=='after':
                        cmc = extra[name]
                        trace = extra[name+'_precut']
                        end = read(name+'_audit')['cut_end_s']
                        result = cut_projection(trace,hz,end)
                        if result!=pair['precut'] or result['nonpositive_steps']:
                            raise ValueError('pre-separation projection')
                        ref = read(key+'_record')['cases'][i]['signed_roll_projection']['wind_to_cut']
                        full = np.r_[log[name+'_force'][::hz//500],trace[::hz//500]]
                        if len(full)!=ref['samples'] or float(full.min())!=ref['min_N'] or float(full.max())!=ref['max_N']:
                            raise ValueError('inconsistent recorded projection')
                        gap = surface(name,hz,cmc,row)
                        np.testing.assert_array_equal(cmc[::hz//500],q[:,:2])
                        np.testing.assert_array_equal(cmc[round(11.68*hz):round(12.72*hz)],native[name][:,:2])
                        if gap!=pair['solver_gap_mm']:
                            raise ValueError('minimum gap')
                print(name, '500 Hz gap mm, min N, solver jerk peak',
                      np.round([row['gap_mm'],force['min_N'],data['native']['peak']],7))
            tests = improves(pair)
            if not all(tests.values()) or tests!=pair['gates']:
                raise ValueError('new comparison failed')


if __name__=='__main__':
    verify(sys.argv[1])
