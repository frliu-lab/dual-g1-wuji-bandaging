"""Check the fourth handover at both solver rates and on a common 500 Hz clock."""
import sys
import hashlib
import numpy as np
from trace_evidence import ROOT, EDGES, read, high_rms, segments, verify as prior

BASE = 'latch2'
WINDOW = (11.70, 12.70)
SAMPLES = (11.68, 12.72)


def fourth(q, hz):
    """Peak absolute third difference over every left finger, centred in time."""
    if hz not in (500, 2000, 4000) or q.shape != (round(1.04*hz), 22):
        raise ValueError('fourth transfer sampling')
    if not np.isfinite(q).all():
        raise ValueError('non-finite joint')
    jerk = np.abs(np.diff(q, n=3, axis=0)) * float(hz)**3
    t = SAMPLES[0] + (np.arange(len(jerk))+1.5)/hz
    keep = (t >= WINDOW[0]) & (t < WINDOW[1])
    x = jerk[keep]
    if x.shape != (hz, 22):
        raise ValueError('wrong time span')
    i, j = np.unravel_index(x.argmax(), x.shape)
    return dict(peak=float(x[i,j]), time_s=float(t[keep][i]), joint=36+int(j),
                rms=float(np.sqrt(np.mean(x*x))), first_thumb_impact=float(x[
                    (t[keep]>=11.925)&(t[keep]<11.987), 11].max()))


def measure(q, native, path, dt):
    if dt not in (.0005,.00025) or q.shape != (16001,22) or not np.isfinite(q).all():
        raise ValueError('invalid joint record')
    hz = round(1/dt)
    clip = q[5840:6360]
    fine = fourth(native,hz)
    np.testing.assert_array_equal(native[::hz//500],clip)
    # Swap the two tripods to use the identical interval conventions for both index fingers.
    left = segments(path[:,[3,4,5,0,1,2]],dt)
    return dict(fourth=fourth(clip,500),native=fine,left_mm=left,right_mm=segments(path,dt))


def improves(p):
    a,b = p['before'],p['after']
    return dict(fourth=p['after_fourth']['peak'] < p['before_fourth']['peak'],
                native=p['after_native']['peak'] < p['before_native']['peak'],
                global_peak=b['left_stats']['max_abs']<a['left_stats']['max_abs'],
                index=b['path_mm'][4]<a['path_mm'][4] and b['index']['third_mm']<=.001,
                first=p['after_right_mm'][0]<=p['before_right_mm'][0]+1.e-8,
                clearance=b['gap_mm']>a['gap_mm'] and b['window_mm']>a['window_mm'],
                axial=b['drift_mm']<2.90,
                tension=.11<b['min_N'] and b['p01_N']>.12 and b['max_N']<=.85 and b['std_N']<.130)


def verify(key):
    prior(key)
    doc = read(key+'_catch')
    if not (doc['case']==key and doc['baseline']==BASE and doc['passed']
            and tuple(doc['window_s'])==WINDOW and tuple(doc['samples_s'])==SAMPLES
            and tuple(doc['edges_s'])==EDGES and len(doc['pairs'])==2):
        raise ValueError('unverified pair')
    mesh = read(key+'_native_palm')
    if mesh['case']!=key or tuple(mesh['window_s'])!=WINDOW or len(mesh['checks'])!=2:
        raise ValueError('wrong native palm window')
    with np.load(ROOT/(key+'_catch.npz')) as pack:
        for i,suf in enumerate(('', 'Half')):
            p = doc['pairs'][i]
            step = (.5,.25)[i]
            for role,case in (('before',BASE), ('after',key)):
                name = case+suf
                src = read(case+'_trace')
                trace = src['pairs'][i]
                row = p[role]
                gap = read(name+'_reservegap')
                if not (src['case']==case and src['passed'] and all(trace['gates'].values())
                        and trace['after']==row and p['dt_ms']==trace['dt_ms']==step
                        and gap['sha256']==row['sha256'] and gap['clear']
                        and gap['min_mm']==row['gap_mm'] and gap['frames']==16001):
                    raise ValueError('mismatched geometry or motion record')
                with np.load(ROOT/(case+'_left'+suf+'.npz')) as joint, np.load(ROOT/(case+'_poise.npz')) as slip:
                    q = joint[name]
                    path = slip[name+'_slip']
                    samples = pack[name]
                    data = measure(q,samples,path,step*.001)
                    if role=='after':
                        coverage = mesh['checks'][i]
                        count = coverage['mesh_counts']
                        palms = read(name+'_palm')['checked_by_mesh']
                        if not (coverage['name']==name and coverage['frames']==coverage['hz']==round(1000/step)
                                and coverage['native_sha256']==hashlib.sha256(samples.tobytes()).hexdigest()
                                and coverage['frames_intersecting']==0 and len(count)==26
                                and set(count)=={k for k in palms if k.startswith('left_')}
                                and all(n==coverage['hz'] for n in count.values())
                                and coverage['installation']['rest_triangle_pairs']>0):
                            raise ValueError('native left palm coverage')
                    np.testing.assert_allclose(data['right_mm'],trace['after_right_mm'],rtol=1.e-10)
                    np.testing.assert_allclose(path.sum(0),row['path_mm'],rtol=1.e-10)
                    np.testing.assert_allclose(np.abs(np.diff(q,3,axis=0)).max()*500**3,row['left_stats']['max_abs'])
                for k,value in data.items():
                    saved = p[role+'_'+k]
                    if isinstance(value,dict):
                        if saved.keys()!=value.keys():
                            raise ValueError('missing handover measure')
                        for attr in value:
                            np.testing.assert_allclose(value[attr],saved[attr],rtol=1.e-11)
                    else:
                        np.testing.assert_allclose(value,saved,rtol=1.e-11)
                print(name, '500 Hz / native peak, left index mm',
                      np.round([data['fourth']['peak'], data['native']['peak'],sum(data['left_mm'])],6))
            gates = improves(p)
            if not all(gates.values()) or p['gates']!=gates:
                raise ValueError('paired improvement')


if __name__=='__main__':
    verify(sys.argv[1])
