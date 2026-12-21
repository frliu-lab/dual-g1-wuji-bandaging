"""Validate paired whole-task recordings, then verify the fourth exchange."""
import json
import sys
import numpy as np
from nip_release import folder, load_pair, require
from trace_check import verify as previous
from catch_evidence import BASE, EDGES, WINDOW, SAMPLES, improves, measure, read, verify as replay


def solver_window(name, dt, cfg):
    with np.load(folder/(name+'.npz')) as raw:
        if 'fourth_left' in raw:
            return raw['fourth_left']
        reference = raw['q'][:6360]
        slip = raw['slip_log'][:round((12.72-5.60)/dt)]
    # Rerun from pickup for old cases. The common portion must agree
    # bit-for-bit up to the last native sample. Cache only those measurements.
    path = folder/(name+'_catch_prefix.npz')
    if path.exists():
        with np.load(path) as z:
            prefix = dict(z)
    else:
        from nip_sim import simulate
        run = simulate(dt=dt,save='',end=8.,**dict(cfg,dense_pads=0))
        prefix = dict(q=run['q'][:len(reference)],slip=run['slip_log'][:len(slip)],
                      native=run['fourth_left'])
    np.testing.assert_array_equal(prefix['q'],reference)
    np.testing.assert_array_equal(prefix['slip'],slip)
    np.testing.assert_array_equal(prefix['native'][::round(.002/dt)],reference[5840:,36:58])
    if not path.exists():
        np.savez_compressed(path,**prefix)
    return prefix['native']


def verify(key):
    current = previous(key)
    load_pair(BASE)
    old = read(BASE+'_trace')
    require(old['passed'] and old['case']==BASE and key!=BASE, 'baseline')
    doc = dict(case=key,baseline=BASE,config=current['config'],passed=True,pairs=[],
               window_s=WINDOW,samples_s=SAMPLES,edges_s=EDGES)
    bundle = {}
    for i,suf in enumerate(('', 'Half')):
        step = (.5,.25)[i]
        pair = dict(dt_ms=step)
        for role,case,report in (('before',BASE,old),('after',key,current)):
            name = case+suf
            src = report['pairs'][i]
            require(src['dt_ms']==step and all(src['gates'].values()),'previous comparison')
            pair[role] = src['after']
            native = solver_window(name,step*.001,report['config'])
            bundle[name] = native
            with np.load(folder/(case+'_left'+suf+'.npz')) as pose, np.load(folder/(case+'_poise.npz')) as log:
                data = measure(pose[name],native,log[name+'_slip'],step*.001)
            for label,value in data.items():
                pair[role+'_'+label] = value
        tests = improves(pair)
        pair['gates'] = tests
        doc['passed'] &= all(tests.values())
        doc['pairs'].append(pair)
        print(name,'failed',[k for k,v in tests.items() if not v],flush=True)
    (folder/(key+'_catch.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    require(doc['passed'],'paired fourth transfer, left grip, clearance and first exchange')
    np.savez_compressed(folder/(key+'_catch.npz'),**bundle)
    replay(key)
    return doc


if __name__=='__main__':
    verify(sys.argv[1])
