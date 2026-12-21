"""Release only after the earlier checks and both native-rate audits pass."""
import json
import sys
import numpy as np
from nip_release import folder, load_pair, require
from catch_check import verify as previous
from bower_surface import native_record
from bower_evidence import BASE, WINDOW, cut_projection, improves, read, tension, surface, verify as replay


def verify(key):
    current = previous(key)
    load_pair(BASE)
    old = read(BASE+'_catch')
    require(old['passed'] and old['case']==BASE and key!=BASE,'baseline')
    doc = dict(case=key,baseline=BASE,config=current['config'],passed=True,pairs=[],window_s=WINDOW)
    records = {}
    for i,suf in enumerate(('', 'Half')):
        hz = (2000,4000)[i]
        pair = dict(dt_ms=1000/hz)
        for role,case,report in (('before',BASE,old),('after',key,current)):
            name = case+suf
            src = report['pairs'][i]
            require(src['dt_ms']==pair['dt_ms'] and all(src['gates'].values()),'previous comparison')
            for label in ('','_fourth','_native','_left_mm','_right_mm'):
                pair[role+label] = src['after'+label]
            with np.load(folder/(name+'.npz')) as z:
                f = z['force_stats']
                np.testing.assert_allclose(f[:,0],5.6+np.arange(len(f))/hz,rtol=0.,atol=1.e-9)
                pair[role+'_load'] = tension(f[:,1],1/hz)
                if role=='after':
                    require('uncut_projection' in z,'missing pre-separation projection')
                    trace = z['uncut_projection']
                    pair['precut'] = cut_projection(trace,hz,read(name+'_audit')['cut_end_s'])
                    require(not pair['precut']['nonpositive_steps'],'nonpositive reel reaction before separation')
                    records[name+'_precut'] = trace
                    last = int(np.flatnonzero(z['logkey'][:,2]==11)[0])
                    np.testing.assert_array_equal(trace[::hz//500],z['tension'][6780:last])
        trace,rate = native_record(key+suf)
        require(rate==hz,'matching integration rate')
        records[key+suf] = trace
        pair['solver_gap_mm'] = surface(key+suf,hz,trace,pair['after'])
        pair['gates'] = improves(pair)
        doc['passed'] &= all(pair['gates'].values())
        doc['pairs'].append(pair)
        print(key+suf,'failed',[k for k,v in pair['gates'].items() if not v],flush=True)
    (folder/(key+'_bower.json')).write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
    require(doc['passed'],'thumb gap, tension, fourth peak or grip')
    np.savez_compressed(folder/(key+'_bower.npz'),**records)
    replay(key)
    return doc


if __name__=='__main__':
    verify(sys.argv[1])
