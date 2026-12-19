"""Validate release under light contact, preserving all earlier physical checks."""
import json
import sys
import numpy as np

from axis_check import read
from nip_release import folder, load_pair, require
from velvet_check import trace, verify as check_velvet
from winding_support import TransferSupport
from glide_evidence import check, unload

def improves(a,b):
    old, new = a['drag'], b['drag']
    events = new['events'][::2]
    detail = b['release_detail']
    return dict(
        duration=len(events)==2 and max(e['contact_ms'] for e in events)<=40,
        both_releases=len(events)==2 and all(
            x['phase']==y['phase']=='release' and y['path_mm']<.25*x['path_mm']
            for x,y in zip(old['events'][::2],events)),
        low_force=new['weak_path_mm']<.40*old['weak_path_mm'],
        commanded_open=new['open_path_mm']<.40*old['open_path_mm'],
        solver_release=len(detail)==2 and all(
            e['free_before_rim_ms']>10 and e['radial_gap_at_rim_mm']>0.
            and e['contact_motion_mm']<3. and e['duration_ms']<40. for e in detail),
        tension_floor=b['min_N']>a['min_N'],
        tension_variation=b['winding_std_N']<=1.02*a['winding_std_N'],
        low_slip=b['path_by_pad_mm'][4]<a['path_by_pad_mm'][4]
                 and b['left_index_intervals_mm'][2]<a['left_index_intervals_mm'][2],
    )

def verify(key):
    current = check_velvet(key)
    load_pair('velvet2')
    ref = read('velvet2_velvet')
    require(ref['case']=='velvet2' and ref['passed'] and current['passed'],'reference')
    def fixed(config):
        return {k:v for k,v in config.items() if k not in TransferSupport.names}
    require(fixed(ref['config'])==fixed(current['config']),'mechanics or target changed')
    package = {}
    report = dict(case=key, baseline='velvet2', config=current['config'],
                  bins_s=ref['bins_s'], pairs=[], passed=True)
    for i,suffix in enumerate(('', 'Half')):
        name = key+suffix
        pair = current['pairs'][i]
        before = trace('velvet2'+suffix,package)
        after = trace(name,package)
        require(before['sha256']==ref['pairs'][i]['after']['sha256']
                and after['sha256']==pair['after']['sha256'],'review logs')
        after['hand_hull_mm'] = pair['after']['hand_hull_mm']
        with np.load(folder/(name+'.npz')) as z:
            t = z['release_trace']
            dt = float(z['dt'])
            after['release_detail'] = unload(t,dt)
            package[name+'_release'] = t
            decimated = t[::round(.002/dt)]
            np.testing.assert_allclose(decimated[:,0],package[name+'_grip'])
            np.testing.assert_allclose(decimated[:,1],package[name+'_normal'][:,4])
            np.testing.assert_allclose(decimated[:,2]-47.,package[name+'_offset_mm'][:,4],atol=1.e-9)
            np.testing.assert_allclose(decimated[:,5],package[name+'_factor'])
        ok = improves(before,after)
        ok['previous'] = all(pair['gates'].values())
        report['passed'] &= all(ok.values())
        report['pairs'].append(dict(dt_ms=pair['dt_ms'],before=before,after=after,gates=ok))
        print(name, 'failed', [k for k,v in ok.items() if not v])
    (folder/(key+'_glide.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    require(report['passed'],'index withdrawal and tension')
    used = ('_force','_normal','_offset_mm','_path','_release','_grip')
    np.savez_compressed(folder/(key+'_glide.npz'),
                        **{k:v for k,v in package.items() if k.endswith(used)})
    check(key)
    return report

if __name__=='__main__':
    verify(sys.argv[1])

