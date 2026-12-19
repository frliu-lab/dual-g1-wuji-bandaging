"""Recompute matched rate, load and local index drift from public NumPy files."""
import json
import sys
import numpy as np
from handoff_evidence import check, FIXED, ROOT


def local_index(stem, name, sha256):
    summary=json.loads((ROOT/(stem+'_glide.json')).read_text())
    pair=summary['pairs'][int(name!=stem)]
    if not summary['passed'] or pair['after']['sha256']!=sha256:
        raise ValueError('unmatched index trajectory')
    with np.load(ROOT/(stem+'_glide.npz')) as data:
        f=data[name+'_normal']
        h=data[name+'_offset_mm']
        if (f.shape!=(3980,6) or f.shape!=h.shape or not np.isfinite(f).all()
                or not np.isfinite(h).all() or (f<0.).any()):
            raise ValueError('unusable winding samples')
        # Time in integer milliseconds. Right index is channel 1.
        clock=5600+2*np.arange(len(h))
        peaks=[]
        for a,b in [FIXED,(FIXED[1],11.90)]:
            active=(clock>=round(a*1000))&(clock<round(b*1000))&(f[:,1]>.5)
            if not active.any():
                raise ValueError('no loaded right index')
            peaks.append(float(np.abs(h[active,1]).max()))
    return peaks


def verify(key):
    check(key,baseline='arcflow0',stage='settle')
    record=json.loads((ROOT/(key+'_settle.json')).read_text())
    for suffix,pair in zip(('','Half'),record['pairs'],strict=True):
        for stem,role in [('arcflow0','before'),(key,'after')]:
            name=stem+suffix
            sha=pair[role]['sha256']
            report=json.loads((ROOT/(name+'_palm.json')).read_text())
            if (report['name']!=name or report['sha256']!=sha or report['hz']!=500 or
                    report['pairs_per_frame']!=52 or report['frames']!=16001):
                raise ValueError('palm trace mismatch')
            crossed=set()
            for m in report['by_mesh'].values():
                crossed.update(k for k,*_ in m['samples'])
            if (len(crossed)!=report['frames_intersecting'] or
                    (role=='after' and (crossed or not report['clear']))):
                raise ValueError('palm coverage')
            peaks=local_index(stem,name,sha)
            print(name, 'palm frames',len(crossed), 'right index 500 Hz mm, transfer / carry',
                  np.round(peaks,5))


if __name__=='__main__':
    verify(sys.argv[1])

