"""Decode roll transfer from existing simulated tactile streams, without frame cues.

Read-only with respect to controller and logs. This module never controls hardware.
The four levels are a display code. The detector uses continuous forces.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / 'outputs' / 'video_retarget'
ORDER = ('thumb', 'index', 'middle', 'ring', 'little')
SIDES = ('right', 'left')
# Display convention only. The middle boundary is the existing grasp criterion.
LEVELS_N = (.05, .8, 3.)


def encode(normal):
    """Right then left. Unavailable channels stay null, including in five-digit inputs."""
    normal = np.asarray(normal, float)
    if normal.shape not in ((2, 3), (2, 5)) or np.any(normal < 0) or np.isinf(normal).any():
        raise ValueError('expected nonnegative projected loads or NaN')
    packet = {}
    for side, values in zip(SIDES, normal, strict=True):
        force = [None if np.isnan(x) else float(x) for x in values]
        force += [None] * (5 - len(force))
        packet[side] = dict(normal_N=force, levels=[
            None if x is None else int(np.searchsorted(LEVELS_N,x,side='left')) for x in force])
    return packet


def runs(mask):
    boundaries = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    for start, stop in boundaries.reshape(-1,2):
        yield int(start), int(stop-1)


def transfers(time, sense, hold_s=.080):
    """Confirm only donor alone -> sustained co-grip -> receiver alone.

    Missing readings, common release, rebound and incomplete runs do not count.
    This is an offline label for a skill, not a release command.
    """
    time, sense = np.asarray(time,float), np.asarray(sense,float)
    if (time.ndim!=1 or len(time)<2 or sense.shape!=(len(time),2,3)
            or not np.isfinite(time).all() or np.any(sense<0)
            or np.isinf(sense).any() or not np.isfinite(hold_s) or hold_s<=0):
        raise ValueError('invalid tactile input')
    dt = time[1] - time[0]
    if dt<=0 or not np.allclose(np.diff(time), dt, atol=1e-9, rtol=0):
        raise ValueError('nonuniform sampling')
    valid = np.isfinite(sense).all(axis=(1,2))
    loaded = (sense>.8).all(axis=2)
    out = []
    n = int(np.ceil(hold_s/dt-1e-8))
    for a,b in runs(loaded.all(axis=1) & valid):
        if b-a<n or a<n or b+n>=len(time):
            continue
        if not valid[a-n:b+n+1].all():
            continue
        before, after = loaded[a-n:a], loaded[b+1:b+n+1]
        if (not (before==before[0]).all() or not (after==after[0]).all()
                or before[0].sum()!=1 or after[0].sum()!=1 or (before[0]==after[0]).all()):
            continue
        out.append(dict(donor=SIDES[before[0].argmax()],receiver=SIDES[after[0].argmax()],
                        start_s=round(float(time[a]),6),last_shared_s=round(float(time[b]),6),
                        overlap_ms=round(float(time[b]-time[a])*1000,3),
                        after_80ms=encode(sense[a+n])))
    return out


def replay(key):
    folder = ROOT/'feed'
    path = folder/(key+'.npz')
    check = json.loads((folder/(key+'_audit.json')).read_text(encoding='utf-8-sig'))
    with path.open('rb') as fp:
        digest=hashlib.file_digest(fp,'sha256').hexdigest()
    if digest!=check['sha256'] or not check['pass']:
        raise ValueError('missing or mismatched reference')
    with np.load(path,allow_pickle=False) as z:
        time = z['t']-z['t'][0]
        inferred = transfers(time,z['sense'].reshape(-1,2,3))
        physical = transfers(time,z['fn'].reshape(-1,2,3))
    # Reference is consulted only after event detection.
    ref = np.array(check['overlaps_s'])
    if (not np.array_equal(ref,[[x['start_s'],x['last_shared_s']] for x in physical])
            or len(inferred)!=len(physical) or not inferred):
        raise ValueError('different episode count or reference')
    delta = []
    for event,raw in zip(inferred,physical,strict=True):
        if any(event[k]!=raw[k] for k in ('donor','receiver')):
            raise ValueError('handover direction mismatch')
        delta.append([round(1000*(event[k]-raw[k]),3) for k in ('start_s','last_shared_s')])
    return dict(run=key,source_sha256=digest,dt_ms=check['dt']*1000,
                signal_hz=round(1/(time[1]-time[0])),events=inferred,
                raw_overlap_s=ref.tolist(),filtered_minus_raw_edges_ms=delta)


if __name__=='__main__':
    report = dict(scope='offline replay of simulated robot roll contact only',
                  fingers=ORDER,thresholds_N=LEVELS_N,missing=None,
                  runs=[replay(k) for k in ('rly4','rly4Half')])
    dest=ROOT/'skill_contact'
    dest.mkdir(exist_ok=True)
    (dest/'replay.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for row in report['runs']:
        print(row['run'],[x['overlap_ms'] for x in row['events']],row['filtered_minus_raw_edges_ms'])
