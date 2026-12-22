"""Review sampled normal closure and native joint shock at the last catch."""
import argparse
import hashlib
import json

import numpy as np
from juniper_evidence import ROOT, read, require
from catch_evidence import fourth


START, STOP = 5940, 5976  # 11.880 to 11.950 s inclusive at 500 Hz


def impact(samples, q, hz):
    """Separate an approach estimate before touch from the solver-rate PIP peak."""
    x = np.asarray(samples, dtype=float)
    require(x.shape == (STOP-START, 2) and np.isfinite(x).all(), 'invalid pad record')
    depth, load = x.T
    hits = np.flatnonzero(load > 0.)
    require(len(hits) and hits[0] >= 2 and np.all(load >= 0.) and
            np.all(depth[hits] > 0.), 'missing or invalid entry')
    i = int(hits[0])
    require(depth[i-1] <= 0 and depth[i-2] <= 0, 'pre-contact samples missing')
    # Column 47 of the two-hand joint array is local column 11 of the left hand.
    pip = np.abs(np.diff(q[:, 11], n=3))*float(hz)**3
    time = 11.68+(np.arange(len(pip))+1.5)/hz
    window = (time >= 11.9) & (time < 11.94)
    require(window.sum() == round(.04*hz) and np.isfinite(pip).all(), 'native angle record')
    peak = int(np.flatnonzero(window)[pip[window].argmax()])
    return dict(first_loaded_s=(i+START)/500, first_loaded_N=float(load[i]),
                prior_closing_mm_s=float((depth[i-1]-depth[i-2])*500),
                pip_peak_rad_s3=float(pip[peak]), pip_peak_s=float(time[peak]),
                unloaded_after=int(np.count_nonzero(load[i:] == 0.)))


def record(key, raw=False):
    report = read(key + '_dawn')
    require(report['case'] == key and report['passed'] and report['baseline'] == 'pinec0',
            'expected a certified pair')
    old = None if raw else read(key + '_touch')
    data = dict(case=key, baseline=report['baseline'], hz=500, times_s=(np.arange(START,STOP)/500).tolist(),
                columns=['signed_pad_compression_mm', 'normal_N'], native_interval_s=[11.90, 11.94],
                native_joint=47, records={})
    for role, trial in (('before', report['baseline']), ('after', key)):
        with np.load(ROOT / (trial+'_catch.npz')) as angles:
            for suffix, hz, row in zip(('', 'Half'), (2000, 4000), report['pairs'], strict=True):
                name = trial+suffix
                digest = read(name+'_audit')['sha256']
                q = angles[name]
                require(row[role]['sha256'] == digest and row['dt_ms'] == 1000/hz
                        and fourth(q, hz) == row[role+'_native'], 'mismatched trajectory')
                if raw:
                    path = ROOT / (name+'.npz')
                    require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, 'raw trajectory changed')
                    with np.load(path) as z:
                        np.testing.assert_array_equal(q, z['fourth_left'])
                        np.testing.assert_allclose(z['t'][START:STOP]+5.6, data['times_s'], rtol=0, atol=1e-10)
                        x = np.c_[z['depth'][START:STOP,5]*1000, z['fn'][START:STOP,5]].tolist()
                else:
                    x = old['records'][name]['samples']
                data['records'][name] = dict(sha256=digest, samples=x, native_hz=hz,
                                             metrics=impact(x,q,hz))
    if raw:
        (ROOT/(key+'_touch.json')).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
        return record(key)
    require(old == data, 'changed normal entry or PIP shock measurements')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('key')
    parser.add_argument('--from-rollouts', action='store_true')
    opts = parser.parse_args()
    for trial, row in record(opts.key, opts.from_rollouts)['records'].items():
        print(trial, row['metrics'])
