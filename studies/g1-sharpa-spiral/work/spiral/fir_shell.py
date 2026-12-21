"""Check the visual hand meshes against the roll and fixed arm at 500 Hz."""
import hashlib
import json
import sys
import numpy as np
import hand_shell
from fir_evidence import ROOT
from fir_archive import shell_check


def run(key):
    path = ROOT / (key + '.npz')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(path) as raw:
        d = {k: raw[k] for k in ('t', 'x', 'axis', 'body_q', 'fn')}
    np.testing.assert_allclose(d['t'], np.arange(16001) / 500 - 5.60, atol=1.e-9, rtol=0)
    if any(len(a) != 16001 or not np.isfinite(a).all() for a in d.values()):
        raise ValueError('invalid physics trace')
    result = hand_shell.audit(d, stride=1, include_endpoint=True)
    if digest != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError('changed input')
    result.update(name=key, hz=500, sha256=digest)
    print(key, {k: (v['link'], v['elapsed_s'], v['all_lower_mm'])
                for k, v in result['minimum'].items()}, flush=True)
    (ROOT / (key + '_shell.json')).write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    shell_check(result)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        run(name)
