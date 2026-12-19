"""Recreate raw axial slip from an earlier nominal run, validate against its saved trajectory."""
from pathlib import Path
from nip_sim import simulate,work
import sys,json,hashlib,numpy as np

def replay(name):
    case='braid3'
    opts=json.loads(Path(__file__).with_name('nip_cases.json').read_text())[case]
    assert name in (case,case+'Half')
    p=work/(name+'.npz')
    r=simulate(save='',end=8.,dt=.00025 if name.endswith('Half') else .00050,**opts)
    with np.load(p) as a:
        for key in ('x','fn','ft','q','h','factor','tension','axis'):
            np.testing.assert_allclose(a[key][:6780],r[key][:6780],atol=1e-9,rtol=0)
        np.testing.assert_allclose(a['force_stats'],r['force_stats'],rtol=0,atol=1e-9)
    print(name,r['slip_log'].sum(0),flush=True)
    np.savez_compressed(work/(name+'_slip.npz'),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),slip_log=r['slip_log'])
if __name__=='__main__':replay(sys.argv[1])
