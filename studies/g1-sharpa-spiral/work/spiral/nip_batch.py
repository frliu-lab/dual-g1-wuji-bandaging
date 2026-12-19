"""Validate completed trials without starting another simulation on the same log."""
import sys, subprocess,time,zipfile
from pathlib import Path
import json
import numpy as np
here=Path(__file__).resolve().parent
work=here.parents[1]/'outputs/video_retarget/feed'
def test(name,suffix):
    path=work/(name+'_'+suffix+'.json')
    return json.loads(path.read_text())
def job(file,*args):
    return subprocess.Popen([sys.executable,str(here/(file+'.py')),*args])
def evaluate(name):
    with np.load(work/(name+'.npz')) as z:
        if len(z['q'])!=16001 or int(z['limits_hit']) or int(z['bad_pairs']):
            print(name,'incomplete or rigid collision',flush=True)
            return
        lo=float(z['tension_low'])
        print(name,lo,flush=True)
        if lo<=0:
            return
    p=job('nip_validate',name,'task')
    b=job('nip_all',name)
    if p.wait() or b.wait():raise RuntimeError(name)
    if test(name,'audit')['pass'] and all(test(name,x)['clear'] for x in ('left','right')) and not test(name,'hub')['full']['over_0p01mm']:
        print(name,'passing initial gates',flush=True)
        p=job('nip_validate',name,'hands')
        b=job('nip_validate',name,'web')
        if p.wait() or b.wait():raise RuntimeError(name)
        print(name,'hands',test(name,'hands')['hand_clear'],'visible',max(test(name,'web')['penetration_mm']),flush=True)
if __name__=='__main__':
    start=time.monotonic()
    for key in sys.argv[1:]:
        while not zipfile.is_zipfile(work/(key+'.npz')):
            if time.monotonic()-start>900:raise TimeoutError(key)
            time.sleep(4)
        evaluate(key)
