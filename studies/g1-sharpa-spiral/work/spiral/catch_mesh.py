"""Left hand vs its own palm at every solver step of the fourth handover."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from catch_evidence import SAMPLES, WINDOW, ROOT
from catch_check import solver_window
from nip_release import require
from scene import build
from settle_palm import pose_reports


def inspect(m,case,config,dt):
    name = case+('Half' if dt==.00025 else '')
    native = solver_window(name,dt,config)
    hz = round(1/dt)
    lo,hi = [round((t-SAMPLES[0])*hz) for t in WINDOW]
    with np.load(ROOT/(name+'.npz')) as z:
        np.testing.assert_array_equal(native[::hz//500],z['body_q'][5840:6360,29:51])
        require(float(z['dt'])==dt,'wrong physics trace')
    require(native.shape==(round(1.04*hz),22) and hi-lo==hz,'native time grid')
    # Only relative transforms matter for same-hand tests. Keep the root at
    # rest and restore all 22 left finger angles, in the model's joint order.
    q = np.tile(m.qpos0,(hi-lo,1))
    q[:,29:51] = native[lo:hi]
    check = pose_reports(m,q,np.arange(len(q)))
    tested = {k:v for k,v in check['checked_by_mesh'].items() if k.startswith('left_')}
    require(len(tested)==26 and all(v==hz for v in tested.values()),'left mesh coverage')
    require(not any(k.startswith('left_') for k in check['by_mesh']),'left palm contact')
    return dict(name=name,hz=hz,frames=len(q),mesh_counts=tested,frames_intersecting=0,
                native_sha256=hashlib.sha256(native.tobytes()).hexdigest(),
                installation=check['installation']['left_thumb_CMC_VL'])


def run(case):
    cfg = json.loads(Path(__file__).with_name('nip_cases.json').read_text())[case]
    m = build('bare')
    data = dict(case=case,window_s=WINDOW,checks=[inspect(m,case,cfg,dt) for dt in (.0005,.00025)])
    (ROOT/(case+'_native_palm.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    print(case,'checked left palm at both solver rates')


if __name__=='__main__':
    run(sys.argv[1])
