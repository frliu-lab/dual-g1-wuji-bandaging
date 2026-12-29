"""Failure tests for the touch trigger and independent support checks."""
from pathlib import Path
import unittest
import sys
import numpy as np
import mujoco as mj
sys.path.insert(0,str(Path(__file__).resolve().parent))
try:
    from lift import Control
    from lift_plan import design, BASE
    from lift_scene import make
    from lift_replay import _structure
    from lift_check import filename, digest
    from sense import Touch
finally:
    sys.path.pop(0)

class FreeRollTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan=design()

    def test_roll_is_free(self):
        m,d,ids,roll=make(.0005,self.plan)
        b,_,_=_structure(m)
        self.assertAlmostEqual(d.qacc[-4],-9.81,places=7)
        self.assertFalse(d.xfrc_applied.any())
        m.body_gravcomp[b]=1.
        with self.assertRaises(ValueError):_structure(m)
        m.body_gravcomp[b]=0.
        m.dof_damping[-4]=.1
        with self.assertRaises(ValueError):_structure(m)

    def test_all_ten_must_be_loaded(self):
        m,d,ids,_=make(.0005,self.plan)
        for h,f in np.ndindex(2,5):
            c=Control(m,ids,self.plan)
            sample=np.zeros((2,6))
            sample[:,:5]=c.force
            # Reset an almost-complete trigger using just one missing digit.
            for j in range(72):
                sample[h,f]=0. if j==35 else c.force[f]
                c.cycle(m,d,1.8+.004*j,sample)
                if j<71:self.assertIsNone(c.start)
            self.assertAlmostEqual(c.start,1.8+.004*71)
        self.assertFalse(d.qfrc_applied.any())

    def test_sliding_speed_from_point_jacobians(self):
        import json
        path=BASE/'verified_lift.json'
        if not path.exists() or not filename('lift',4000).exists():
            self.skipTest('requires locally generated trajectories')
        for hz in (2000,4000):
            trace=filename('lift',hz)
            row=next(r for r in json.loads(path.read_text())['runs'] if r['path']==trace.name)
            self.assertEqual(row['sha256'],digest(trace))
            m,d,ids,roll=make(1./hz,self.plan)
            channels=Touch(m,roll,1./hz).channel_by_geom
            J0,J1=np.zeros((2,3,m.nv))
            with np.load(trace) as z:
                q,v,speed=z['q'],z['v'],z['slip_speed']
                for j in np.linspace(round(hz*float(z['lift_start'])),len(q)-1,45,dtype=int):
                    d.qpos[:]=q[j]
                    mj.mj_fwdPosition(m,d)
                    measured=np.zeros((2,6))
                    for c in d.contact:
                        a,b=map(int,c.geom)
                        if roll not in (a,b):continue
                        other=a if b==roll else b
                        if other not in channels:continue
                        slot=channels[other]
                        mj.mj_jac(m,d,J0,None,c.pos,m.geom_bodyid[roll])
                        mj.mj_jac(m,d,J1,None,c.pos,m.geom_bodyid[other])
                        w=(J0-J1)@v[j]
                        normal=c.frame[:3]
                        measured[slot]=max(measured[slot],np.linalg.norm(w-normal*(w@normal)))
                    np.testing.assert_allclose(measured,speed[j],rtol=1.e-7,atol=1.e-10)

if __name__=='__main__':
    unittest.main()
