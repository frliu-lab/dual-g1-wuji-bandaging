import unittest
import numpy as np
from winding_support import TransferSupport
from settle_plan import reserve
from settle_check import improves

class TestSettle(unittest.TestCase):
    def test_moving_edge_crossing_with_all_vertices_outside(self):
        from settle_palm import Boxes,tests
        face=np.array([[0,1,2]],dtype=np.int64)
        a=Boxes(np.array([[-2.,0.,1.],[2.,0.,1.],[0.,0.,-1.]])*.01,face)
        b=Boxes(np.array([[-2.,-1.,0.],[2.,-1.,0.],[0.,1.,0.]])*.01,face)
        rot=np.tile(np.eye(3),(5,1,1))
        t=np.zeros((5,3))
        t[:,1]=[.015,.003,.0,-.003,-.015]
        hits=tests(a,b,rot,t,np.arange(100,105),margin=.1)
        self.assertEqual(set(hits),{101,102,103})

    def test_palm_audit_rejects_short_and_stale_runs(self):
        import tempfile,json,settle_palm
        from pathlib import Path
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as tmp, patch.object(settle_palm,'folder',Path(tmp)):
            path=Path(tmp)/'trial_palm.json'
            record=dict(name='trial',sha256='A',hz=500,frames=16000,first_index=0,
                        last_index=15999,visual_meshes=56,pairs_per_frame=52)
            path.write_text(json.dumps(record))
            for sha in ('A','B'):
                with self.assertRaisesRegex((ValueError,AssertionError,RuntimeError),'palm coverage'):
                    settle_palm.check('trial',sha)

    def test_thumb_reserve_holds_all_three_pad_centres(self):
        rng=np.random.default_rng(353)
        jac=rng.normal(size=(9,20))
        def pose(q, derivative):
            pads=(jac@q[29:49]).reshape(3,3)
            return (pads,jac) if derivative else pads
        t=np.arange(11.)
        nom=rng.normal(size=(len(t),58))*.1
        old=nom.copy()
        offset=-.86*np.sin(t*np.pi/10)
        reserve(nom,t,pose,offset)
        np.testing.assert_allclose(nom[:,29:49]@jac.T,old[:,29:49]@jac.T,atol=1.e-10)
        np.testing.assert_array_equal(nom[:,:29],old[:,:29])
        np.testing.assert_array_equal(nom[:,49:],old[:,49:])
        np.testing.assert_allclose(nom[:,37],old[:,37]+np.deg2rad(offset))

    def test_restore_forearm_clearance_only_when_held(self):
        adjust=TransferSupport(dict(middle_retreat=.65))
        for t,load,active in [(5.13,0.,False),(5.13,.10,True),(4.9,.10,False),(5.4,.12,False)]:
            adjust.load(t,.3,np.full(6,2.),[load,0.])
            command=np.zeros(58)
            adjust.finger_target(command)
            self.assertAlmostEqual(command[45],np.deg2rad(.65) if active else 0.)
            self.assertFalse(np.any(np.delete(command,45)))

    def test_reject_wrist_regression(self):
        def row(v):
            metrics={f'{name}_{hz}':dict(rms=v,peak=v*5.) for name in
                 ('arm','wrist','arm_hand','middle_PIP','fingers') for hz in (25,500)}
            return dict(chain=metrics,all_25=[v,10.],third_25=[v,10.],third_10hz=[v,10.],
                        drift_mm=v/15,path_mm=[1.]*6,release_mm=2.,third_release_mm=.7,
                        min_N=.12,max_N=.83,std_N=.131,p01_N=.134)
        a,b=row(30.),row(28.)
        self.assertTrue(all(improves(a,b).values()))
        b['chain']['wrist_500']['rms']=31.
        self.assertFalse(improves(a,b)['wrist_500'])

if __name__=='__main__':unittest.main()

