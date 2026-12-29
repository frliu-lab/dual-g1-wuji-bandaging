"""Regression checks for repeated-cycle fitting and block isolation."""
import json
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
import occl_infer as oc


def track():
    t = 2*np.pi*np.arange(200)/100.
    wrist = np.zeros((21,3))
    for f in range(5):
        wrist[1+4*f:5+4*f] = np.array([[.018*(2-f),.06+.022*i,.01*i] for i in range(4)])
    rot = Rotation.from_euler('z',.65*np.sin(t[:,None])).as_matrix()
    x = np.repeat((wrist@rot.transpose(0,2,1))[:,None],2,axis=1)
    x[:,1,:,0] *= -1
    conf = np.full((200,2),.7)
    conf[9:37,1] = 0.
    conf[147:177,1] = 0.
    raw = x.copy()
    raw[conf==0] = np.nan
    return dict(xyz=x,measured_xyz=raw,observed=conf>0.,confidence=conf)


class Occlusion(unittest.TestCase):
    def test_invariants(self):
        z = track()
        original = z['xyz'].copy()
        r = oc.infer(z)
        json.dumps(r['metrics'],allow_nan=False)
        np.testing.assert_array_equal(z['xyz'],original)
        np.testing.assert_array_equal(r['observed'],z['observed'])
        known = z['observed']
        for key in ('xyz','confidence'):
            np.testing.assert_array_equal(r[key][known],z[key][known])
            np.testing.assert_array_equal(r[key][:,0],z[key][:,0])
        self.assertTrue(np.all((r['confidence'][~known]>0.)&(r['confidence'][~known]<.12)))
        np.testing.assert_array_equal(r['xyz'][:,:,0],0.)
        lengths = np.linalg.norm(r['xyz'][:,1,1:]-r['xyz'][:,1,oc.PARENTS],axis=-1)
        np.testing.assert_allclose(np.ptp(lengths,axis=0),0.,atol=1e-12)
        self.assertEqual(r['metrics']['cycle_frames'],100)
        self.assertGreater(np.max(r['cycle_weight']),.5)
        scores = r['metrics']['validation']['scores']
        self.assertLess(scores['cycle']['mpjpe_mm'],scores['linear']['mpjpe_mm'])

    def test_held_out_frames_never_enter_training(self):
        z = track()
        raw = z['measured_xyz'][:,1].copy()
        weight = z['confidence'][:,1].copy()
        weight[64:80] = 0
        original = oc._solve(raw,weight,100)
        raw[64:80] = np.random.default_rng(3).normal(size=(16,21,3))
        modified = oc._solve(raw,weight,100)
        for a,b in zip(original,modified):
            np.testing.assert_array_equal(a,b)

    def test_measured_input_only(self):
        z = track()
        z['xyz'][~z['observed']] = np.nan
        a = oc.infer(z)
        z['xyz'][~z['observed']] = 99.
        b = oc.infer(z)
        np.testing.assert_array_equal(a['xyz'],b['xyz'])
        self.assertTrue(np.isfinite(a['xyz']).all())
        self.assertEqual(a['metrics']['validation']['held_out_frames'],142)

    def test_retracking_excludes_conditional_and_test_crops(self):
        z = track()
        raw = z['measured_xyz'][:,1]
        conf = z['confidence'][:,1]
        excluded = []
        def selector(rows, side):
            self.assertEqual(side,1)
            self.assertTrue(np.all(rows['view']==0))
            keep = np.isin(np.arange(200),rows['frame'])
            excluded.append(np.flatnonzero(~keep))
            return raw,None,conf*keep,None,None
        proposals = dict(frame=np.tile(np.arange(200),2),
                         view=np.repeat([0,len(oc.VIEWS)],200))
        with patch.object(oc,'select',selector):
            scores = oc._validation(raw,conf,100,proposals)
        for indices,row in zip(excluded,scores['folds'],strict=True):
            np.testing.assert_array_equal(indices,np.arange(row['start'],row['stop']))


if __name__ == '__main__':
    unittest.main()
