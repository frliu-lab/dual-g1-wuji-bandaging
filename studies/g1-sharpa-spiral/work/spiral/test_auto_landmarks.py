import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

import auto_landmarks as auto


def hand(side=0):
    model = np.zeros((21,3))
    for i in range(5):
        s = i*4+1
        model[s:s+4,0] = (.043-i*.021)*(1-2*side)
        model[s:s+4,1] = [.062,.1,.115,.124]
        model[s:s+4,2] = [0,.003,.024,.04]
    model[1:5,1] *= .65
    return model


class TestReconstruction(unittest.TestCase):
    def test_crop_and_metric_transform(self):
        for view in auto.VIEWS:
            m,r = auto.matrix(*view[:-1])
            xyz = hand()
            uv = xyz[:,:2]*2200+[560.,310.]
            aug = xyz.copy()+[.02,.01,.01]
            aug[:,:2] = aug[:,:2]@r.T
            image,metric = auto.project_back(uv@m[:,:2].T+m[:,2],aug,m,r)
            np.testing.assert_allclose(image,uv)
            np.testing.assert_allclose(metric,xyz,atol=1e-14)

    def test_occluded_rotating_hand(self):
        t = np.linspace(0.,1.,100)
        ref = hand()
        rotation = Rotation.from_euler('z',t[:,None]*2.5).as_matrix()
        series = ref@rotation
        uv = series[:,:,:2]*1900+[551,426]
        conf = np.ones(len(t))
        conf[25:68] = 0.
        series[conf==0] = np.nan
        uv[conf==0] = np.nan
        xyz,pixels = auto.reconstruct(series,uv,conf)
        measured = auto.lengths(xyz[:,1:]-xyz[:,auto.PARENTS])
        np.testing.assert_allclose(measured,np.broadcast_to(measured[0],measured.shape),atol=1.e-10)
        self.assertTrue(np.isfinite(pixels).all())
        self.assertLess(np.max(abs(xyz[48]-ref@rotation[48])),.001)
        self.assertEqual(auto.gaps(conf>0),[[25,68]])

    def test_patient_and_side_swaps(self):
        right = hand()@Rotation.from_euler('z',.8).as_matrix()
        left = hand(1)@Rotation.from_euler('z',-.8).as_matrix()
        views = np.stack([right,left,right,left])
        uv = views[:,:,:2]*1700+np.array([[431,166],[910,351],[1033,170],[438,251]])[:,None]
        examples = dict(pixels=uv,world=views,category=np.array([.98,-.95,.99,-.99]))
        ok,_,_ = auto.admissible(examples,0)
        np.testing.assert_array_equal(ok,[True,False,False,False])
        ok,_,_ = auto.admissible(examples,1)
        np.testing.assert_array_equal(ok,[False,True,False,False])

    def test_inverted_camera_palm_before_gap(self):
        points = np.tile(hand(1),(100,1,1))
        points[50:55] = points[50:55]@Rotation.from_euler('z',3.14).as_matrix()
        conf = np.ones(len(points))
        conf[55:76] = 0.
        points[conf==0.] = np.nan
        pixels = points[:,:,:2]*2000+[790,324]
        xyz,_,used = auto.reconstruct(points,pixels,conf,return_mask=True)
        self.assertFalse(used[50:76].any())
        self.assertTrue(used[49] and used[76])
        self.assertLess(np.max(auto.lengths(np.diff(xyz,axis=0))),.002)
        local = xyz@auto.palm_basis(xyz)
        np.testing.assert_allclose(local,np.broadcast_to(local[0],local.shape),atol=1.e-10)

    def test_sparse_evidence_fails(self):
        with self.assertRaises(ValueError):
            auto.reconstruct(np.zeros((34,21,3)),np.zeros((34,21,2)),np.zeros(34))


if __name__=='__main__':
    unittest.main()
