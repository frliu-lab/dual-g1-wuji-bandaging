"""Tests on synthetic input independent of winding poses and video detection."""
import json
import unittest

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import auto_sharpa as sh


def poses(n):
    q = np.tile(sh.REST,(n,2,1))
    ramp = np.linspace(0.,1.,n)
    q[:,0,0] += .32*ramp
    q[:,1,0] -= .16*ramp
    q[:,0,5] += .38*ramp
    q[:,1,9] += .36*ramp
    q[:,0,13] += .25*ramp
    q[:,1,18] += .32*ramp
    return q


class Mapping(unittest.TestCase):
    def test_world_frame_scale_order_and_roundtrip(self):
        q = poses(18)
        p = sh.fk_hands(q)
        transforms = Rotation.from_rotvec(np.random.default_rng(4).normal(size=(36,3))).as_matrix()
        R = transforms.reshape(18,2,3,3)
        world = np.array([.83,1.24])[None,:,None,None] * (p @ R.swapaxes(-1,-2))
        world += np.array([.45,-.21,.86])
        for i,side in enumerate(sh.SIDES):
            np.testing.assert_allclose(sh.palm_rotation(world[:,i],side),R[:,i],atol=1.e-12)
        fit, report = sh.map_hands(world,np.ones((18,2)))
        self.assertEqual(fit.shape,(18,2,22))
        json.dumps(report,allow_nan=False)
        np.testing.assert_allclose(fit,q,atol=.008)
        for side,info in zip(sh.SIDES,report['hands']):
            self.assertEqual(info['names'][0],side+'_thumb_CMC_FE')
            self.assertEqual(info['names'][-1],side+'_pinky_DIP')
            self.assertLess(info['target_tip_p95_mm'],.1)
            self.assertEqual(info['collision_frames'],0)

    def test_analytic_jacobians_both_hands(self):
        q = sh.REST+.073
        h = 1.e-6
        def points(angles):
            return sh.fk_hands(np.repeat(angles[:,None,:],2,axis=1))
        numeric = (points(q+h*np.eye(22))-points(q-h*np.eye(22)))/(2*h)
        for i,side in enumerate(sh.SIDES):
            m,pads,_ = sh._chain(side)
            d = mj.MjData(m)
            d.qpos[:] = q
            mj.mj_fwdPosition(m,d)
            J = sh._jacobian(d,sh._points(d,pads))
            np.testing.assert_allclose(J,numeric[:,i].transpose(1,2,0),atol=1.e-8)

    def test_mirror_same_joint_sign(self):
        q = poses(9)
        q[:,1] = q[:,0]
        p = sh.fk_hands(q)
        p[:,1] = p[:,0] * [1.,-1.,1.]
        fit,_ = sh.map_hands(p,np.ones((9,2)))
        np.testing.assert_allclose(fit[:,0],fit[:,1],atol=.0003)

    def test_missing_measurements_have_no_effect(self):
        p = sh.fk_hands(poses(16))
        confidence = np.ones((16,2))
        confidence[4:9,0] = 0.
        confidence[12:,1] = 0.
        a, report = sh.map_hands(p,confidence)
        p[confidence==0] = np.nan
        b, _ = sh.map_hands(p,confidence)
        np.testing.assert_allclose(a,b,atol=1.e-11)
        self.assertEqual([x['observed_frames'] for x in report['hands']],[11,12])
        self.assertTrue(np.isfinite(b).all())

    def test_sudden_motion_respects_bounds(self):
        q = poses(19)
        q[10:,:,0] = 1.6
        q[10:,:,5] = 1.4
        q[10:,:,9] = 1.1
        for fps in (25.,40.):
            fit,_ = sh.map_hands(sh.fk_hands(q),np.ones((len(q),2)),fps=fps)
            self.assertLessEqual(abs(np.diff(fit,axis=0)).max()*fps,sh.SPEED+1.e-6)
            self.assertLessEqual(abs(np.diff(fit,n=2,axis=0)).max()*fps**2,sh.ACCEL+1.e-5)
            for i,side in enumerate(sh.SIDES):
                m,_,_ = sh._chain(side)
                self.assertTrue(np.all(fit[:,i] > m.jnt_range[:,0]))
                self.assertTrue(np.all(fit[:,i] < m.jnt_range[:,1]))

    def test_reject_unsupported_observations(self):
        p = sh.fk_hands(poses(2))
        for x,c in [(p,np.zeros((2,2))), (p,np.full((2,2),1.5)), (p,np.ones((2,1))),
                    (p[:,:,:20],np.ones((2,2))), (p*np.nan,np.ones((2,2))),
                    (p*0,np.ones((2,2)))]:
            with self.assertRaises(ValueError):
                sh.map_hands(x,c)


if __name__ == '__main__':
    unittest.main()
