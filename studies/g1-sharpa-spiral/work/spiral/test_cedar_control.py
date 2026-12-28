"""Command-space tests, independent of the archived trajectories."""
import importlib.util
import unittest
import numpy as np

from cedar_posture import posture, compensate, transfer_map
from winding_support import TransferSupport


class Flow(unittest.TestCase):
    def test_continuous_cycle(self):
        t = np.arange(16001)/500.
        x = posture(t, 0., 0., flow=.85, balance=1.)
        np.testing.assert_array_equal(x[(t <= 4.55) | (t >= 15.6)], 0.)
        np.testing.assert_array_equal(x[:,3], -x[:,5])
        np.testing.assert_allclose(x[2800:4779], x[4800:6779], atol=1e-15)
        v = np.gradient(x, .002, axis=0)
        self.assertGreater(np.linalg.norm(v[2800:6781,3:],axis=1).min(), .02)
        self.assertLess(abs(np.diff(v,axis=0)).max()*500., 1.)
        for hz in (2000,4000):
            np.testing.assert_allclose(posture(np.arange(32*hz+1)/hz,0.,0.,flow=.85,balance=1.)[::hz//500], x)

    def test_exclusive_settings(self):
        for name in ('body_smooth', 'body_balance', 'body_map'):
            with self.assertRaises(ValueError):
                TransferSupport({name:1.})
        for option in (dict(body_flow=-1.),dict(body_finish=1.),dict(body_wrap=1.),
                       dict(body_balance=1.01),dict(body_smooth=np.nan),dict(body_map=np.inf)):
            with self.assertRaises(ValueError):
                TransferSupport({'body_flow':1.,**option})

    @unittest.skipUnless(importlib.util.find_spec('mujoco'), 'needs MuJoCo')
    def test_feedback_in_new_shoulder_frame(self):
        # Independent two-arm fixture with the same free-base and waist ordering.
        import mujoco as mj
        def chain(axes):
            return ''.join(f'<body pos=".03 .01 .02"><joint axis="{a}"/><geom size=".01"/>' for a in axes)
        xyz = ['1 0 0','0 1 0','0 0 1']
        def arm(side):
            return (chain((xyz*3)[:7])+f'<body name="{side}_wrist_yaw_link" pos=".04 0 0"/>'+'</body>'*7)
        xml = ('<mujoco><worldbody><body><freejoint/><geom size=".02"/>'+chain(xyz*4+xyz[::-1])+
               arm('right')+arm('left')+'</body>'*16+'</worldbody></mujoco>')
        m = mj.MjModel.from_xml_string(xml)
        d = mj.MjData(m)
        ids = np.arange(22,36)
        u = np.sin(np.arange(14))*.78
        q0 = m.qpos0.copy()
        p = np.array([.0004,.00018,-.0005,.009,.002,-.009,.007])
        def wrists(q, pose):
            d.qpos[:] = q0
            d.qpos[ids] = q
            d.qpos[:3] += pose[:3]
            d.qpos[3:5] = [np.cos(pose[3]/2),np.sin(pose[3]/2)]
            d.qpos[19:22] += pose[4:]
            mj.mj_kinematics(m,d)
            names = [m.body(s+'_wrist_yaw_link').id for s in ['right','left']]
            return np.c_[d.xpos[names],d.xmat[names]]
        poses = np.stack([np.zeros(7),p])
        nominal = np.stack([u,u])
        offset = compensate(m,q0,ids,nominal,poses)
        mat = transfer_map(m,q0,ids,nominal,offset,poses)
        np.testing.assert_array_equal(mat[0],0.)
        np.testing.assert_allclose(wrists(u,poses[0]),wrists(u+offset[1],p),atol=1.e-8)
        delta = np.cos(np.arange(14))*.0001
        err = wrists(u+delta,poses[0])
        raw = u+offset[1]+delta
        remap = raw+(mat[1]@delta.reshape(2,7,1)).ravel()
        self.assertLess(np.linalg.norm(wrists(remap,p)-err),.01*np.linalg.norm(wrists(raw,p)-err))
        np.testing.assert_array_equal(q0,m.qpos0)


if __name__ == '__main__':
    unittest.main()
