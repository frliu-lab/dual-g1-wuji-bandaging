import unittest
import numpy as np
from auto_plan import REGULAR,GRID,TICKS,availability,image_excursion,config
from auto_guard import contacted,smooth_residual
from auto_quality import judge,onset
from auto_accept import alignment


class PlanTests(unittest.TestCase):
    def test_native_contact_not_aliased(self):
        force=np.zeros((16001,6))
        force[TICKS[100]+9,0]=3
        result=availability(force)
        self.assertEqual(result[100,0],0)
        self.assertEqual(result[100,1],1)
        self.assertTrue((result[[0,-1]]==0).all())

    def test_dual_load_no_carry(self):
        force=np.ones((16001,6))
        self.assertEqual(contacted(force).sum(),0)
        force[:,:3]=0
        self.assertEqual(contacted(force)[95].tolist(),[0,1])

    def test_occlusion_not_used_for_translation(self):
        uv=np.zeros((200,2,21,2))
        uv[:,1,:,0]=GRID[:,None]*20
        conf=np.ones((200,2))
        conf[105:167]=0
        a=image_excursion(uv,conf)
        uv[105:167]=1.e5
        np.testing.assert_array_equal(a,image_excursion(uv,conf))
        self.assertTrue(np.all(a[:,:,0]==0))
        self.assertTrue(np.all(a[:,0,:]==0))
        self.assertGreater(np.ptp(a[:,1,1]),.8)

    def test_target_not_replay(self):
        zero=np.zeros((200,2,29))
        vis=np.ones((200,2))
        target=np.full((200,2,22),.20)
        cmd=zero+.07
        expect=alignment(zero,cmd,target,vis,vis,cmd,vis)
        self.assertEqual(len(expect),2)
        for bad in (zero,-cmd):
            with self.assertRaises(ValueError):
                alignment(zero,bad,target,vis,vis,cmd,vis)
        wrong=cmd.copy()
        wrong[:,1,7:]=0
        with self.assertRaises(ValueError):
            alignment(zero,wrong,target,vis,vis,cmd,vis)

    def test_smoothing_respects_contact_mask(self):
        d=np.zeros((200,3))
        d[20:61,0]=.17
        d[80:100,1]=-.08
        sm=smooth_residual(d,REGULAR['avx17'])
        self.assertTrue(np.all(sm[d==0]==0))
        self.assertTrue(np.all(sm*d>=0.))
        self.assertLess(abs(np.diff(sm,n=3,axis=0)).max(),.01)

    def test_new_contact_spike_veto(self):
        ref=dict(jerk_rms_rad_s3_RL=[110.,80.],fourth_left_jerk=dict(peak=9000.),
                 slip_mm_RL_tripods=[1.]*6,tension_min_max_N=[.1,.5],uncut_min_N=.04)
        case=dict(hz=4000,measured=dict(baseline=ref,retarget=dict(ref)))
        self.assertTrue(judge([case])[0]['passed'])
        case['measured']['retarget']['fourth_left_jerk']=dict(peak=11000.)
        self.assertFalse(judge([case])[0]['passed'])

    def test_native_contact_impulse(self):
        for hz in (2000,4000):
            f=np.zeros((round(7.96*hz),6))
            i=round(6.3*hz)
            f[i:,1]=.17
            np.testing.assert_allclose(onset(f,hz)['index_impulse_10_20_mNs'],[1.7,3.4])
            f[i+1,1]=0.
            with self.assertRaises(ValueError):
                onset(f,hz)

    def test_config_isolation(self):
        c=config('avx10')
        self.assertTrue(c['fit'].endswith('+avx10_ref'))
        c['fit']='test'
        self.assertTrue(config('avx10')['fit'].endswith('+avx10_ref'))


if __name__=='__main__':
    unittest.main()
