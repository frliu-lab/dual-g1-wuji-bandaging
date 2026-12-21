"""Controller and measurement regressions for the fourth handover."""
import unittest
from types import SimpleNamespace
import numpy as np
from winding_support import TransferSupport
from test_poise import AXIS, NORMAL, command
from canopy_evidence import average, goals
from reserve_plan import prepare


class Canopy(unittest.TestCase):
    def test_mean_uses_every_joint_and_does_not_cancel(self):
        for hz in (500,2000,4000):
            t=np.arange(round(1.04*hz))/hz
            q=np.zeros((len(t),22))
            q[:,[0,15]]=t[:,None]**3*np.array([1.,-1.])
            a=average(q,hz)
            self.assertEqual(a['samples'],hz)
            self.assertAlmostEqual(a['update_energy_share'],500./hz,places=5)
            self.assertAlmostEqual(a['rms'],6/np.sqrt(11),places=4)
            self.assertAlmostEqual(a['mean_abs'],6/11,places=4)
            q[:]=0.
            q[0,3]=99.
            self.assertEqual(average(q,hz)['rms'],0.)
            q[125,4]=np.nan
            with self.assertRaises(ValueError):
                average(q,hz)

    def test_causal_receiver(self):
        from wbc_drive import WholeDrive
        for dt in (.0005,.00025):
            ctrl=SimpleNamespace(dt=dt,touch_ms=.5,touch_state=np.zeros(22))
            raw=np.arange(44)/1000.
            value=raw.copy()
            WholeDrive.shape_touch(ctrl,value,12.)
            np.testing.assert_array_equal(value[:22],raw[:22])
            np.testing.assert_allclose(value[22:],raw[22:]*dt/(dt+.0005))
            value=raw.copy()
            WholeDrive.shape_touch(ctrl,value,12.+dt)
            np.testing.assert_allclose(value[22:],raw[22:]*(1-(.0005/(.0005+dt))**2))
            outside=-raw.copy()
            WholeDrive.shape_touch(ctrl,outside,13.1)
            np.testing.assert_array_equal(outside,-raw)

    def test_tracking_damping(self):
        from wbc_drive import WholeDrive
        for dt in (.0005,.00025):
            ctrl=SimpleNamespace(dt=dt,rate_damping=.7,rate_state=np.zeros(22))
            kd=np.linspace(.04,.8,44)
            err=np.linspace(-.2,.3,44)
            act=np.zeros(44)
            WholeDrive.damp_receiver(ctrl,act,err,kd,12.)
            np.testing.assert_array_equal(act[:22],0.)
            np.testing.assert_allclose(act[22:],.7*kd[22:]*err[22:]*(.008/(.008+dt)))
            for j in range(round(.25/dt)):
                act.fill(0)
                WholeDrive.damp_receiver(ctrl,act,err,kd,12.+j*dt)
            np.testing.assert_allclose(act,0.,atol=1.e-10)
            act.fill(0)
            WholeDrive.damp_receiver(ctrl,act,-err,kd,13.)
            np.testing.assert_array_equal(act,0.)

    def test_contact_ramps_are_normal_only(self):
        c=TransferSupport(dict(index_arc=.12,middle_arc=.14))
        for t in (3.,6.255,6.32,6.54):
            ref,load=command(TransferSupport({}),t)
            a,b=command(c,t)
            np.testing.assert_array_equal(load,b)
            delta=a-ref
            np.testing.assert_allclose(delta[:4],0.)
            np.testing.assert_allclose(np.cross(delta[4:],NORMAL[4:]),0.,atol=1.e-12)
            if t in (3.,6.54):
                np.testing.assert_array_equal(delta,0.)
            else:
                self.assertTrue(np.any(delta))

    def test_ready_and_offload(self):
        ctrl=TransferSupport(dict(offload_mm=.2,middle_yield=.14))
        for t in (0.,1.,6.55,6.69,7.,13.):
            for loaded in (0.,.08):
                f=np.arange(1.,7.)
                ctrl.load(t,.4,f,[.08,loaded])
                x=np.zeros((6,3))
                ctrl.guide(x,AXIS,NORMAL)
                expect=command(TransferSupport({}),t)[0]
                if t==6.69:
                    if loaded:expect[1]-=.0002*AXIS
                    expect[5]+=.00014*NORMAL[5]
                np.testing.assert_allclose(x,expect,atol=1.e-12)

    def test_thumb_compensation(self):
        rng=np.random.default_rng(17)
        J=rng.normal(size=(9,20))
        def contact(q,full):
            x=(J@q[29:49]).reshape(3,3)
            return (x,J) if full else x
        t=np.arange(0.,32.,.008)
        poses=[]
        for shift in (0.,.031):
            a=np.zeros((len(t),58))
            prepare(a,t,.008,contact,TransferSupport(dict(local_thumb=1,palm_bias=.19,
                                                       thumb_space=shift,bias_weight=.25)))
            poses.append(a)
        delta=poses[1]-poses[0]
        np.testing.assert_allclose(delta[:,29:49]@J.T,0.,atol=1.e-10)
        np.testing.assert_allclose(delta[:,0:29],0.)
        np.testing.assert_allclose(delta[(t<.74)|(t>28.43)],0.,atol=1.e-12)
        np.testing.assert_allclose(np.degrees(delta[(t>1.3)&(t<27.9),37]),-.031,atol=1.e-9)

    def test_parameters(self):
        for field,x in [('thumb_space',.25),('touch_ms',-1),('offload_mm',-.8),
                        ('share_extend',.26),('middle_yield',.5),('rate_damping',1.4),('middle_arc',.5)]:
            with self.assertRaises(ValueError):
                TransferSupport({field:x})

    def test_native_gates(self):
        mean=dict(rms=2.,mean_abs=1.,peak=4.)
        updated=dict(rms=1.95,mean_abs=.9,peak=3.99)
        row=dict(gap_mm=.05,path_mm=[0,4.35,0,0,.09,0],drift_mm=2.88,
                 min_N=.12,p01_N=.14,max_N=.82,std_N=.128)
        old=dict(gap_mm=.049,path_mm=[0,4.36,0,0,.08,0])
        p=dict(dt_ms=.5,after=row,before=old,before_mean=mean,after_mean=updated,
               before_common=mean.copy(),after_common=updated.copy(),
               before_solver_gap_mm=.049,solver_gap_mm=.05,
               precut=dict(nonpositive_steps=0,min_N=.01))
        self.assertTrue(all(goals(p).values()))
        p['after_common']['rms']=2.1
        self.assertFalse(goals(p)['common_rms'])
        row['path_mm'][1]=4.37
        self.assertFalse(goals(p)['right_index'])
        updated['mean_abs']=1.
        self.assertFalse(goals(p)['native_mean'])
        p['solver_gap_mm']=.047
        self.assertFalse(goals(p)['clearance'])


if __name__=='__main__':
    unittest.main()
