"""No assets or motion playback required for these controller regressions."""
import unittest
import numpy as np

from glide_evidence import unload
from glide_check import improves
from winding_support import TransferSupport

class TestReelRelease(unittest.TestCase):
    def test_right_finish_preserves_pad_centres(self):
        from velvet_place import ease_plan
        t=np.arange(26.,27.,.002)
        command=np.zeros((len(t),58))
        command[t>=26.5,:29]=.012
        old=command.copy()
        jac=np.zeros((9,29))
        jac[:,:9]=np.eye(9)
        jac[:,9:18]=.1*np.eye(9)
        def pose(q,derivative):
            pads=(jac@q[:29]).reshape(3,3)
            return (pads,jac) if derivative else pads
        ease_plan(command,t,.002,33.,pose,center=26.5,start=0,radius=.34,joints=29)
        np.testing.assert_allclose(command[:,:29]@jac.T,old[:,:29]@jac.T,atol=1.e-10)
        np.testing.assert_array_equal(command[:,29:],old[:,29:])
        self.assertLess(abs(np.diff(command[:,24],3)).max(),1e-4)

    @staticmethod
    def fake(dt):
        t = np.arange(round(7.96/dt))*dt
        block = (t+1.e-8)%4.
        z = np.zeros((len(t),6))
        z[:,0] = (block<.84)|(block>=2.32)
        z[:,1] = .2*(block<.86)
        z[:,2] = 47.+np.clip((block-.84)*150,0,18.)
        z[:,3] = (block-.86)*10
        z[:,4] = 60.
        z[:,5] = .8
        return z

    def test_keeps_contacts_below_half_newton(self):
        for dt in (.0005,.00025):
            z = self.fake(dt)
            a,b = unload(z,dt)
            for item in (a,b):
                self.assertAlmostEqual(item['contact_motion_mm'],1.2)
                self.assertAlmostEqual(item['force_weighted_Nmm'],.24)
                self.assertAlmostEqual(item['duration_ms'],20.)
                self.assertGreater(item['free_before_rim_ms'],59.)
            z[round(.925/dt),1] = .05
            self.assertLess(unload(z,dt)[0]['free_before_rim_ms'],0.)

    def test_rejects_missing_and_invalid_samples(self):
        z = self.fake(.0005)
        with self.assertRaises(ValueError):
            unload(z[:-1],.0005)
        with self.assertRaises(ValueError):
            unload(z,.00025)
        z[200,2] = np.nan
        with self.assertRaises(ValueError):
            unload(z,.0005)

    def test_moment_scoped_to_receiver(self):
        loop = TransferSupport(dict(moment_first=1.,moment_next=2.,follow_mp=.42,follow_back=.61))
        A = np.array([0.,0.,1.])
        normal = np.tile([1.,0.,0.], (6,1))
        def step(t,ready):
            loop.load(t,.18,np.full(6,3.),[ready,.15])
            dx = np.zeros_like(normal)
            loop.guide(dx,A,normal)
            cmd = np.zeros(58)
            loop.finger_target(cmd)
            return dx,cmd
        for t,mm,deg in ((.89,1.,.42),(4.89,2.,.61)):
            dx,cmd=step(t,.085)
            np.testing.assert_allclose(dx[:3,2],.001*mm)
            np.testing.assert_array_equal(dx[3:],0.)
            self.assertAlmostEqual(np.rad2deg(cmd[45]),-deg)
            dx,cmd=step(t,0.)
            np.testing.assert_array_equal(dx,0.)
            np.testing.assert_array_equal(cmd,0.)
        for t in (0.,2.,4.5,6.2,9.,18.):
            dx,cmd=step(t,.12)
            np.testing.assert_array_equal(dx,0.)
            np.testing.assert_array_equal(cmd,0.)

    def test_both_releases_and_both_measures(self):
        def row(dist,force):
            e = dict(phase='release',path_mm=dist,contact_ms=20)
            detail = dict(free_before_rim_ms=40,radial_gap_at_rim_mm=.3,contact_motion_mm=2.,duration_ms=20.)
            return dict(drag=dict(weak_path_mm=dist*2,open_path_mm=dist*2,
                            events=[e,{},e.copy(),{}]),
                        release_detail=[detail,detail.copy()],min_N=force,winding_std_N=.13,
                        path_by_pad_mm=[0,0,0,0,dist],left_index_intervals_mm=[0,0,dist])
        a,b = row(11.,.105),row(1.,.117)
        self.assertTrue(all(improves(a,b).values()))
        self.assertFalse(all(improves(a,dict(b,min_N=.105)).values()))
        b['release_detail'][1]['free_before_rim_ms']=0.
        self.assertFalse(improves(a,b)['solver_release'])
        b['drag']['events'][2]['path_mm']=7.
        self.assertFalse(improves(a,b)['both_releases'])

if __name__=='__main__':
    unittest.main()

