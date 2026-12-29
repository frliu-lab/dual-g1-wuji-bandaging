"""Checks for the mirrored MS-Human manipulation model using actual MuJoCo FK."""
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree

if __package__:
    from .bilateral import build_xml, MODEL
else:
    from bilateral import build_xml, MODEL


SOURCE = Path(__file__).resolve().parents[1]/'MS-Human-700'/MODEL
WORLD = np.array([1.,-1.,1.])
FLEX = ('FDPI','FDSI','FDPM','FDSM','FDPR','FDSR','FDPL','FDSL','FPL')


def initial(model,clear=True):
    d = mj.MjData(model)
    mj.mj_resetDataKeyframe(model,d,0)
    # The upstream single bottle grazes the right thumb at keyframe 0.
    # Move only that external object away for symmetric excitation tests.
    if clear:
        d.qpos[model.joint('objTx').qposadr] = 2.
    mj.mj_forward(model,d)
    return d


def paired_ids(m,kind):
    root = m.body('clavicle_r').id
    left = m.body('L_clavicle_r').id
    b = np.arange(root,left)
    ids = b if kind=='body' else np.flatnonzero(np.isin(getattr(m,kind+'_bodyid'),b))
    lookup = getattr(m,kind)
    return ids,np.array([lookup('L_'+lookup(i).name).id for i in ids])


class Bilateral(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.xml = build_xml(SOURCE)
        cls.m = mj.MjModel.from_xml_string(cls.xml)

    def test_original_arm_and_object(self):
        root = ET.fromstring(self.xml)
        self.assertIsNone(root.find('.//include'))
        files = [Path(el.get('file')) for el in root.iter() if el.get('file')]
        self.assertTrue(files and all(p.is_absolute() and p.exists() for p in files))
        m = self.m
        self.assertEqual((m.nq,m.nv,m.nu,m.na,m.neq,m.nexclude),(90,90,162,162,28,30))
        self.assertEqual(m.body_weldid[m.body('sternum').id],0)
        original = mj.MjModel.from_xml_path(str(SOURCE))
        d = initial(m,False)
        old = initial(original,False)
        np.testing.assert_array_equal(np.r_[d.qpos[:42],d.qpos[84:]],old.qpos)
        np.testing.assert_array_equal(d.qpos[:42],d.qpos[42:84])
        np.testing.assert_allclose(d.actuator_length[:81],old.actuator_length,atol=1.e-11)
        np.testing.assert_allclose(d.qfrc_bias[:42],old.qfrc_bias[:42],atol=1.e-10)
        self.assertEqual(old.ncon,d.ncon)
        self.assertTrue((d.qpos[:84]>=m.jnt_range[:84,0]).all())
        self.assertTrue((d.qpos[:84]<=m.jnt_range[:84,1]).all())

    def test_joint_axes_tendon_moments_contacts_equalities(self):
        m = self.m
        d = initial(m)
        for kind,k in (('joint',42),('actuator',81)):
            get = getattr(m,kind)
            for i in range(k):
                self.assertEqual(get(i+k).name,'L_'+get(i).name)
        for rhs,lhs in zip(m.actuator_trnid[:81,0],m.actuator_trnid[81:,0]):
            self.assertEqual(m.tendon(lhs).name,'L_'+m.tendon(rhs).name)
        self.assertTrue(np.all(m.actuator_dyntype==mj.mjtDyn.mjDYN_MUSCLE))
        for array in (m.actuator_gainprm,m.actuator_biasprm,m.actuator_lengthrange):
            np.testing.assert_array_equal(array[:81],array[81:])
        np.testing.assert_array_equal(m.jnt_range[:42],m.jnt_range[42:84])
        for idx in (m.eq_obj1id,m.eq_obj2id):
            np.testing.assert_array_equal(idx[:14]+42,idx[14:])
        np.testing.assert_array_equal(m.eq_data[:14],m.eq_data[14:])
        self.assertEqual(d.ncon,0)
        np.testing.assert_allclose(d.efc_pos[:14],d.efc_pos[14:28],atol=1.e-12)
        r,l = paired_ids(m,'body')
        np.testing.assert_allclose(m.body_mass[r],m.body_mass[l],atol=1.e-12)
        sites,left_sites = paired_ids(m,'site')
        gc,gl = paired_ids(m,'geom')
        for a in (m.geom_contype,m.geom_conaffinity,m.geom_friction):
            np.testing.assert_array_equal(a[gc],a[gl])
        for fraction in (0.,.30,.65):
            # Independent pose sweep checks unequal lever arms and sign errors.
            q = m.key_qpos[0,20:42]+fraction*(m.jnt_range[20:42,1]-m.key_qpos[0,20:42])
            q[17] = 2.72*q[12]
            d.qpos[20:42] = d.qpos[62:84] = q
            mj.mj_forward(m,d)
            np.testing.assert_allclose(d.xaxis[:42]*-WORLD,d.xaxis[42:84],atol=1.e-11)
            np.testing.assert_allclose(d.xanchor[:42]*WORLD,d.xanchor[42:84],atol=1.e-11)
            np.testing.assert_allclose(d.site_xpos[sites]*WORLD,d.site_xpos[left_sites],atol=1.e-11)
            np.testing.assert_allclose(d.actuator_length[:81],d.actuator_length[81:],atol=1.e-11)
            d.qvel[:42] = d.qvel[42:84] = np.cos(np.arange(42)*.83)
            mj.mj_forward(m,d)
            np.testing.assert_allclose(d.actuator_velocity[:81],d.actuator_velocity[81:],atol=1.e-10)

    def test_mesh_vertices(self):
        m = self.m
        d = initial(m)
        def points(g):
            mesh = m.geom_dataid[g]
            first = m.mesh_vertadr[mesh]
            v = m.mesh_vert[first:first+m.mesh_vertnum[mesh]]
            return v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        checked = 0
        for r,l in zip(*paired_ids(m,'geom')):
            if m.geom_type[r]!=mj.mjtGeom.mjGEOM_MESH:
                continue
            a,b = points(r)*WORLD,points(l)
            self.assertEqual(a.shape,b.shape)
            self.assertLess(cKDTree(a).query(b)[0].max(),2.e-7)
            self.assertLess(cKDTree(b).query(a)[0].max(),2.e-7)
            checked += 1
        self.assertEqual(checked,32)

    def test_muscle_driven_flexion_and_contacts(self):
        m = self.m
        d = initial(m)
        for name in FLEX:
            d.ctrl[m.actuator(name).id] = d.ctrl[m.actuator('L_'+name).id] = .18
        count = 0
        worst = 0.
        for _ in range(100):
            mj.mj_step(m,d)
            worst = max(worst,np.max(abs(d.qpos[:42]-d.qpos[42:84])))
            np.testing.assert_allclose(d.actuator_force[:81],d.actuator_force[81:],atol=1.e-8)
            grouped = [[],[]]
            for i,c in enumerate(d.contact):
                names = [m.geom(g).name for g in c.geom]
                side = int(any(n.startswith('L_') for n in names))
                force = np.zeros(6)
                mj.mj_contactForce(m,d,i,force)
                grouped[side].append((c.dist,force[0]))
            self.assertEqual(len(grouped[0]),len(grouped[1]))
            if grouped[0]:
                np.testing.assert_allclose(sorted(grouped[0]),sorted(grouped[1]),atol=1.e-7)
                count += 1
        self.assertGreater(count,0)
        self.assertLess(worst,1.e-8)
        self.assertGreater(d.qpos[25]-m.key_qpos[0,25],.30)
        self.assertGreater(d.qpos[26]-m.key_qpos[0,26],.30)
        self.assertFalse(d.warning.number.any())

    def test_independent_activation(self):
        m = self.m
        d = initial(m)
        d.ctrl[m.actuator('L_FDPI').id] = .25
        mj.mj_step(m,d,nstep=10)
        self.assertTrue((d.act[:81]==0.).all())
        self.assertGreater(d.act[81:].max(),.05)
        self.assertGreater(d.qpos[42+25]-d.qpos[25],.01)


if __name__=='__main__':
    unittest.main()
