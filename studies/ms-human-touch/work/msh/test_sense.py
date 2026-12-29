"""Exercise Touch against solved MuJoCo contacts and the original MS model."""
from pathlib import Path
import unittest

import mujoco as mj
import numpy as np

if __package__:
    from .sense import Touch
else:
    from sense import Touch


MODEL = Path(__file__).resolve().parents[1]/'MS-Human-700'/'MS-Human-700-Manipulation.xml'
SCENE = '''<mujoco>
  <option timestep=".001" cone="elliptic"/>
  <worldbody>
    <geom name="object" type="plane" size="2 2 .1"/>
    <body name="2distph" pos="0 0 .049">
      <freejoint/>
      <geom name="tip_a" size=".05" pos="0 -.06 0"/>
      <geom name="tip_b" size=".05" pos="0 .06 0"/>
    </body>
    <body name="L_3proxph" pos=".3 0 .049">
      <freejoint/><geom name="L_3proxph_skin_r" size=".05"/>
    </body>
    <body name="proximal_thumb" pos=".8 0 .4">
      <freejoint/><geom name="thumb" size=".05"/>
    </body>
    <body name="secondmc" pos=".89 0 .4">
      <freejoint/><geom name="palm" size=".05"/>
    </body>
  </worldbody>
</mujoco>'''


class TouchTest(unittest.TestCase):
    def setUp(self):
        self.m = mj.MjModel.from_xml_string(SCENE)
        self.d = mj.MjData(self.m)
        self.target = self.m.geom('object').id
        self.touch = Touch(self.m, [self.target], .001)
        self.d.qvel[0] = .3
        mj.mj_forward(self.m, self.d)

    def test_contact_filter_and_self_exclusion(self):
        t = self.touch
        normal = tangent = self_load = 0.
        for k, c in enumerate(self.d.contact):
            force = np.zeros(6)
            mj.mj_contactForce(self.m, self.d, k, force)
            if self.target not in c.geom:
                self_load += force[0]
            elif self.m.geom('tip_a').id in c.geom or self.m.geom('tip_b').id in c.geom:
                normal += force[0]
                tangent += np.linalg.norm(force[1:3])
        self.assertGreater(self_load, 0.)
        self.assertGreater(tangent, 0.)
        first = t.update(self.d)
        self.assertEqual(first.shape, (2, 6))
        self.assertEqual(t.count[0, 1], 2)
        self.assertEqual(t.count[1, 2], 1)
        self.assertGreater(first[1, 2], 0.)
        self.assertEqual(t.raw[0, 0], 0.)
        self.assertEqual(t.raw[0, 5], 0.)
        self.assertAlmostEqual(t.raw[0, 1], normal)
        self.assertAlmostEqual(t.shear[0, 1], tangent)
        self.assertAlmostEqual(first[0, 1], normal*(1.-np.exp(-.2)))
        self.d.qpos[2] += .3
        mj.mj_forward(self.m, self.d)
        second = t.update(self.d)
        self.assertAlmostEqual(second[0, 1], first[0, 1]*np.exp(-.2))
        self.assertEqual(t.count[0, 1], 0)
        self.assertEqual(t.raw[0, 1], 0.)
        t.reset()
        self.assertTrue(np.all(t.levels[t.available] == 0))
        self.assertTrue(np.all(t.levels[~t.available] == -1))

    def test_no_filter_and_rejection(self):
        t = Touch(self.m, self.target, .001, tau=0.)
        mj.mj_step(self.m, self.d)
        np.testing.assert_array_equal(t.update(self.d), t.raw)
        self.assertEqual(t.levels[0, 1], 3)
        for bad in ([], [-1], [self.m.ngeom], [self.m.geom('thumb').id]):
            with self.assertRaises(ValueError):
                Touch(self.m, bad, .001)
        with self.assertRaises(ValueError):
            t.update(mj.MjData(mj.MjModel.from_xml_string(SCENE)))

    @unittest.skipUnless(MODEL.exists(), 'MS-Human-700 asset unavailable')
    def test_original_model(self):
        m = mj.MjModel.from_xml_path(str(MODEL))
        d = mj.MjData(m)
        t = Touch(m, np.flatnonzero(m.geom_bodyid == m.body('waterbottle').id), m.opt.timestep)
        self.assertEqual(len(t.channel_by_geom), 19)
        np.testing.assert_array_equal(np.bincount([v[1] for v in t.channel_by_geom.values()]),
                                      [3, 3, 3, 3, 3, 4])
        self.assertEqual(t.channel_by_geom[m.geom('2distph_skin_r').id], (0, 1))
        self.assertEqual(t.channel_by_geom[m.geom('firstmc_skin_1_r').id], (0, 0))
        mj.mj_resetDataKeyframe(m, d, 0)
        mj.mj_step(m, d)
        result = t.update(d)
        self.assertTrue(np.isfinite(result[0]).all())
        self.assertTrue(np.isnan(result[1]).all())
        self.assertTrue(np.all(t.levels[1] == -1))


if __name__ == '__main__':
    unittest.main()
