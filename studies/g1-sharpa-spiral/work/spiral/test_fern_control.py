"""Check CMC reference locality, timing, and the two-grid handoff guard."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import fern_trials
from reserve_plan import prepare
from winding_support import TransferSupport


class FernControls(unittest.TestCase):
    def test_opposing_thumb_only_uses_measured_error(self):
        def move(gain, gap, t):
            ctrl = TransferSupport(dict(late_onset=.760, late_arrival=2.,
                                         opposed_travel=gain, thumb_brake=-.048))
            ctrl.load(6.284,.35,np.ones(6),np.ones(2))
            ctrl.approach_clearance(6.284,gap)
            ctrl.load(t,.35,np.ones(6),np.ones(2))
            # Later measurements must not cause a new displacement.
            ctrl.approach_clearance(t,1.2)
            q = np.zeros((6,3))
            ctrl.guide(q,np.array([0.,1.,0.]),np.tile([0.,0.,1.],(6,1)))
            return q
        for gap,shift in ((.75,0.),(.77,.009),(.87,.0225)):
            for t in (6.31,6.38,6.52):
                diff = move(.9,gap,t)-move(0.,gap,t)
                expected = np.zeros((6,3))
                if t==6.38:
                    expected[3,2]=shift*.001
                np.testing.assert_allclose(diff,expected,atol=1.e-17)
        with self.assertRaises(ValueError):
            TransferSupport(dict(opposed_travel=.9))
        with self.assertRaises(ValueError):
            TransferSupport(dict(opposed_travel=1.1,late_arrival=1.))

    def test_room_bounds(self):
        for name in ('hold_room','rest_room','carry_lift'):
            for value in (-.01, .046, np.inf, np.nan):
                with self.assertRaises(ValueError):
                    TransferSupport({name:value})

    def test_free_and_loaded_thumb_pose(self):
        J = np.random.default_rng(7).normal(size=(9,20))
        def tripod(q, jacobian):
            xyz = (J@q[29:49]).reshape(3,3)
            return (xyz,J) if jacobian else xyz
        for start, center, end, field in ((3.12,3.54,3.98,'carry_lift'),
                                           (12.12,12.32,12.59,'hold_room'),
                                           (27.94,28.32,28.73,'rest_room')):
            results = []
            for dt in (.0005,.00025):
                t = (start-.32) + dt*np.arange(round(1.52/dt))
                def change(value):
                    ctrl=TransferSupport(dict(local_thumb=1.,palm_bias=.194,**{field:value}))
                    q = np.zeros((len(t),58))
                    prepare(q,t,dt,tripod,ctrl)
                    return q
                diff = change(.003)-change(0.)
                np.testing.assert_array_equal(diff[:,:29],0.)
                np.testing.assert_array_equal(diff[:,49:],0.)
                np.testing.assert_allclose(diff[:,29:49]@J.T,0.,atol=1.e-12)
                self.assertAlmostEqual(diff[np.argmin(abs(t-center)),37],-np.deg2rad(.003))
                np.testing.assert_allclose(diff[(t<start-.134)|(t>end+.134)],0.,atol=1.e-13)
                results.append(diff)
            np.testing.assert_allclose(results[0],results[1][::2],atol=1.e-12)

    def test_reject_peak_at_either_reference(self):
        with TemporaryDirectory() as tmp, patch.object(fern_trials,'ROOT',Path(tmp)), \
                patch.object(fern_trials,'prior_screen') as previous:
            base = [{'before_native':{'peak':14000},'after_native':{'peak':14500}},
                    {'before_native':{'peak':21000},'after_native':{'peak':20000}}]
            (Path(tmp)/'rdfl4_reed.json').write_text(json.dumps({'pairs':base}))
            for dt,limit in ((.0005,14000),(.00025,20000)):
                def run(n):
                    (Path(tmp)/'test_early.json').write_text(json.dumps({'fourth':{'peak':n}}))
                    fern_trials.screen('test',dt)
                run(limit-1)
                with self.assertRaises(fern_trials.Rejected):
                    run(limit)
            self.assertEqual(previous.call_count,4)


if __name__ == '__main__':
    unittest.main()
