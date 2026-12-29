"""Deterministic checks of consensus completion and block holdout behaviour."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import occl_infer as reference
import relay_infer as relay
from test_occl_infer import track


SOURCE = Path(__file__).resolve().parents[2]/'outputs/video_retarget/occl/landmarks.npz'
METRICS = ('mpjpe_mm','tips_mm','frame_p95_mm')


def benchmark(z):
    """Compare on identical unconditional proposal sets and mask grids."""
    period = reference._period(z['measured_xyz'][:,0],z['observed'][:,0])
    columns = ('frame','view','world','pixels','category')
    proposals = {key:z[key] for key in columns}
    args = (z['measured_xyz'][:,1],z['confidence'][:,1],period,proposals)
    cases = []
    for length in (16,29):
        for shift in (0,length//4,length//2,3*length//4):
            a,b = [mod._validation(*args,block_frames=length,offset=shift)
                   for mod in (reference,relay)]
            for label in ('rotation','linear'):
                if a['scores'][label]!=b['scores'][label]:
                    raise AssertionError('holdout references differ')
            if a['held_out_frames']!=b['held_out_frames'] or b['held_out_frames']!=z['observed'][:,1].sum():
                raise AssertionError('test mask mismatch')
            cases.append(dict(length=length,shift=shift,old=a['scores']['cycle'],new=b['scores']['cycle']))
    return cases


class Relay(unittest.TestCase):
    def test_shape_exact_observations_and_bone_lengths(self):
        z = track()
        z['xyz'][~z['observed']] = np.nan
        before = z['xyz'].copy()
        q = relay.infer(z)
        json.dumps(q['metrics'],allow_nan=False)
        np.testing.assert_array_equal(z['xyz'],before)
        np.testing.assert_array_equal(q['observed'],z['observed'])
        for key in ('xyz','confidence'):
            np.testing.assert_array_equal(q[key][z['observed']],z[key][z['observed']])
            np.testing.assert_array_equal(q[key][:,0],z[key][:,0])
        missing = ~z['observed']
        self.assertTrue(np.isfinite(q['xyz']).all())
        self.assertTrue(np.all((q['confidence'][missing]>0.)&(q['confidence'][missing]<.12)))
        self.assertEqual(q['metrics']['cycle_frames'],100)
        self.assertGreater(q['cycle_weight'].max(),.5)
        bones = q['xyz'][:,1,1:]-q['xyz'][:,1,relay.PARENTS]
        np.testing.assert_allclose(np.ptp(np.linalg.norm(bones,axis=-1),axis=0),0.,atol=1.e-12)
        np.testing.assert_array_equal(q['xyz'][:,:,0],0.)

    def test_hidden_input_perturbation_and_no_period(self):
        z = track()
        w = z['confidence'][:,1].copy()
        w[65:94] = 0.
        x = z['measured_xyz'][:,1].copy()
        predicted = relay._solve(x,w,100)
        x[w==0.] = 1.e6
        again = relay._solve(x,w,100)
        for a,b in zip(predicted,again):
            np.testing.assert_array_equal(a,b)
        single = relay._solve(x,w,None)
        np.testing.assert_array_equal(single[3],0.)
        self.assertGreater(np.linalg.norm(predicted[0]-single[0]),.01)

    def test_shifted_proposals_excluded_before_retracking(self):
        z = track()
        x = z['measured_xyz'][:,1]
        c = z['confidence'][:,1]
        proposals = dict(frame=np.tile(np.arange(200),2),
                         view=np.repeat([0,len(relay.VIEWS)],200))
        masked = []
        def choose(rows,side):
            self.assertEqual(side,1)
            self.assertTrue((rows['view']==0).all())
            train = np.isin(np.arange(200),rows['frame'])
            masked.append(np.flatnonzero(~train))
            return x,None,c*train,None,None
        with patch.object(relay,'select',choose):
            result = relay._validation(x,c,100,proposals,block_frames=29,offset=14)
        for ix,fold in zip(masked,result['folds'],strict=True):
            np.testing.assert_array_equal(ix,np.arange(fold['start'],fold['stop']))
        self.assertEqual(result['held_out_frames'],int((c>0).sum()))

    @unittest.skipUnless(SOURCE.exists(),'cached observations unavailable')
    def test_cached_complete_grid(self):
        with np.load(SOURCE,allow_pickle=False) as data:
            z = dict(data)
        q = relay.infer(z)
        np.testing.assert_array_equal(q['xyz'][z['observed']],z['xyz'][z['observed']])
        np.testing.assert_array_equal(q['xyz'][:,0],z['xyz'][:,0])
        self.assertEqual(q['metrics']['measured_left'],113)
        cases = benchmark(z)
        delta = np.array([[case['new'][key]-case['old'][key] for key in METRICS] for case in cases])
        self.assertEqual(delta.shape,(8,3))
        self.assertTrue((delta<0.).all(),delta)


if __name__ == '__main__':
    unittest.main()
