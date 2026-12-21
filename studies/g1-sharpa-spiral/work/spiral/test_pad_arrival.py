"""Check the receiving pads and CMC correction before forward dynamics."""
import unittest
import numpy as np
from reserve_plan import prepare
from test_poise import command, NORMAL
from winding_support import TransferSupport


class PadArrival(unittest.TestCase):
    def test_exchange_in_normal_direction_only(self):
        opts = dict(index_standoff=.14, index_seat=.29, middle_float=.09)
        for t in (4., 6.15, 6.275, 6.32, 6.35, 6.49, 7.):
            a, x = command(TransferSupport(opts.copy()), t)
            b, y = command(TransferSupport({}), t)
            step = a - b
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(step[:4], 0.)
            np.testing.assert_allclose(np.cross(step[4:], NORMAL[4:]), 0., atol=1.e-14)
            if t <= 6.15 or t >= 6.49:
                np.testing.assert_array_equal(step, 0.)
            if t == 6.275:
                np.testing.assert_allclose(step[4], .00014*NORMAL[4])
            if t == 6.35:
                np.testing.assert_allclose(step[4], -.00029*NORMAL[4])

    def test_retract_keeps_tripod_and_forearm_pass(self):
        j = np.random.default_rng(12).normal(size=(9,20))
        def pads(q, jac):
            points = (j@q[29:49]).reshape(3,3)
            return (points,j) if jac else points
        t = np.arange(0.,32.,.008)
        def path(extra):
            q = np.zeros((len(t),58))
            ctrl = TransferSupport(dict(local_thumb=1,palm_bias=.18,palm_sweep=extra))
            prepare(q,t,.008,pads,ctrl)
            return q
        change = path(.03) - path(0.)
        np.testing.assert_allclose(change[:,29:49]@j.T,0.,atol=1.e-10)
        np.testing.assert_array_equal(change[:,:29],0.)
        np.testing.assert_array_equal(change[:,49:],0.)
        mask = (t<.61) | ((10.41<t)&(t<10.75)) | (t>28.63)
        np.testing.assert_allclose(change[mask],0.,atol=1.e-13)
        np.testing.assert_allclose(np.degrees(change[(t>11.1)&(t<28.2),37]),-.03,atol=1.e-9)

    def test_range(self):
        for field in ('index_standoff','index_seat','middle_float','palm_sweep'):
            for value in (np.inf,np.nan,.56,-.56):
                with self.assertRaises(ValueError):
                    TransferSupport({field:value})


if __name__ == '__main__':
    unittest.main()
