"""Inject one tactile channel at a time into an identical solved grip state."""
from copy import copy
from pathlib import Path
import sys
import unittest

import mujoco as mj
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from apparatus import references, scene
    from muscle import Grip
    from sense import Touch
finally:
    sys.path.pop(0)


class GripFeedbackTest(unittest.TestCase):
    def test_single_digit_response(self):
        ref, ctr, basis = references()
        dt, period = .001, .004
        model, data, ids, objects, support = scene(dt, ref, ctr, basis)
        control = Grip(model, ids, ctr, basis, ref)
        touch = Touch(model, objects, dt)
        feedback = np.zeros((2, 6))
        # Build one real holding state with both hands, before the load pulse.
        for j in range(1600):
            if j % 4 == 0:
                mj.mj_forward(model, data)
                control.apply(model, data, j*dt, feedback, period)
            data.qfrc_applied[support] = data.qfrc_bias[support]
            mj.mj_step(model, data)
            feedback = touch.update(data)
        mj.mj_forward(model, data)
        self.assertGreater(feedback[:, :5].min(), .25)

        def evaluate(closed, sample):
            d = copy(data)
            ctl = Grip(model, ids, ctr, basis, ref, closed)
            ctl.integral[:] = control.integral
            ctl.apply(model, d, data.time, sample, period)
            for field in ('qpos', 'qvel', 'act'):
                np.testing.assert_array_equal(getattr(d, field), getattr(data, field))
            return ctl.last, d.ctrl.reshape(2, 81)

        for closed in (False, True):
            pressure, command = evaluate(closed, feedback)
            decreased_load = {}
            for h, digit, delta in np.ndindex(2, 5, 2):
                change = (-.25, .25)[delta]
                with self.subTest(closed=closed, hand=h, digit=digit, delta_N=change):
                    sample = feedback.copy()
                    sample[h, digit] += change
                    new_pressure, new_command = evaluate(closed, sample)
                    expected = pressure.copy()
                    if closed:
                        expected[h, digit] -= change*(control.kp + period*control.ki)
                        response = new_command[h, 43:]-command[h, 43:]
                        self.assertGreater(np.linalg.norm(response), 1.e-6)
                        if change < 0.:
                            decreased_load[h, digit] = response
                        else:
                            self.assertLess(response @ decreased_load[h, digit], 0.)
                    else:
                        np.testing.assert_array_equal(new_command, command)
                    np.testing.assert_allclose(new_pressure, expected, rtol=0, atol=1.e-12)
                    np.testing.assert_array_equal(new_command[1-h], command[1-h])
                    np.testing.assert_array_equal(new_command[:, :43], command[:, :43])


if __name__ == '__main__':
    unittest.main()
