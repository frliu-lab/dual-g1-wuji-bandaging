"""Regression tests of transfer metrics, not demonstrations of grasp dynamics.

A small MJCF provides real palm kinematics and skin distances. The states,
forces and fault injections are synthetic, with no saved trial dependencies.
"""
import json
import unittest

import mujoco as mj
import numpy as np

if __package__:
    from .transfer_audit import metrics, gates
else:
    from transfer_audit import metrics, gates


def model():
    skin = ('distal_thumb', '2distph', '3distph', '4distph', '5distph', 'secondmc')
    hands = []
    for prefix, y in (('', .035), ('L_', -.035)):
        pads = ''.join(f'<geom name="{prefix}{name}_skin_r" size=".005" pos="{i*.008} 0 0"/>'
                       for i, name in enumerate(skin))
        hands.append(f'''<body name="{prefix}capitate" pos="0 {y} .03">
            <joint name="{prefix}up" type="slide" axis="0 0 1"/>
            <joint type="slide" axis="0 1 0"/>{pads}</body>''')
    return mj.MjModel.from_xml_string(f'''<mujoco>
      <compiler angle="radian"/><option timestep=".001"/>
      <worldbody>
        <geom name="bench" type="box" size="1 1 .05" pos="0 0 -.05"/>
        {''.join(hands)}
        <body pos="0 0 .5"><joint limited="true" range="-.1 .1"/><geom size=".01"/></body>
        <body name="roll"><freejoint/>
          <geom name="bandage" type="cylinder" size=".03 .1" mass=".11" zaxis="1 0 0"/>
        </body>
      </worldbody>
      <actuator><muscle joint="up" name="FPL" lengthrange=".1 .2"/>
        <muscle joint="L_up" name="L_FPL" lengthrange=".1 .2"/></actuator>
    </mujoco>''')


def trace(m):
    # End 7 ms after a 20 ms sample, so a missed end-frame check is observable.
    dt = float(m.opt.timestep)
    t = np.arange(round(4.307/dt)+1)*dt
    n = len(t)
    x = np.clip((t-.1)/.4, 0., 1.)
    height = .08*x*x*(3.-2.*x)
    q = np.zeros((n, m.nq))
    q[:, 0] = q[:, 2] = height
    q[:, 3] = -.05*np.clip((t-1.1)/.2, 0., 1.)
    q[:, -5], q[:, -4] = height+.03, 1.
    v = np.zeros((n, m.nv))
    v[1:, -4] = np.diff(height)/dt
    # Preserve vertical momentum even through the lift acceleration.
    force = .11*(9.81+np.diff(v[:, -4], append=0.)/dt)
    share = .5+.5*np.clip((t-.7)/.2, 0., 1.)
    support = np.column_stack((share, 1.-share, np.zeros(n)))*force[:, None]
    support[t < .1] = [0., 0., .11*9.81]
    raw = np.ones((n, 2, 6))
    raw[t < .1] = 0.
    raw[t >= 1.1, 1] = 0.
    return dict(t=t, q=q, v=v, height=height, ctrl=np.full((n, m.nu), .3),
                act=np.full((n, m.na), .2), applied=np.zeros_like(v), min_gap=np.zeros(n),
                support=support, raw=raw, fb=raw.copy(), slip_speed=np.zeros_like(raw),
                cone_ratio=np.zeros_like(raw), unexpected=0, lift_start=.1, hold_start=.5,
                shift_start=.7, release_start=.9, withdraw_start=1.1, solo_start=1.3)


class TransferTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = model()

    def check_failure(self, z, *names):
        failed = gates(metrics(self.m, z))
        for name in names:
            self.assertIn(name, failed, failed)

    def test_nominal_and_clock_independent_surface_integral(self):
        for dt in (.001, .0005):
            m = model()
            m.opt.timestep = dt
            z = trace(m)
            # Exactly 5 mm across three segments, including loaded withdrawal.
            z['withdraw_start'] = 1.05
            z['slip_speed'][round(.85/dt):round(1.10/dt), 1, 2] = .020
            r = metrics(m, z)
            json.dumps(r, allow_nan=False)
            self.assertEqual(gates(r), [])
            self.assertAlmostEqual(r['solo_s'], 3.007)
            self.assertAlmostEqual(r['left_final_gap_mm'], 50.)
            self.assertAlmostEqual(r['solo_min_clearance_mm'], 80.)
            self.assertAlmostEqual(r['max_finger_slip_mm'][1], 5.)
            self.assertAlmostEqual(r['release_parts']['opening']['slip_mm'][1][2], 3.)
            self.assertAlmostEqual(r['release_parts']['withdrawal']['slip_mm'][1][2], 1.)
            self.assertAlmostEqual(r['max_slip_mm'][1], 0.)  # Voluntary retreat excluded.
            z['slip_speed'][round(1.10/dt)-1, 1, 2] += .010
            self.assertIn('left_surface_slip', gates(metrics(m, z)))

    def test_left_recontact_even_when_filter_looks_clear(self):
        z = trace(self.m)
        z['raw'][2307, 1, 4] = .01
        self.check_failure(z, 'left_detached')
        z = trace(self.m)
        z['support'][2407, :2] += [-.01, .01]
        self.check_failure(z, 'left_detached')

    def test_withdrawal_checks_last_frame_and_full_last_second(self):
        for tick in (-1, 3700):
            z = trace(self.m)
            z['q'][tick, 3] = -.015
            self.check_failure(z, 'left_withdrawal')
        z = trace(self.m)
        z['q'][1800, 3] = .001
        self.check_failure(z, 'left_detached')

    def test_direct_force_or_torque_on_free_roll(self):
        for col in range(-6, 0):
            z = trace(self.m)
            z['applied'][2111, col] = .001
            self.check_failure(z, 'no_direct_roll_wrench')

    def test_missing_or_fake_handover(self):
        z = trace(self.m)
        z['support'][700:900, :2] = .11*9.81*.5
        self.check_failure(z, 'load_shift')
        z = trace(self.m)
        z['support'][511, :2] = [.11*9.81, 0.]
        self.check_failure(z, 'dual_support')
        z = trace(self.m)
        z['support'][2401, 0] *= .5
        self.check_failure(z, 'force_balance', 'solo_right_load')
        z = trace(self.m)
        z['solo_start'] = 1.308
        self.check_failure(z, 'solo_duration')

    def test_bench_support_even_when_weight_balances(self):
        for load in (.03, -.03):
            z = trace(self.m)
            z['support'][2607] += [-load, 0., load]
            names = ['airborne'] if load > 0 else ['airborne', 'no_bench_pull']
            self.check_failure(z, *names)

    def test_palm_motion_and_per_digit_drag_are_independent(self):
        z = trace(self.m)
        z['q'][-1, 1] = .006
        z['q'][580, 3] = -.007
        z['slip_speed'][2010:2110, 0, 1] = .051
        z['slip_speed'][1100:1102, 1, 4] = 2.6
        self.check_failure(z, 'right_slip', 'left_slip', 'right_surface_slip', 'left_surface_slip')

    def test_orientation_clearance_and_drift_at_native_rate(self):
        z = trace(self.m)
        z['q'][2013, -4] = -1.  # Opposite quaternion sign, identical pose.
        self.assertEqual(gates(metrics(self.m, z)), [])
        z['q'][2013, -4:] = [2**-.5, 0., 2**-.5, 0.]
        z['q'][2014, -7] += .004
        self.check_failure(z, 'tilt', 'solo_rotation', 'hold_rotation', 'clearance', 'solo_drift')

    def test_contact_limits_and_unexpected_collision(self):
        z = trace(self.m)
        z['unexpected'] = 1
        z['min_gap'][1113] = -.00031
        z['q'][2199, 4] = .102
        z['raw'][2907, 0, 0] = 0.
        z['cone_ratio'][111, 0, 0] = 1.01
        z['act'][451, 0] = 1.1
        self.check_failure(z, 'unexpected_contacts', 'penetration', 'joint_limits',
                           'right_opposition', 'friction_cone', 'activation')

    def test_reject_corrupt_inputs(self):
        for key, index, value in [('t', 180, .19), ('raw', (123, 0, 4), np.nan),
                                  ('slip_speed', (1285, 1, 3), -.1)]:
            z = trace(self.m)
            z[key][index] = value
            with self.assertRaises(ValueError):
                metrics(self.m, z)
        with self.assertRaises(ValueError):
            metrics(self.m, dict(trace(self.m), release_start=.5))


if __name__ == '__main__':
    unittest.main()
