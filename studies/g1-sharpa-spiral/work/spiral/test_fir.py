"""Solver-clock regression tests. No rendering, simulation or external assets."""
import unittest
from unittest.mock import patch

import numpy as np

from fir_archive import check_trough, geometry, shell_check
from fir_evidence import compare, goals, winding_floor


def pair(step):
    old = dict(gap_mm=.059485, path_mm=[0, 4.23, 0, 0, .09, 0],
               min_N=.114895 if step == .25 else .12425)
    current = dict(gap_mm=.066, path_mm=[0, 4.20, 0, 0, .09, 0],
                   min_N=.123, p01_N=.131, std_N=.128, max_N=.82, drift_mm=2.87)
    return dict(dt_ms=step, before=old, after=current,
                before_mean=dict(rms=800., mean_abs=250.), after_mean=dict(rms=840., mean_abs=260.),
                before_common=dict(rms=162., mean_abs=69.), after_common=dict(rms=158., mean_abs=71.),
                before_solver_gap_mm=.05948, solver_gap_mm=.0659,
                precut=dict(nonpositive_steps=0, min_N=.018))


class Fir(unittest.TestCase):
    def test_shell_endpoints_and_bound(self):
        tags = ('forearm', 'roll', 'elbow')
        summary = dict(hz=500, dt_s=.002, samples=16001, sampled_shell_clear=True,
                       minimum={tag: dict(all_lower_mm=.05) for tag in tags},
                       links={i:{tag:dict(lower_mm=.05, gap_mm=.051, worst_index=16000,
                                          penetrating_samples=0) for tag in tags} for i in range(56)})
        shell_check(summary)
        summary['samples']-=1
        with self.assertRaisesRegex(ValueError,'shell coverage'):
            shell_check(summary)
        summary['samples']+=1
        summary['links'][55]['roll']['lower_mm']=-.0001
        with self.assertRaisesRegex(ValueError,'shell lower bound'):
            shell_check(summary)

    def test_subsample_minimum_and_duration(self):
        for hz in (2000, 4000):
            force = np.full(round(7.96 * hz), .14)
            index = round((11.765 - 5.60) * hz) + 1
            force[index] = .114
            m = winding_floor(force, hz)
            self.assertEqual(m['min_N'], .114)
            self.assertAlmostEqual(m['time_s'], 5.60 + index / hz)
            self.assertEqual(m['common_min_N'], .14)
            self.assertEqual(m['below_012_ms'], 1000 / hz)
            force[:3] = .119
            force[-4:] = .117
            m = winding_floor(force, hz)
            self.assertEqual(m['longest_below_012_ms'], 4000 / hz)
            self.assertEqual(m['below_012_ms'], 8000 / hz)
            force[:] = .12
            self.assertEqual(winding_floor(force, hz)['longest_below_012_ms'], 0.)

    def test_missing_samples_and_lost_tension(self):
        f = np.ones(31840)
        for x, hz in ((f, 500), (f, 2000), (f[:-1], 4000), (f[:, None], 4000)):
            with self.assertRaises(ValueError):
                winding_floor(x, hz)
        for invalid in (0., -.0001, np.nan, np.inf):
            f[1] = invalid
            with self.assertRaises(ValueError):
                winding_floor(f, 4000)

    def test_plotted_trough_must_include_raw_minimum_and_flanks(self):
        for hz in (2000, 4000):
            n = hz // 100
            f = np.linspace(.13, .24, 300)
            f[133] = .115
            trace = f[133-n:134+n].copy()
            check_trough(trace, f, hz)
            for i in (0, n, -1):
                altered = trace.copy()
                altered[i] += .001
                with self.assertRaisesRegex(ValueError, 'trough samples'):
                    check_trough(altered, f, hz)

    def test_improvement_at_halved_step(self):
        self.assertTrue(all(goals(pair(.5)).values()))
        p = pair(.25)
        self.assertTrue(all(goals(p).values()))
        for m in (.11489, p['before']['min_N']):
            p['after']['min_N'] = m
            self.assertTrue(goals(p)['winding'])
            self.assertFalse(goals(p)['fine_tension'])

    def test_both_clocks_and_both_grids(self):
        for step in (.5, .25):
            p = pair(step)
            p['after']['gap_mm'] = p['before']['gap_mm']
            self.assertFalse(goals(p)['sampled_clearance'])
            self.assertTrue(goals(p)['native_clearance'])
            p = pair(step)
            p['solver_gap_mm'] = p['before_solver_gap_mm'] - .0001
            self.assertFalse(goals(p)['native_clearance'])
            self.assertTrue(goals(p)['sampled_clearance'])
            p['after']['path_mm'][1] = p['before']['path_mm'][1]
            self.assertFalse(goals(p)['right_index'])
            p['after']['drift_mm'] = 2.90
            self.assertFalse(goals(p)['axial'])
            p['precut']['min_N'] = 0.
            self.assertFalse(goals(p)['intact'])

    def test_jerk_retention(self):
        for step in (.5, .25):
            for output, source in (('native', 'mean'), ('common', 'common')):
                for metric in ('mean_abs', 'rms'):
                    p = pair(step)
                    p['after_' + source][metric] = 1.101 * p['before_' + source][metric]
                    failed = [k for k, v in goals(p).items() if not v]
                    self.assertEqual(failed, [output + '_' + metric])

    def test_inherited_gates_are_mandatory(self):
        with patch('fir_evidence.verify_canopy', side_effect=[{}, ValueError('prior task')]) as old:
            with self.assertRaisesRegex(ValueError, 'prior task'):
                compare('candidate')
            self.assertEqual([call.args[0] for call in old.call_args_list], ['torcan0', 'candidate'])
        with self.assertRaises(ValueError):
            compare('torcan0')

    def test_missing_fingers_and_crossings(self):
        palm = dict(frames_intersecting=0, clear=True, frames=16001, hz=500, pairs_per_frame=52,
                    checked_by_mesh={i: 16001 for i in range(52)},
                    installation={s + '_thumb_CMC_VL': dict(direct_parent=True, rest_triangle_pairs=101)
                                  for s in ('left', 'right')})
        web = dict(clear=True, samples=16001, hz=500,
                   hands={s: dict(crossings_by_link={}) for s in ('left', 'right')})
        events = {'palm': palm, 'dense': web}
        palm['checked_by_mesh'][10] = 16000
        with self.assertRaisesRegex(ValueError, 'palm coverage'):
            geometry(events.__getitem__)
        palm['checked_by_mesh'][10] += 1
        web['hands']['right']['crossings_by_link']['right_index_DP'] = 1
        with self.assertRaisesRegex(ValueError, 'hand/web'):
            geometry(events.__getitem__)


if __name__ == '__main__':
    unittest.main()
