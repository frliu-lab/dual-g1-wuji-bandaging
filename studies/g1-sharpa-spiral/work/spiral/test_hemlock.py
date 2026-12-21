"""Regression tests for the two solver grids and fourth-transfer archive."""
import unittest
from unittest.mock import patch

import numpy as np

from catch_evidence import fourth
from hemlock_evidence import BASE, compare, contact_events, goals, verify
from hemlock_archive import chart, jerk_limits, transfer


def sample(step):
    return dict(dt_ms=step, before_native=dict(peak=5000., rms=800.),
                after_native=dict(peak=4300., rms=760.),
                before_solver_gap_mm=.063, solver_gap_mm=.067,
                before=dict(gap_mm=.0631),
                after=dict(gap_mm=.0671, path_mm=[0., 4.10, 0., 0., .09, 0.],
                           drift_mm=2.88, min_N=.122, p01_N=.134, max_N=.82, std_N=.127),
                precut=dict(nonpositive_steps=0, min_N=.014))


class Hemlock(unittest.TestCase):
    def test_move_off_and_recontact(self):
        for hz in (2000,4000):
            trace=np.zeros((round(7.96*hz),6))
            i=round((11.82-5.60)*hz)+1
            trace[i,1]=.015
            trace[i-1,3]=.02
            trace[i+4:,1]=2.
            data=contact_events(trace,hz)
            self.assertEqual(data['recontacts'],1)
            self.assertEqual(data['free_after_onset_ms'],3000./hz)
            self.assertEqual(data['events'][0]['duration_ms'],1000./hz)
            self.assertEqual(data['max_approach_mm_s'],.02*hz)
            trace[i,1]=0.
            self.assertEqual(contact_events(trace,hz)['recontacts'],0)
            with self.assertRaises(ValueError):
                contact_events(trace[:-1],hz)

    def test_native_peak_must_improve_on_each_grid(self):
        for dt in (.50, .25):
            p = sample(dt)
            self.assertTrue(all(goals(p).values()))
            for value in (5000., 5100., float('nan')):
                p['after_native']['peak'] = value
                self.assertFalse(goals(p)['native_peak'])

    def test_native_rms_is_strict_on_the_coarse_grid(self):
        for dt, value, expected in ((.50, 800., False), (.50, 799., True),
                                    (.25, 840., True), (.25, 840.01, False)):
            p = sample(dt)
            p['after_native']['rms'] = value
            self.assertEqual(goals(p)['native_rms'], expected)
        with self.assertRaisesRegex(ValueError, 'unexpected step'):
            goals(sample(.125))

    def test_sampled_and_solver_clearance(self):
        p = sample(.25)
        p['solver_gap_mm'] = p['before_solver_gap_mm']
        self.assertFalse(goals(p)['native_clearance'])
        self.assertTrue(goals(p)['sampled_clearance'])
        p = sample(.50)
        p['after']['gap_mm'] = p['before']['gap_mm']
        self.assertFalse(goals(p)['sampled_clearance'])
        self.assertTrue(goals(p)['native_clearance'])

    def test_slip_and_tension_limits_are_not_averaged(self):
        for dt, minimum in ((.50, .120), (.25, .118)):
            for index, limit, name in ((1, 4.20, 'right_index'), (4, .10, 'left_index')):
                p = sample(dt)
                p['after']['path_mm'][index] = limit
                self.assertFalse(goals(p)[name])
            p = sample(dt)
            p['after'].update(min_N=minimum, drift_mm=2.90)
            p['precut']['nonpositive_steps'] = 1
            for k in ('winding', 'axial', 'intact'):
                self.assertFalse(goals(p)[k])
            p['after']['min_N'] += .00001
            self.assertTrue(goals(p)['winding'])

    def test_an_instantaneous_peak_between_common_samples(self):
        for hz in (2000, 4000):
            q = np.zeros((round(1.04 * hz), 22))
            q[hz // 2 + 1, 7] = 1.e-6
            raw = fourth(q, hz)
            self.assertEqual(fourth(q[::hz//500], 500)['peak'], 0.)
            peak, rms = jerk_limits(q, hz, raw)
            self.assertEqual(raw['joint'], 43)
            self.assertAlmostEqual(peak, 3.e-6 * hz**3)
            self.assertAlmostEqual(rms, peak / np.sqrt(22))
            for key in ('peak', 'rms', 'joint', 'time_s'):
                altered = raw.copy()
                altered[key] += 1
                with self.assertRaisesRegex(ValueError, 'peak location'):
                    jerk_limits(q, hz, altered)

    def test_prior_reports_and_geometry_remain_mandatory(self):
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            compare(BASE)
        with patch('hemlock_evidence.verify_fir', side_effect=ValueError('prior failure')):
            with self.assertRaisesRegex(ValueError, 'prior failure'):
                compare('test')
        with patch('hemlock_evidence.verify_fir',
                   return_value=dict(case=BASE, passed=True, window_s=[11.70, 12.70], pairs=[{}, {}])), \
                patch('hemlock_evidence.validate_trials', side_effect=ValueError('bad shell')):
            with self.assertRaisesRegex(ValueError, 'bad shell'):
                compare('test')

    def test_reject_changed_report_and_swapped_chart(self):
        with patch('hemlock_evidence.compare', return_value=dict(passed=True, case='one')), \
                patch('hemlock_evidence.read', return_value=dict(passed=True, case='two')):
            with self.assertRaisesRegex(ValueError, 'changed fourth transfer'):
                verify('one')
        with self.assertRaisesRegex(ValueError, 'comparison metadata'):
            chart(dict(trial='one'), dict(case='two'))

    def test_transfer_overlay_tied_to_both_runs(self):
        p, q = sample(.50), sample(.25)
        for i, row in enumerate((p, q)):
            row['after']['sha256'] = str(i)
            row['after_native']['peak'] += i
        doc = dict(pairs=[p, q])
        shared = [11.99, 12.23]
        data = dict(simulation_sha256='0', fine_sha256='1', speed=.25, transfer_number=4,
                    distinct_reference_frames=40, reference_frame_range=[146, 186],
                    source_range_s=[80.84, 82.44], simulation_range_s=[11.44, 13.04],
                    shared_load_s=shared, tension_hz=[2000, 4000], jerk_hz=[2000, 4000],
                    tension_window_s=[5.60, 13.56], jerk_window_s=[11.70, 12.70],
                    winding_minima_N=[.122, .122], left_finger_peak_rad_s3=[4300., 4301.],
                    left_finger_rms_rad_s3=[760., 760.])
        transfer(data, doc, shared)
        with self.assertRaisesRegex(ValueError, 'synchronization'):
            transfer(data, doc, [11.98, 12.23])
        data['left_finger_peak_rad_s3'].reverse()
        with self.assertRaisesRegex(ValueError, 'peak overlay'):
            transfer(data, doc, shared)


if __name__ == '__main__':
    unittest.main()
