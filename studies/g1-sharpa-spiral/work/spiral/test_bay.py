import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import bay_evidence as bay


def handoffs(peak, rms):
    return {clock: [dict(peak=peak, rms=rms) for _ in range(2)]
            for clock in ('common', 'native')}


def sample(dt):
    return dict(
        dt_ms=dt,
        before=dict(left_stats=dict(full=84.), gap_mm=.0651),
        after=dict(left_stats=dict(full=81.), gap_mm=.0652, min_N=.121, p01_N=.133,
                   max_N=.82, std_N=.129, path_mm=[0., 4., 1., 0., .09, .1], drift_mm=2.88),
        before_solver_gap_mm=.0651, after_solver_gap_mm=.0652,
        before_native=dict(peak=24925. if dt == .25 else 14783.),
        after_native=dict(peak=23000. if dt == .25 else 15300.,
                          rms=580. if dt == .25 else 802.),
        after_touchdown=dict(recontacts=0, free_after_onset_ms=0.),
        after_middle=dict(path_mm=0.),
        after_precut=dict(min_N=.045, hz=1000/dt, nonpositive_steps=0),
        release_limits=handoffs(3000., 500.),
        before_release=handoffs(2800., 470.), after_release=handoffs(2800., 470.))


class BayTests(unittest.TestCase):
    def failures(self, row):
        return {gate for gate, ok in bay.goals(row).items() if not ok}

    def test_peaks_are_checked_on_their_own_grid(self):
        for dt, peak, rms in ((.5, 18000., 830.6182143427901), (.25, 24925., 592.0588146366931)):
            row = sample(dt)
            self.assertEqual(self.failures(row), set())
            row['after_native']['peak'] = peak
            self.assertEqual(self.failures(row), {'catch4'})
            row['after_native'].update(peak=peak - .01, rms=rms)
            self.assertEqual(self.failures(row), {'fourth_rms'})
        with self.assertRaises(ValueError):
            bay.goals(sample(.1))

    def test_first_and_third_keep_their_previous_limits(self):
        row = sample(.25)
        for grid in ('native', 'common'):
            for i, event in enumerate(('first', 'third')):
                for metric in ('peak', 'rms'):
                    record = row['after_release'][grid][i]
                    old = record[metric]
                    record[metric] = row['release_limits'][grid][i][metric]
                    self.assertEqual(self.failures(row), {f'{event}_{grid}_{metric}'})
                    record[metric] = old

    def test_gap_and_full_motion_each_have_to_improve(self):
        row = sample(.25)
        row['after']['left_stats']['full'] = 84.
        self.assertEqual(self.failures(row), {'left_full'})
        row['after_solver_gap_mm'] = .0651
        self.assertEqual(self.failures(row), {'left_full', 'solver_gap'})
        row['after']['gap_mm'] = .0651
        self.assertEqual(self.failures(row), {'left_full', 'solver_gap', 'common_gap'})

    def test_tension_cannot_be_offset_by_slip_or_peak(self):
        for dt, cut, force in ((.50, .043948612, .120), (.25, .042015212437, .118)):
            row = sample(dt)
            row['after_precut']['min_N'] = cut
            row['after']['min_N'] = force
            self.assertEqual(self.failures(row), {'before_cut', 'winding'})
            for k, value in [('hz', 500), ('nonpositive_steps', 1)]:
                row = sample(dt)
                row['after_precut'][k] = value
                self.assertEqual(self.failures(row), {'before_cut'})

    def test_discontinuous_contact_and_slip(self):
        for k, v in [('recontacts', 1), ('free_after_onset_ms', .25)]:
            row = sample(.5)
            row['after_touchdown'][k] = v
            self.assertEqual(self.failures(row), {'uninterrupted_index'})
        for finger, limit in [(1, 4.10), (4, .10)]:
            row = sample(.5)
            row['after']['path_mm'][finger] = limit
            self.assertEqual(self.failures(row), {'index_slip'})
        row = sample(.5)
        row['after_middle']['path_mm'] = .011
        row['after']['drift_mm'] = 2.90
        self.assertEqual(self.failures(row), {'middle4', 'axial'})

    def test_existing_packet_and_tamper_detection(self):
        source = bay.read(bay.BASE + '_ash')
        bay.check_unload(source)
        with self.assertRaisesRegex(ValueError, 'digest'):
            bay.check_unload(dict(source, unload_sha256='0' * 64))
        source['pairs'][1]['after_release']['native'][0]['peak'] -= 1.
        with self.assertRaisesRegex(ValueError, 'handoff'):
            bay.check_unload(source)

    def test_baseline_replay_reuses_immutable_ancestors(self):
        # Replay the released baseline and stop at the first new leaf.
        base = bay.BASE

        def lookup(case):
            if case == 'missingtrial':
                raise FileNotFoundError('new leaf')
            return bay.read(case + '_hemlock')

        with patch.object(bay.hemlock, 'verify', side_effect=lookup) as replay:
            with self.assertRaisesRegex(ValueError, 'new paired trial'):
                bay.previous(base, certify_raw=True)
            self.assertFalse(replay.called)
            with redirect_stdout(StringIO()):
                with self.assertRaisesRegex(FileNotFoundError, 'new leaf'):
                    bay.previous('missingtrial')
            calls = [call.args[0] for call in replay.call_args_list]
            self.assertEqual(len(calls), len(set(calls)))
            self.assertEqual(set(calls), {base, 'missingtrial'} | {layer.BASE for layer in bay.LAYERS})


if __name__ == '__main__':
    unittest.main()
