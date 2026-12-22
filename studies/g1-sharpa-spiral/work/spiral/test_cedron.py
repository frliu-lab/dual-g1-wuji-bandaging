"""Paired comparisons must reject off-grid losses and mismatched rate labels."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

import cedron_evidence as check
from cedron_archive import overlays, tail_chart, transfer


def sample(hz):
    return dict(dt_ms=1000 / hz,
                before=dict(path_mm=[0., 4.14], gap_mm=.0645, left_stats=dict(full=88.)),
                after=dict(path_mm=[0., 4.10], gap_mm=.0646, left_stats=dict(full=87.)),
                before_native=dict(rms=830.), after_native=dict(rms=822.),
                before_solver_gap_mm=.06449, after_solver_gap_mm=.06459,
                before_middle=dict(path_mm=0.), after_middle=dict(path_mm=.01),
                before_precut=dict(hz=hz, nonpositive_steps=0, time_s=20.597-1/hz, end_exclusive_s=20.597,
                                   min_N=.003, common_min_N=.025),
                after_precut=dict(hz=hz, nonpositive_steps=0, time_s=20.597-1/hz, end_exclusive_s=20.597,
                                  min_N=.004, common_min_N=.024))


class Cedron(unittest.TestCase):
    def test_right_travel_includes_both_directions_and_requires_load(self):
        rows = np.ones((31, 5))
        rows[8, 0] += .125
        self.assertEqual(check.pad_motion(rows)['travel_mm'], .25)
        for i, floor in enumerate([.5, .8, .8, .8], 1):
            x = rows.copy()
            x[9, i] = floor
            with self.assertRaisesRegex(ValueError, 'too early'):
                check.pad_motion(x)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            check.pad_motion(rows[1:])

    def test_strict_improvements_per_rate(self):
        for hz in check.HZ:
            self.assertTrue(all(check.goals(sample(hz)).values()))
            for group, field, value, gate in (
                    ('after', 'path_mm', [0., 4.14], 'right_index'),
                    ('after', 'gap_mm', .0645, 'sampled_clearance'),
                    ('after_precut', 'min_N', .003, 'precut'),
                    ('after_precut', 'nonpositive_steps', 1, 'precut'),
                    ('after_precut', 'hz', 500, 'precut'),
                    ('after_middle', 'path_mm', .01001, 'fourth_middle')):
                pair = sample(hz)
                pair[group][field] = value
                self.assertFalse(check.goals(pair)[gate])
            pair = sample(hz)
            pair['after_solver_gap_mm'] = pair['before_solver_gap_mm']
            self.assertFalse(check.goals(pair)['native_clearance'])
        coarse, fine = map(sample, check.HZ)
        coarse['after_native']['rms'] = fine['after_native']['rms'] = 830.
        self.assertFalse(check.goals(coarse)['coarse_fourth_rms'])
        coarse['after']['left_stats']['full'] = 88.
        self.assertFalse(check.goals(coarse)['coarse_full_rms'])
        self.assertTrue(all(check.goals(fine).values()))
        with self.assertRaisesRegex(ValueError, 'solver step'):
            check.goals(sample(500))

    def test_solver_samples_between_public_display_frames(self):
        for hz in check.HZ:
            cut_s = 20.597
            wind, tail = round(7.96 * hz), round((cut_s - 13.56) * hz)
            data = dict(force=np.full(wind, .12), precut=np.full(tail, .03),
                        slip=np.zeros((wind, 6)), left=np.zeros((16001, 22)),
                        fourth=np.zeros((round(1.04 * hz), 22)))
            data['precut'][-1] = .004
            data['slip'][1, 1] = .05
            row = dict(precut=check.cut_projection(data['precut'], hz, cut_s),
                       after_load=check.tension(data['force'], 1. / hz),
                       after_native=check.fourth(data['fourth'], hz),
                       after_middle=check.prior.middle(data['slip'], hz),
                       after=dict(left_stats=dict(full=0.), path_mm=data['slip'].sum(0).tolist()))
            with patch('cedron_evidence.read', return_value=dict(cut_end_s=cut_s)):
                first = check.replay('trial', hz, row, data)
                self.assertEqual(first['wind_to_cut_min_N'], .004)
                self.assertEqual(first['wind_to_cut_samples'], wind + tail)
                self.assertEqual(row['precut']['common_min_N'], .03)
                data['precut'][1] = .01
                second = check.replay('trial', hz, row, data)
                self.assertNotEqual(first['sha256']['precut'], second['sha256']['precut'])
                data['precut'][1] = -.001
                with self.assertRaisesRegex(ValueError, 'projection'):
                    check.replay('trial', hz, row, data)
                data['precut'] = data['precut'][:-1]
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    check.replay('trial', hz, row, data)

    def test_recheck_support_and_bind_both_prior_sources(self):
        def document(case, role):
            rows = []
            for hz in check.HZ:
                pair = sample(hz)
                rows.append(dict(dt_ms=1000/hz, after=pair[role], precut=pair[role+'_precut'],
                                 after_solver_gap_mm=pair[role+'_solver_gap_mm'],
                                 after_native=pair[role+'_native'], after_middle=pair[role+'_middle'],
                                 gates=dict(old=True)))
            return dict(case=case, baseline=check.prior.BASE, window_s=list(check.WINDOW),
                        passed=True, config={}, pairs=rows)
        base, key = check.BASE, 'candidate'
        visits = {k + suffix: dict(support=dict(unsupported=0))
                  for k in (base, key) for suffix in ('', 'Half')}
        a, b = document(base, 'before'), document(key, 'after')
        with (patch('builtins.print'),
              patch('cedron_evidence.prior.goals', return_value=dict(old=True)),
              patch('cedron_evidence.read', return_value=dict(samples=visits)),
              patch('cedron_evidence.contact_check') as support,
              patch('cedron_evidence.traces'), patch('cedron_evidence.replay')):
            report = check.comparison(key, a, b)
            self.assertTrue(report['passed'])
            self.assertEqual([c.args[0] for c in support.call_args_list], [base, key])
            for i, pair in enumerate(report['pairs']):
                self.assertEqual(pair['before'], a['pairs'][i]['after'])
                self.assertEqual(pair['after'], b['pairs'][i]['after'])
            b['pairs'][1]['precut']['min_N'] = .003
            self.assertFalse(check.comparison(key, a, b)['passed'])
            b['pairs'][1]['gates']['old'] = False
            with self.assertRaisesRegex(ValueError, 'prior gates'):
                check.comparison(key, a, b)
            support.side_effect = ValueError('lost support')
            with self.assertRaisesRegex(ValueError, 'lost support'):
                check.comparison(key, a, b)

    def test_landing_and_solver_support_must_match(self):
        for suffix, hz in zip(('', 'Half'), check.HZ, strict=True):
            name = 'trial' + suffix
            landing = np.ones((350, 4))
            support = np.ones((round(.70 * hz), 4))
            support[:, 2] = 3.
            packets = [{name + '_force': [], name + '_slip': []},
                       {name: [], name + '_precut': []}, {name: []},
                       {name: [], name + '_landing': landing}, {name: support}]
            with patch('cedron_evidence.np.load') as load:
                load.return_value.__enter__.side_effect = packets * 2
                check.traces('trial', suffix)
                support[hz // 500, 2] -= .01
                with self.assertRaises(AssertionError):
                    check.traces('trial', suffix)

    def test_identity_and_replay(self):
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            check.compare(check.BASE)
        with patch('cedron_evidence.prior.verify', side_effect=ValueError('earlier failure')):
            with self.assertRaisesRegex(ValueError, 'earlier failure'):
                check.compare('trial')
        with (patch('cedron_evidence.compare', return_value=dict(case='x', passed=True)),
              patch('cedron_evidence.read', return_value=dict(case='y', passed=True))):
            with self.assertRaisesRegex(ValueError, 'changed paired'):
                check.verify('x')

    def test_overlay_rates_and_clocks(self):
        doc = dict(pairs=list(map(sample, check.HZ)))
        qa = dict(precut_hz=list(check.HZ), precut_start_s=13.56, full_rms_hz=500,
                  full_rms_window_s=[0., 32.])
        for role in ('before', 'after'):
            rows = doc['pairs']
            qa[role] = dict(precut_minima_N=[r[role+'_precut']['min_N'] for r in rows],
                            precut_time_s=[r[role+'_precut']['time_s'] for r in rows],
                            cut_s=[r[role+'_precut']['end_exclusive_s'] for r in rows],
                            solver_gap_mm=[r[role+'_solver_gap_mm'] for r in rows],
                            full_rms_rad_s3=[r[role]['left_stats']['full'] for r in rows],
                            right_mm=[r[role]['path_mm'][1] for r in rows])
            for key in ('right_mm', 'precut_minima_N'):
                qa[role + '_' + key] = qa[role][key].copy()
        overlays(qa, doc)
        with self.assertRaisesRegex(ValueError, 'clocks'):
            overlays(dict(qa, precut_hz=[4000, 2000]), doc)
        for field in qa['after']:
            altered = copy.deepcopy(qa)
            altered['after'][field][1] += .0001
            with self.assertRaisesRegex(ValueError, 'overlays'):
                overlays(altered, doc)
        with patch('cedron_archive.check_transfer') as prior:
            transfer(qa, doc, [])
            prior.assert_called_once_with(qa, doc, [])
            qa['before_precut_minima_N'][0] = .025
            with self.assertRaisesRegex(ValueError, 'transfer totals'):
                transfer(qa, doc, [])

    def test_last_twenty_milliseconds_at_each_solver_rate(self):
        doc = dict(case='now', baseline='old', pairs=list(map(sample, check.HZ)))
        qa = dict(precut_tail_ms=20, right_limit_mm=4.5, precut_limit_N=.10)
        traces = {}
        for case, role in (('now', 'after'), ('old', 'before')):
            tails = []
            for hz, suffix in zip(check.HZ, ('', 'Half'), strict=True):
                values = np.linspace(.09, .01, hz//50)
                tails.append(values.tolist())
                traces[case + suffix + '_precut'] = np.r_[.7, values]
            qa[role] = dict(precut_tail_N=tails)
        with patch('cedron_archive.np.load') as load:
            load.return_value.__enter__.return_value = traces
            tail_chart(qa, doc)
            with self.assertRaisesRegex(ValueError, 'scale'):
                tail_chart(dict(qa, precut_limit_N=.05), doc)
            qa['after']['precut_tail_N'][1][-1] += 1.e-8
            with self.assertRaisesRegex(ValueError, 'chart data'):
                tail_chart(qa, doc)


if __name__ == '__main__':
    unittest.main()
