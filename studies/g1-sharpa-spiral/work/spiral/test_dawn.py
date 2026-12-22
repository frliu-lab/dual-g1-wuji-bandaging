"""Guard the new fine-grid acceptance tests and their video annotations."""
from copy import deepcopy
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

import dawn_archive as archive
import dawn_evidence as check


def source(case):
    rows = []
    for hz in check.HZ:
        coarse = hz == 2000
        old = case == check.BASE
        earlier = dict(path_mm=[0., 4.14], gap_mm=.0645, left_stats=dict(full=88.))
        values = dict(path_mm=[0., 4.06, .9, 0., .09, .097], drift_mm=2.87,
                      gap_mm=.06496, left_stats=dict(full=87.4))
        native = dict(peak=22222. if coarse else (39416. if old else 33000.),
                      rms=804. if coarse else (592.0588 if old else 575.))
        cut = dict(hz=hz, nonpositive_steps=0, min_N=.034)
        row = dict(dt_ms=1000/hz, before=earlier, after=values, after_native=native,
                   before_native=dict(peak=23612., rms=830.), before_solver_gap_mm=.0645,
                   after_solver_gap_mm=.06495, after_middle=dict(path_mm=0.),
                   before_precut=dict(cut, min_N=.003), after_precut=cut, precut=cut,
                   before_retreat=dict(travel_mm=.28), after_retreat=dict(travel_mm=.22),
                   after_replay=dict(full_rms_rad_s3=87.4), after_support=dict(unsupported=0))
        row['gates'] = dict(check.prior.goals(row), retreat_travel=True)
        rows.append(row)
    return dict(case=case, baseline=check.prior.BASE, passed=True, config={}, pairs=rows,
                window_s=list(check.WINDOW), retreat_sha256='hash_' + case)


def angles(case, suffix):
    width = 8 if suffix else 4
    return dict(fourth=np.zeros((520*width, 22)), left=np.zeros((16001, 22)))


class Dawn(unittest.TestCase):
    def setUp(self):
        self.base = source(check.BASE)
        self.current = source('trial')

    def compare(self):
        with (patch('builtins.print'), patch.object(check.prior, 'traces', side_effect=angles),
              patch.object(check.prior, 'replay', return_value=dict(full_rms_rad_s3=87.4))):
            return check.comparison('trial', self.base, self.current)

    def test_compare_verified_after_channels(self):
        reference = deepcopy(self.current)
        result = self.compare()
        self.assertTrue(result['passed'])
        self.assertEqual(self.current, reference)
        self.assertEqual(result['baseline'], check.BASE)
        self.assertEqual(result['before_retreat_sha256'], self.base['retreat_sha256'])
        self.assertEqual(result['retreat_sha256'], self.current['retreat_sha256'])
        for i, row in enumerate(result['pairs']):
            self.assertEqual(row['before_native'], self.base['pairs'][i]['after_native'])
            self.assertEqual(row['after_native'], self.current['pairs'][i]['after_native'])
        self.assertAlmostEqual(result['fine_peak_change_pct'], 100*(33000/39416-1))

    def test_fine_limits_are_strict_and_independent(self):
        for field, val in (('peak', 36298.), ('rms', 592.059), ('rms', 592.0588)):
            self.current = source('trial')
            self.current['pairs'][1]['after_native'][field] = val
            result = self.compare()
            self.assertFalse(result['passed'])
            self.assertFalse(result['pairs'][1]['gates']['fine_' + field])
        self.current = source('trial')
        self.base['pairs'][1]['after_native']['peak'] = 33000.
        self.assertFalse(self.compare()['passed'])

    def test_reject_changed_clocks_prior_gates_and_unloaded_finger(self):
        self.current['pairs'].reverse()
        with self.assertRaisesRegex(ValueError, 'solver grid'):
            self.compare()
        for role, field, value in (('after_native', 'rms', 830.),
                                   ('after_retreat', 'travel_mm', .28),
                                   ('after_precut', 'min_N', .003),
                                   ('after_middle', 'path_mm', .0101),
                                   ('gates', 'native_clearance', False)):
            self.current = source('trial')
            self.current['pairs'][0][role][field] = value
            with self.assertRaisesRegex(ValueError, 'prior gates'):
                self.compare()
        self.current = source('trial')
        self.current['pairs'][0]['after_support']['unsupported'] = 1
        self.assertFalse(self.compare()['passed'])

    def test_native_and_common_replay_must_agree(self):
        data = angles('trial', 'Half')
        data['fourth'][8, 1] = .01
        row = self.current['pairs'][1]
        with (patch.object(check.prior, 'traces', return_value=data),
              patch.object(check.prior, 'replay', return_value=row['after_replay'])):
            with self.assertRaises(AssertionError):
                check.check_row(row, 'trial', 'Half', 4000)

    def test_earlier_replays_and_saved_evidence_are_required(self):
        with self.assertRaisesRegex(ValueError, 'new paired trial'):
            check.compare(check.BASE)
        with patch.object(check.prior, 'verify', side_effect=ValueError('prior evidence')):
            with self.assertRaisesRegex(ValueError, 'prior evidence'):
                check.verify('trial')
        doc = self.compare()
        with (patch.object(check, 'compare', return_value=doc),
              patch.object(check, 'read', return_value=dict(doc, fine_peak_change_pct=0.))):
            with self.assertRaisesRegex(ValueError, 'changed fourth-transfer'):
                check.verify('trial')

    def test_signed_label_cannot_use_coarse_or_rounded_peak(self):
        doc = self.compare()
        item = dict(fine_peak_change_pct=doc['fine_peak_change_pct'])
        archive.peak_label(item, doc)
        for value in (0., -doc['fine_peak_change_pct'], round(doc['fine_peak_change_pct'], 2)):
            with self.assertRaisesRegex(ValueError, 'fine peak change'):
                archive.peak_label(dict(fine_peak_change_pct=value), doc)
        doc['pairs'].reverse()
        with self.assertRaisesRegex(ValueError, 'solver order'):
            check.fine_peak_change(doc)

    def test_public_and_local_movie_counts_and_hashes(self):
        rows = {name: [] for name in ('robot', 'grip', 'transfer', 'sync')}
        for i, (label, name, frames, matches) in enumerate(archive.MOVIES):
            rows[label].append(dict(file=name, frames=frames, fps=25, size=[960, 540] if i < 2 else [1920, 1080],
                                    min_panel_mean=63., min_panel_std=22., source_matches=matches,
                                    worst_source_frame_mae=2. if matches else None,
                                    sha256=hashlib.sha256(b'bytes').hexdigest()))
        def read(name):
            if name.endswith('_audit'):
                return dict(overlaps_s=[[], [], [], [12., 12.25]])
            label = name.split('/')[-1].split('_')[0]
            return dict(files=rows[label]) if label == 'grip' else rows[label]
        with (patch('builtins.print'), patch.object(archive, 'read', side_effect=read),
              patch.object(archive, 'chart'), patch.object(archive, 'verify'),
              patch.object(archive, 'record') as check_touch,
              patch.object(archive, 'transfer') as transfer,
              patch('pathlib.Path.read_bytes', return_value=b'bytes') as load):
            archive.validate('trial')
            check_touch.assert_called_once_with('trial')
            self.assertEqual(load.call_count, 2)
            archive.validate('trial', local=True)
            self.assertEqual(load.call_count, 9)
            transfer.assert_called_once()
            rows['robot'][0]['sha256'] = 'different'
            with self.assertRaisesRegex(ValueError, 'G1_Sharpa_spiral'):
                archive.validate('trial')


if __name__ == '__main__':
    unittest.main()
