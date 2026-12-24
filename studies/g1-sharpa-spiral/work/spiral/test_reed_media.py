"""Guard the distinction between native loads, native gaps and common-grid RMS."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from reed_movie import comparison, deltas, verify_badges


def sample():
    rows = []
    for step in (.5,.25):
        row = dict(dt_ms=step, gates={'ok': True})
        for role, v in (('before',1.),('after',.875)):
            row[role] = dict(left_stats=dict(full=80.*v), gap_mm=.099)
            row[role+'_native'] = dict(peak=16000.*v, rms=990.)
            row[role+'_solver_gap_mm'] = .066
            row[role+'_precut'] = dict(min_N=.047 if step==.5 else .049,
                                        common_min_N=.067,hz=1000/step,nonpositive_steps=0)
        rows.append(row)
    return dict(case='trial',baseline='covc2',passed=True,pairs=rows,window_s=[11.70,12.70],
                full_rms_hz=500,fine_peak_change_pct=-12.5,coarse_peak_change_pct=-12.5)


class ReedMediaTests(unittest.TestCase):
    def test_full_motion_versus_fourth_transfer(self):
        report = sample()
        coarse,fine = deltas(report)['displayed_measures']
        self.assertEqual(coarse['after'],dict(gap_um=66.,rms=70.,cut_mN=47.))
        self.assertEqual(fine['after']['cut_mN'],49.)
        with self.assertRaises(ValueError):
            deltas(dict(report,full_rms_hz=2000))

    def test_unsigned_or_decimated_tension_rejected(self):
        for field, v in (('hz',500), ('nonpositive_steps',1), ('min_N',-.01)):
            report = sample()
            report['pairs'][0]['after_precut'][field] = v
            with self.assertRaises(ValueError):
                deltas(report)

    def test_wrong_reference_or_missing_acceptance(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            report = sample()
            for bad in (dict(report, baseline='bayf4'), dict(report,passed=False)):
                (root/'trial_reed.json').write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    comparison(root,'trial')

    def test_annotated_cut_value_is_verified(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            report = sample()
            (root/'trial_reed.json').write_text(json.dumps(report))
            (root/'trial_verified').mkdir()
            qa = root/'trial_verified/grip_checks.json'
            item = dict(trial='trial',baseline='covc2', displayed_dt_ms=.5, **deltas(report))
            qa.write_text(json.dumps(item))
            verify_badges(root,'trial',False)
            item['displayed_measures'][0]['after']['cut_mN'] = 67.
            qa.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                verify_badges(root,'trial',False)


if __name__ == '__main__':
    unittest.main()
