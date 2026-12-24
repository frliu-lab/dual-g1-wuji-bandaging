"""Both native clocks must survive the media pipeline, including sub-frame spikes."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fern_focus as focus
from fern_movie import BASE, RATES, comparison, deltas, verify_badges
from test_reed_media import sample


def report():
    data = dict(sample(),baseline=BASE)
    for p, hz in zip(data['pairs'],RATES,strict=True):
        p['before_solver_gap_mm'] = .06525
        p['after_solver_gap_mm'] = .06532
        for r, v in (('before', 1.),('after', .875)):
            p[r+'_native'].update(time_s=11.925+1.5/hz,joint=43 if hz==4000 else 47,
                                  peak=8*hz*v)
    return data


class FernMediaTests(unittest.TestCase):
    def test_fine_impulse_invisible_after_downsampling(self):
        q = np.zeros((4160,22))
        q[887,7] = 1.e-7
        row = focus.fourth(q,4000)
        t,peak = focus.envelope(q,4000,row)
        self.assertEqual(len(t),4000)
        self.assertAlmostEqual(peak.max(),19200.)
        self.assertEqual(focus.anatomy(row['joint']),('left_index_PIP','index'))
        self.assertEqual(focus.fourth(q[::8],500)['peak'],0.)
        with self.assertRaises(ValueError):
            focus.envelope(q,4000,dict(row,time_s=t[peak.argmax()-1]))
        with self.assertRaises(ValueError):
            focus.envelope(q[::8],500,focus.fourth(q[::8],500))

    def test_native_finger_labels_can_differ(self):
        a,b = deltas(report())['native_handoff']
        self.assertEqual((a['hz'],b['hz']),(2000,4000))
        self.assertEqual((a['after']['joint'],b['after']['joint']),(47,43))
        self.assertEqual((a['after']['peak'],b['after']['peak']),(14000.,28000.))

    def test_grid_swaps_and_false_gains(self):
        data = report()
        data['pairs'].reverse()
        with self.assertRaises(ValueError):
            deltas(data)
        for index in range(2):
            data = report()
            p = data['pairs'][index]
            p['after_solver_gap_mm'] = p['before_solver_gap_mm']
            with self.assertRaises(ValueError):
                deltas(data)
            data = report()
            p = data['pairs'][index]
            p['after_native']['peak'] = p['before_native']['peak']
            data[('coarse','fine')[index]+'_peak_change_pct'] = 0.
            with self.assertRaises(ValueError):
                deltas(data)

    def test_verify_peak_and_finger(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            data = report()
            (root/'trial_fern.json').write_text(json.dumps(data))
            (root/'trial_verified').mkdir()
            file = root/'trial_verified/grip_checks.json'
            item = dict(trial='trial',baseline=BASE,displayed_dt_ms=.50,**deltas(data))
            file.write_text(json.dumps(item))
            verify_badges(root,'trial',False)
            item['native_handoff'][1]['after']['joint'] = 47
            file.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                verify_badges(root,'trial',False)
            (root/'trial_fern.json').write_text(json.dumps(dict(data,baseline='covc2')))
            with self.assertRaises(ValueError):
                comparison(root,'trial')

    def test_source_indices_and_native_clock(self):
        self.assertEqual(len(focus.TICKS),160)
        self.assertEqual((focus.CLIP.start,focus.CLIP.stop),(146,186))
        np.testing.assert_array_equal(focus.TICKS[::4],560+4*np.arange(146,186))
        for x in focus.COLS:
            self.assertAlmostEqual(focus.xp(x,11.70),x+245)
            self.assertAlmostEqual(focus.xp(x,12.70),x+878)

    def test_decode_regions_keep_all_simulations_and_chart(self):
        frame = np.zeros((1080,1920,3),np.uint8)
        for i,x in enumerate(focus.LEFT):
            frame[focus.TOP:focus.TOP+focus.SIZE[1],x:x+focus.SIZE[0]] = i+1
        frame[600:] = 4
        portions = focus.sample(frame)
        self.assertEqual(len(portions),4)
        for j,portion in enumerate(portions):
            np.testing.assert_array_equal(portion,j+1)


if __name__=='__main__':
    unittest.main()
