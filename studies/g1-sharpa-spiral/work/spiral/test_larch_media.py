"""Check native left-index measurements and the numbers displayed on both clocks."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

import larch_focus as focus
import larch_movie as movie
from test_iris_media import report as earlier_report


def report():
    data = dict(earlier_report(), baseline=movie.BASE)
    for i,p in enumerate(data['pairs']):
        p['after_touchdown']['events'][0]['first_N'] = (.15,.11)[i]
        for role in movie.ROLES:
            p[role]['path_mm'] = [0.,4.,0.,0.,.09,0.]
        p['after']['path_mm'][4] = (.091,.081)[i]
    return data


class LarchMediaTests(unittest.TestCase):
    def test_fourth_force_separate_from_whole_winding_path(self):
        data = report()
        fields = movie.deltas(data)
        self.assertEqual(fields['index_slip_window_s'], [5.6,13.56])
        self.assertEqual(fields['index_touchdown'][0]['change_pct'], 0.)
        self.assertLess(fields['index_touchdown'][1]['change_pct'], 0.)
        a,b = fields['left_index_slip']
        self.assertEqual((a['hz'],b['hz']),(2000,4000))
        self.assertGreater(a['change_pct'],0.)
        self.assertAlmostEqual(b['change_pct'],-10.)
        self.assertEqual(b['after_mm'],.081)

    def test_fail_independently_on_each_target(self):
        for i,rise in ((0,.151),(1,.15),(1,.151)):
            data = report()
            data['pairs'][i]['after_touchdown']['events'][0]['first_N'] = rise
            with self.assertRaises(ValueError):
                movie.deltas(data)
        for invalid in (-.1,.09,.099,float('nan')):
            data = report()
            data['pairs'][1]['after']['path_mm'][4] = invalid
            with self.assertRaises(ValueError):
                movie.deltas(data)
        data = report()
        data['pairs'].reverse()
        with self.assertRaises(ValueError):
            movie.deltas(data)
        for i in (0,1):
            data = report()
            pair = data['pairs'][i]
            pair['after_solver_gap_mm'] = pair['before_solver_gap_mm']
            with self.assertRaises(ValueError):
                movie.deltas(data)

    def test_subframe_slip_and_outside_fourth_still_count(self):
        for hz,suffix,pair in zip(movie.RATES,movie.VERSIONS,report()['pairs'],strict=True):
            with TemporaryDirectory() as d:
                folder = Path(d)
                name = 'trial'+suffix
                count = round(7.96*hz)
                log = np.zeros((count,2,6))
                log[1,0,1] = 4.
                log[3,0,4] = .06
                log[round((11.9-5.6)*hz)+1,0,4] = pair['after']['path_mm'][4]-.06
                self.assertEqual(log[::hz//500,0,4].sum(),0.)
                np.savez(folder/(name+'.npz'),dt=1./hz,slip_log=log,
                         force_stats=(5.6+np.arange(count)/hz)[:,None])
                packet = folder/'trial_glide.npz'
                np.savez(packet,**{name+'_path':log[:,0]})
                s = movie.native_slip(folder,'trial',suffix,pair,'after',hz)
                self.assertEqual(s['slip_mm'],pair['after']['path_mm'][4])
                self.assertEqual(s['slip_samples'],count)
                bad = deepcopy(pair)
                bad['after']['path_mm'][4] -= .06
                with self.assertRaises(AssertionError):
                    movie.native_slip(folder,'trial',suffix,bad,'after',hz)
                log[[3,4]] = log[[4,3]]
                np.savez(packet,**{name+'_path':log[:,0]})
                with self.assertRaises(AssertionError):
                    movie.native_slip(folder,'trial',suffix,pair,'after',hz)

    def test_transfer_table_must_match_public_slip_and_baseline(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            data = report()
            source = root/'trial_larch.json'
            source.write_text(json.dumps(data))
            dest = root/'trial_verified'
            dest.mkdir()
            item = dict(trial='trial',baseline=movie.BASE,displayed_dt_ms=.50,**movie.deltas(data))
            (dest/'grip_checks.json').write_text(json.dumps(item))
            transfer = dest/'transfer_checks.json'
            item.update(before_left_index_mm=[.09,.09],after_left_index_mm=[.091,.081])
            transfer.write_text(json.dumps([item]))
            movie.verify_badges(root,'trial',True)
            item['after_left_index_mm'].reverse()
            transfer.write_text(json.dumps([item]))
            with self.assertRaises(ValueError):
                movie.verify_badges(root,'trial',True)
            source.write_text(json.dumps(dict(data,baseline='fnqg1')))
            with self.assertRaises(ValueError):
                movie.comparison(root,'trial')

    def test_bottom_row_does_not_overlap_title_or_adjacent_grid(self):
        draw = Mock()
        grid = dict(before=dict(slip_mm=.09758),after=dict(slip_mm=0.),slip_change_pct=-100.)
        focus.footer(draw,dict(grids=[grid,grid]))
        self.assertEqual(draw.text.call_count,10)
        right = 0
        for call in draw.text.call_args_list:
            (x,y),text = call.args
            x0,y0,x1,y1 = call.kwargs['font'].getbbox(text,anchor=call.kwargs['anchor'])
            self.assertGreaterEqual(x+x0-right,8)
            self.assertGreater(y+y0,1010)
            self.assertLess(y+y1,1080)
            right = x+x1
        self.assertLess(right,1920)


if __name__ == '__main__':
    unittest.main()
