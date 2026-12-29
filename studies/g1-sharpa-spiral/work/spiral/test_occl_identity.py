"""Synthetic support cases and optional read-only cached image replay."""

import unittest
import numpy as np

from occl_identity import has_support


def hand(dx=0., dy=0.):
    return np.arange(42, dtype=float).reshape(21, 2) + [dx, dy]


class IdentitySupport(unittest.TestCase):
    def test_mean_and_order_independence(self):
        # A representative crop alone would falsely pass.
        pair = np.stack([hand(30), hand(50)])
        near = np.stack([hand()])
        self.assertFalse(has_support(pair, near))
        self.assertFalse(has_support(pair[::-1], near))
        self.assertTrue(has_support(pair, np.stack([hand(10)])))

    def test_original_singleton_euclidean_radius(self):
        near = np.stack([hand()])
        self.assertTrue(has_support([hand(36)], near))
        self.assertFalse(has_support([hand(30, 30)], near))
        self.assertFalse(has_support([hand(36.01)], near))

    def test_preclustered_triplet_and_absent_neighbor(self):
        empty = np.empty((0, 21, 2))
        self.assertTrue(has_support([hand(), hand(5), hand(10)], empty))
        self.assertFalse(has_support([hand(), hand(5)], empty))
        self.assertFalse(has_support(empty, [hand()]))

    def test_invalid_evidence(self):
        invalid = hand(np.nan)
        self.assertFalse(has_support([hand()], [invalid]))
        self.assertFalse(has_support([hand(), hand(), invalid], [hand()]))
        self.assertTrue(has_support([hand()], [invalid, hand()]))
        with self.assertRaises(ValueError):
            has_support([hand()[:10]], [hand()])

    def test_local_replay_without_manual_exclusions(self):
        import occl_landmarks as occl
        if not (occl.BASE.exists() and occl.DEST.exists()):
            self.skipTest("Cached proposals unavailable")
        with np.load(occl.BASE, allow_pickle=False) as base:
            z = {key: base[key] for key in base.files}
        with np.load(occl.DEST, allow_pickle=False) as cache:
            z.update({key: cache[key] for key in occl.COLUMNS})
            expected = cache["added_left"]
            selected = cache["chosen"][:, 1]
            measurements = cache["measured_uv"][:, 1]
        p, f = z["pixels"], z["frame"]
        valid = occl.eligible(z) & (z["category"] < -.63)
        added = np.zeros_like(expected)
        for k, (i, votes, _) in occl.recover(z).items():
            near = valid & (np.abs(f - k) <= 2) & (f != k)
            seen = z["observed"][:, 1] & (np.abs(np.arange(len(added)) - k) <= 2)
            neighbors = np.concatenate([p[near], z["measured_uv"][seen, 1]])
            uv = p[votes].mean(axis=0)
            if not has_support(p[votes], neighbors):
                continue
            if np.ptp(uv[:, 0]) < 80. or uv[:, 1].max() > 607.:
                continue
            added[k] = True
            self.assertEqual(i, selected[k])
            np.testing.assert_array_equal(uv, measurements[k])
        np.testing.assert_array_equal(added, expected)


if __name__ == "__main__":
    unittest.main()
