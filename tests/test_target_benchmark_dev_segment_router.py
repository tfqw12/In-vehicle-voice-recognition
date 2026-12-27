"""Dev segment-router checks that use synthetic arrays only."""
import unittest

import numpy as np

from scripts.target_benchmark.dev_segment_router import route, segments


class SegmentRouterTest(unittest.TestCase):
    def setUp(self):
        self.hard = np.array([1., 0., -2., 0., 0.])
        self.fallback = np.array([1., 4., -2., 2., 3.])
        self.blocks = [(0, 0, .3), (1, .3, .5)]
        self.cfg = dict(fit_sessions=['a'], calibration_sessions=['b'], frame_positive_occupancy=.25)
        self.row = dict(source_id='example', session='a', partition='fit', registration='same_session',
                        spans=[[0, .25], [.25, .75], [.75, .85]], start=0, end=3)

    def test_routing_preserves_hard_samples_and_threshold_ties(self):
        out = route(self.hard, self.fallback, self.blocks, [.01, .2], .2, 10)
        np.testing.assert_array_equal(out, [1., 0., -2., 2., 3.])
        np.testing.assert_array_equal(self.hard, [1., 0., -2., 0., 0.])

    def test_reject_invalid_audio_or_gaps(self):
        for bad in (self.fallback[:-1], self.fallback+1, np.full(5, np.nan)):
            with self.assertRaises(ValueError):
                route(self.hard, bad, self.blocks, [1., 1.], .5, 10)
        for bad in (self.blocks[:1], [(0, 0, .3), (1, .4, .5)]):
            with self.assertRaises(ValueError):
                route(self.hard, self.fallback, bad, [1., 1.], .5, 10)

    def test_pairing_uses_durations_retains_tail_and_excludes_other_registrations(self):
        rows = [self.row, dict(self.row, registration='wrong_speaker')]
        x = np.array([[2.], [5.], [6.]])
        feat, y, parts, _ = segments(rows, x, np.array([.6, 0., 1.]), self.cfg)
        np.testing.assert_allclose(feat, [[4., 5.], [6., 6.]])
        np.testing.assert_array_equal(y, [0, 1])
        np.testing.assert_array_equal(parts, ['fit', 'fit'])
        # A label change must leave the observable feature vector untouched.
        other, _, _, _ = segments(rows, x, np.zeros(3), self.cfg)
        np.testing.assert_array_equal(feat, other)

    def test_reject_misassigned_partition(self):
        with self.assertRaises(ValueError):
            segments([dict(self.row, session='b')], np.ones((3, 2)), np.zeros(3), self.cfg)
