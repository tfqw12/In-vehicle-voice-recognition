"""CPU-only checks for whole-pair resampling and paired aggregate counts."""
import unittest
import numpy as np

from scripts.target_benchmark.stage7_group_analysis import (
    counts, group, indices, measures, merge,
)


def trial(kind, chars, hard, fallback, gate):
    row = dict(kind=kind, chars=chars, session='session-1')
    for method, errors in [('hard', hard), ('fallback', fallback), ('gate', gate)]:
        row.update({method+'_s': 0, method+'_d': errors if chars else 0,
                    method+'_i': 0, method+'_output_units': 0 if not errors else 1})
    return row


class PairGroupTests(unittest.TestCase):
    def test_three_pair_draws_enumerate_whole_groups(self):
        draws = indices('Eval1', ['Eval1-P1', 'Eval1-P2', 'Eval1-P3'])
        self.assertEqual(draws.shape, (27, 3))
        self.assertEqual(len({tuple(x) for x in draws}), 27)
        np.testing.assert_array_equal(draws[0], [0, 0, 0])
        np.testing.assert_array_equal(draws[-1], [2, 2, 2])

    def test_pooled_draws_keep_the_two_sets_separate(self):
        keys = [f'Eval{s}-P{p}' for s in (1, 2) for p in (1, 2, 3)]
        draws = indices('Pooled', keys)
        self.assertEqual(draws.shape, (729, 6))
        self.assertTrue(np.all(draws[:, :3] < 3))
        self.assertTrue(np.all(draws[:, 3:] >= 3))

    def test_additional_pair_draws_are_deterministic(self):
        first = indices('Extra', [f'A{x:02d}' for x in range(12)])
        second = indices('Extra', [f'A{x:02d}' for x in range(12)])
        self.assertEqual(first.shape, (50000, 12))
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all((first >= 0) & (first < 12)))

    def test_unexpected_original_group_counts_fail(self):
        with self.assertRaises(ValueError):
            indices('Eval1', ['pair-1', 'pair-2'])

    def test_counts_separate_conversation_and_absence_denominators(self):
        rows = [trial('conversation', 100, 70, 65, 69),
                trial('target_absent', 0, 1, 1, 0)]
        d = measures(counts(rows))
        self.assertEqual((d['conversations'], d['controls'], d['chars']), (1, 1, 100))
        self.assertEqual(d['fallback_cer_pp'], -5)
        self.assertEqual(d['release_cer_pp'], 4)
        self.assertEqual(d['release_absent_pp'], -100)

    def test_empty_reference_denominator_fails(self):
        with self.assertRaises(ValueError):
            counts([trial('target_absent', 0, 1, 1, 0)])

    def test_merge_sums_denominators_before_computing_micro_effect(self):
        a = counts([trial('conversation', 100, 70, 65, 69),
                    trial('target_absent', 0, 1, 1, 0)])
        b = counts([trial('conversation', 300, 210, 207, 207),
                    trial('target_absent', 0, 0, 0, 0)])
        d = measures(merge([a, b]))
        self.assertEqual(d['chars'], 400)
        self.assertEqual(d['fallback_cer_pp'], -2)
        self.assertEqual(d['release_cer_pp'], 1)

    def test_group_order_is_stable(self):
        self.assertEqual(list(group([{'pair': 'B'}, {'pair': 'A'}], 'pair')), ['A', 'B'])


if __name__ == '__main__':
    unittest.main()
