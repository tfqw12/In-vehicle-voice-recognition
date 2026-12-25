import unittest
import numpy as np
from scripts.target_benchmark.stage6 import combine, summarize


class TestFusion(unittest.TestCase):
    def test_support(self):
        hard = np.array([0,0,2,0,0,0,0],dtype=float)
        standard = np.array([1,0,2,0,0,0,0],dtype=float)
        sensitive = np.array([0,1,2,1,1,1,1],dtype=float)
        out = combine(hard,standard,sensitive,1)
        np.testing.assert_array_equal(out['intersection'],hard)
        np.testing.assert_array_equal(out['union'],[1,1,2,1,1,1,1])
        np.testing.assert_array_equal(out['edge200'],[1,1,2,1,0,0,0])

    def test_empty_standard(self):
        z = np.zeros(6)
        out = combine(z,z,np.ones(6))
        np.testing.assert_array_equal(out['edge200'],z)
        np.testing.assert_array_equal(out['union'],np.ones(6))

    def test_reject_changed_or_corrupt(self):
        x = np.ones(2)
        for bad in [np.ones(1), np.zeros(2), np.array([np.nan,1])]:
            with self.assertRaises(ValueError):
                combine(x,x,bad)

    def test_scoring(self):
        def item(kind,units,ins):
            return dict(method='m',kind=kind,hypothesis_units=ins,reference_units=units,
                        substitutions=0,deletions=0,insertions=ins)
        rows = [item('conversation',3,1),item('conversation',0,2),item('target_absent',0,6)]
        out = summarize(rows)['m']
        self.assertEqual(out['cer'],1.)
        self.assertEqual(out['target_absent_nonempty'],1)
