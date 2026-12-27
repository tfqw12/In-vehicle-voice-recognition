"""Check public reconstruction and synthetic local attribution edge cases."""
import unittest
from collections import Counter

import numpy as np

from scripts.target_benchmark.stage7_local_envelopes import (
    aligned_lag, compare, composition, runs,
)
from scripts.target_benchmark.stage7_pair_sensitivity import BASE, REVS, read, verify
from scripts.target_benchmark.stage7_revision import paired_counts


class RevisionTest(unittest.TestCase):
    def test_mixed_pairing(self):
        result = paired_counts([{'fu':a,'gu':b} for a,b in [(1,0),(0,0),(10,4),(0,3)]])
        for key in ('neither','both','fallback_only','gate_only'):
            self.assertEqual(result[key],1)
        self.assertEqual(result['fu_mean_nonempty'],5.5)
        self.assertEqual(result['gu_max'],4)

    def test_frame_coverage_and_minimum_run(self):
        m = np.ones((43,160),bool)
        m[20,:17] = False
        m[22,:16] = False
        m[40,:17] = False
        self.assertEqual(runs(m.ravel()), [(0,20)])

    def test_enrollment_lag_sign(self):
        x = np.random.default_rng(95).normal(size=600)
        self.assertEqual(aligned_lag(x,np.roll(x,2),np.ones(600,bool)),2)
        self.assertEqual(aligned_lag(x,x,np.zeros(600,bool)),0)

    def test_missing_samples_and_gain(self):
        x = np.repeat(np.arange(1,21,dtype=float),160)
        m = np.ones(x.size,bool)
        m[::10] = False
        z = x*.18
        z[~m] = 1e6
        t,o = compare(x,z,x[::-1],m)
        self.assertAlmostEqual(t,1.)
        self.assertLess(o,0)
        self.assertIsNone(compare(x,np.ones_like(x),x,m))

    def test_annotation_partition(self):
        mask = np.ones(10,bool)
        target = np.arange(10)<8
        self.assertEqual(composition(target,~target,mask),'target')
        self.assertEqual(composition(target,target,mask),'overlap')
        self.assertEqual(composition(target,mask,mask),'overlap')
        self.assertEqual(composition(target,np.arange(10)>4,mask),'mixed')

    def test_draws(self):
        results = verify()
        self.assertTrue(all(r['ordered_draws']==729 for r in results))
        self.assertAlmostEqual(results[-1]['effect_pp'],7.00104049825,places=8)
        self.assertLess(results[-3]['low_pp'],0.)
        self.assertGreater(results[-3]['high_pp'],0.)

    def test_all_public_counts(self):
        rows = read(REVS/'paired_edits.csv')
        self.assertEqual(len(rows),994)
        self.assertFalse({'reference','speaker','source_id','audio','hypothesis','prediction'}&set(rows[0]))
        tasks = Counter((r['session'],r['task']) for r in rows)
        self.assertEqual(Counter(tasks.values()),{2:497})
        windows = Counter((r['session'],r['window']) for r in rows if r['kind']=='conversation')
        self.assertEqual(Counter(windows.values()),{4:200})
        for split in ('Eval1','Eval2'):
            for metric in read(BASE/f'{split.lower()}_metrics.csv'):
                method = {'hard_025':'hard','raw_all_03':'fallback','raw_all_03_presence_gate':'gate'}[metric['method']]
                sub = [r for r in rows if r['split']==split and r['kind']==metric['kind'] and r['registration']==metric['registration']]
                self.assertEqual(len(sub),int(metric['tasks']))
                self.assertEqual(sum(int(r['chars']) for r in sub),int(metric['reference_units']))
                for k in ('substitutions','deletions','insertions'):
                    self.assertEqual(sum(int(r[method+'_'+k[0]]) for r in sub),int(metric[k]))
                empty = [int(r[method+'_output_units']) for r in sub if r['chars']=='0']
                self.assertEqual(sum(empty),int(metric['output_units_on_empty_ref']))
                self.assertEqual(sum(x>0 for x in empty),int(metric['nonempty_output']))

    def test_release_budget(self):
        pooled = [r for r in read(REVS/'release_budget.csv') if r['split']=='Pooled']
        for r in pooled:
            self.assertEqual(r['nonempty'], r['recorded_gate_count'])
        self.assertEqual(len(pooled),6)

    def test_verification_denominators(self):
        short, = [r for r in read(REVS/'verification_curve.csv') if r['split']=='Pooled' and
                  r['duration_bin']=='short' and float(r['cutoff'])==.3]
        self.assertEqual([int(short[k]) for k in ['same_n','same_accepted','different_n','different_accepted']],
                         [794,93,794,26])
