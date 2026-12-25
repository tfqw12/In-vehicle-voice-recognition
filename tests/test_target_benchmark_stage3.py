"""Synthetic CPU regression tests for conservative Stage-3 routing."""
import unittest
import tempfile
from pathlib import Path
import numpy as np
from scripts.target_benchmark.stage3 import conservative_intervals,policy_key,row_mask,risk_components
from scripts.target_benchmark.protocol import mask_audio,load_json,intersection_seconds

class ConservativeRoutingTests(unittest.TestCase):
    def setUp(self):
        self.c=load_json('configs/target_speaker_stage3.json')
        self.spans=[[0,.5],[.5,1],[1,1.5],[1.5,2]]
        self.x=np.zeros((4,12));self.x[:,10]=1
    def test_zero_cut_preserves_parent(self):
        self.assertEqual(conservative_intervals([[.2,1.8]],self.spans,np.zeros(4),self.x,0,self.c),[[.2,1.8]])
    def test_sustained_rejection_protects_run_edges(self):
        self.assertEqual(conservative_intervals([[0,2]],self.spans,np.zeros(4),self.x,.1,self.c),[[0.,.1],[1.9,2.]])
    def test_short_negative_run_is_kept(self):
        self.assertEqual(conservative_intervals([[0,2]],self.spans,[0,1,1,1],self.x,.1,self.c),[[0.,2.]])
    def test_high_cosine_protects(self):
        self.x[:,1]=.3
        self.assertEqual(conservative_intervals([[0,2]],self.spans,np.zeros(4),self.x,.1,self.c),[[0.,2.]])
    def test_missing_embedding_protects(self):
        self.x[:,10]=0
        self.assertEqual(conservative_intervals([[0,2]],self.spans,np.zeros(4),self.x,.1,self.c),[[0.,2.]])
    def test_output_never_adds_verified_samples(self):
        rng=np.random.default_rng(42)
        for _ in range(20):
            kept=[[.2,.7],[1.1,1.9]];p=rng.uniform(size=4)
            out=conservative_intervals(kept,self.spans,p,self.x,.3,self.c)
            wave=rng.normal(size=32000).astype(np.float32);parent=mask_audio(wave,kept);result=mask_audio(parent,out)
            self.assertTrue(np.all((result==parent)|(result==0)))
            for a,b in out:self.assertAlmostEqual(intersection_seconds(kept,a,b),b-a)
    def test_annotation_fields_have_no_effect(self):
        a=conservative_intervals([[0,2]],self.spans,[0]*4,self.x,.3,self.c)
        c=dict(self.c,target_activity_retained_fraction=1,reference='irrelevant')
        self.assertEqual(a,conservative_intervals([[0,2]],self.spans,[0]*4,self.x,.3,c))
    def test_nan_rejected(self):
        with self.assertRaises(ValueError):conservative_intervals([[0,2]],self.spans,[np.nan]*4,self.x,.3,self.c)
    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):conservative_intervals([[0,2]],self.spans,[2]*4,self.x,.3,self.c)
    def test_wrong_shape_rejected(self):
        with self.assertRaises(ValueError):conservative_intervals([[0,2]],self.spans,[0],self.x,.3,self.c)
    def test_partition_mask_ignores_stress_registration(self):
        rows=[dict(start=0,end=2,partition='fit',registration='same_session'),dict(start=2,end=4,partition='fit',registration='wrong_speaker')]
        self.assertEqual(row_mask(rows,4,'fit').tolist(),[True,True,False,False])
    def test_policy_key_stable(self):
        self.assertEqual(policy_key({'window_cut':.1,'segment_cut':0}),'w0.1_s0')
    def test_missing_controls_fail(self):
        with self.assertRaises((ValueError,ZeroDivisionError)):
            risk_components([],self.c)
    def test_seed_protocol_has_three_distinct_seeds(self):
        self.assertEqual(len(set(self.c['training_seeds'])),3)

    def test_batch_replay_preserves_frozen_result(self):
        from scripts.target_benchmark.stage2 import cache_result_if_missing
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'entry.json'
            self.assertTrue(cache_result_if_missing(path,{'result':{'text':'first'}}))
            self.assertFalse(cache_result_if_missing(path,{'result':{'text':'second'}}))
            self.assertEqual(load_json(path)['result']['text'],'first')

    def test_manifest_text_hash_is_portable_across_line_endings(self):
        from scripts.target_benchmark.stage3_validate import normalized_text_hash
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'a.txt';b=Path(folder)/'b.txt'
            a.write_bytes(b'first\nsecond\n');b.write_bytes(b'first\r\nsecond\r\n')
            self.assertEqual(normalized_text_hash(a),normalized_text_hash(b))

if __name__=='__main__':unittest.main()
