"""CPU tests for the frozen target-speaker benchmark protocol."""
import itertools
import tempfile
from pathlib import Path
import unittest
import numpy as np
import soundfile as sf
from scripts.evaluate import edit_counts
from scripts.target_benchmark.protocol import (assign_splits,choose_threshold,conversation_windows,
    edit_alignment,evenly_select,fingerprint,intersection_seconds,mask_audio,merge_intervals)
from scripts.target_benchmark.frontends import gate_intervals,score_features
from scripts.target_benchmark.analyze import metrics,paired_bootstrap,retained_fraction
from scripts.target_benchmark.run import audio_key
from scripts.target_benchmark.retention_damage import retention_bucket, retained_seconds
from scripts.target_benchmark.presence_gate import activity_seconds


class TargetProtocolTest(unittest.TestCase):
    def test_merge_numpy_tied_starts(self):
        self.assertEqual(merge_intervals(np.array([[1.,3.],[1.,2.],[2.,4.],[5.,5.]])),[[1.,4.]])

    def test_merge_empty(self):self.assertEqual(merge_intervals([]),[])

    def test_intersection_uses_union(self):
        self.assertEqual(intersection_seconds([[0,2],[1,3]],1,4),2)

    def test_mask_clips_and_unions(self):
        np.testing.assert_array_equal(mask_audio(np.ones(10),[[-2,.3],[.2,.5],[.8,3]],10),[1,1,1,1,1,0,0,0,1,1])

    def test_mask_empty(self):np.testing.assert_array_equal(mask_audio(np.ones(4),[],1),np.zeros(4))

    def test_even_selection(self):
        self.assertEqual(evenly_select(list(range(9)),3),[0,4,8])

    def test_selection_short_pool(self):self.assertEqual(evenly_select([1,2],5),[1,2])

    def test_speaker_split_propagates_connections(self):
        rows=[{'session':'a','speakers':['x','y']},{'session':'b','speakers':['y','z']},{'session':'c','speakers':['v','w']}]
        self.assertEqual(assign_splits(rows,['x']),{'a':'development','b':'development','c':'evaluation'})

    def test_split_requires_evaluation(self):
        with self.assertRaises(ValueError):assign_splits([{'session':'a','speakers':['x']}],['x'])

    def test_split_requires_development(self):
        with self.assertRaises(ValueError):assign_splits([{'session':'a','speakers':['x']}],['z'])

    def test_threshold_rejects_evaluation_labels(self):
        with self.assertRaises(ValueError):choose_threshold([{'split':'evaluation','label':True,'score':.8}],[.3])

    def test_threshold_requires_both_classes(self):
        with self.assertRaises(ValueError):choose_threshold([{'split':'development','label':True,'score':.8}],[.3])

    def test_threshold_tie_chooses_stricter(self):
        rows=[{'split':'development','label':True,'score':.8},{'split':'development','label':False,'score':.1}]
        self.assertEqual(choose_threshold(rows,[0,.2,.4])['selected'],.4)

    def test_fingerprint_key_order(self):self.assertEqual(fingerprint({'a':1,'b':2}),fingerprint({'b':2,'a':1}))

    def test_windows_retain_complete_utterances(self):
        rows=[{'start':float(a),'end':float(a+2),'text':'测试'} for a in range(0,50,4)]
        spans=conversation_windows(rows,52,9,10)
        for a,b in spans:
            self.assertGreaterEqual(a,10)
            for row in rows:
                if min(row['end'],b)>max(row['start'],a):
                    self.assertGreaterEqual(row['start'],a-1e-6);self.assertLessEqual(row['end'],b+1e-6)

    def test_alignment_matches_existing_counts_exhaustively(self):
        strings=['']+[''.join(x) for n in range(1,4) for x in itertools.product('ab',repeat=n)]
        for reference,hypothesis in itertools.product(strings,repeat=2):
            counts=edit_counts(reference,hypothesis);alignment=edit_alignment(reference,hypothesis)
            for operation,field in [('substitution','substitutions'),('deletion','deletions'),('insertion','insertions')]:
                self.assertEqual(sum(x[0]==operation for x in alignment),counts[field],(reference,hypothesis,operation))

    def test_alignment_chinese_normalization(self):
        self.assertEqual([x[0] for x in edit_alignment('你好！','你们')],['equal','substitution'])

    def test_segment_gate(self):
        features={'segment_spans':np.array([[0,1],[1,2]])}
        self.assertEqual(gate_intervals(features,[.2,.8],.5,'segment'),[[1.,2.]])

    def test_frame_gate_intersects_vad(self):
        features={'frame_spans':np.array([[0,2,0,1],[1,3,1,2]]),'vad':np.array([[.3,.8],[1.5,2.5]])}
        self.assertEqual(gate_intervals(features,[.8,.2],.5,'frame'),[[.3,.8]])

    def test_cosine_features(self):
        values={'segment_emb':np.array([[1,0],[0,1]])}
        np.testing.assert_array_equal(score_features(values,np.array([1,0]),'segment'),[1,0])

    def test_negative_reference_metrics(self):
        row={'errors':3,'substitutions':0,'deletions':0,'insertions':3,'reference_units':0,
             'hypothesis_units':3,'duration':2,'speaker':'p'}
        result=metrics([row]);self.assertIsNone(result['cer']);self.assertEqual(result['empty_ref_nonempty_output_rate'],1)
        self.assertEqual(result['empty_ref_characters_per_minute'],90)

    def test_retention_empty_region(self):self.assertIsNone(retained_fraction([[0,1]],[]))

    def test_retention_overlap(self):self.assertEqual(retained_fraction([[0,1]],[[0,2]]),.5)

    def test_retention_damage_buckets(self):
        self.assertEqual(retention_bucket(0.0), "zero")
        self.assertEqual(retention_bucket(0.5), "gt0_le50")
        self.assertEqual(retention_bucket(0.9), "gt50_le90")
        self.assertEqual(retention_bucket(0.91), "gt90")
        self.assertAlmostEqual(retained_seconds([[0, 1], [2, 3]], 0.5, 2.5), 1.0)

    def test_presence_activity_seconds(self):
        self.assertAlmostEqual(activity_seconds([[0, 0.2], [1.0, 1.5]]), 0.7)

    def test_paired_bootstrap_rejects_ids(self):
        with self.assertRaises(ValueError):paired_bootstrap([{'source_id':'a'}],[{'source_id':'b'}],'session')

    def test_paired_bootstrap_known_gain(self):
        base=[{'source_id':str(i),'session':str(i),'reference_units':10,'errors':5} for i in range(3)]
        candidate=[dict(x,errors=3) for x in base]
        result=paired_bootstrap(base,candidate,'session',100)
        self.assertAlmostEqual(result['difference'],-.2);np.testing.assert_allclose(result['ci95'],[-.2,-.2])

    def test_paired_single_cluster_interval(self):
        base=[{'source_id':'a','session':'s','reference_units':10,'errors':5}]
        self.assertIsNone(paired_bootstrap(base,base,'session')['ci95'])

    def test_audio_key_depends_on_wave_and_model(self):
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'a.wav';b=Path(folder)/'b.wav'
            sf.write(a,np.zeros(1600,np.float32),16000,subtype='FLOAT');sf.write(b,np.zeros(1600,np.float32),16000,subtype='PCM_16')
            self.assertEqual(audio_key(a,'same'),audio_key(b,'same'))
            self.assertNotEqual(audio_key(a,'same'),audio_key(a,'different'))


if __name__=='__main__':unittest.main()
