"""Synthetic scientific-validity tests for activity calibration and routing."""
import inspect
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scripts.target_benchmark.stage2 import (activity_labels,aggregate_features,
    choose_cut,frame_features,route_wave,validate_split,score_row)
from scripts.target_benchmark.stage1_analysis import route_metrics

class Stage2Tests(unittest.TestCase):
    def test_registered_activity_uses_supplied_identity_regions(self):
        y,occ=activity_labels([[0,.5],[.5,1]],[[.6,.9]],.25)
        np.testing.assert_array_equal(y,[0,1])
        self.assertAlmostEqual(occ[1],.6)

    def test_overlapping_labels_use_union(self):
        _,occ=activity_labels([[0,1]],[[0,.8],[.2,1]],.25)
        self.assertAlmostEqual(occ[0],1.)

    def test_split_rejects_evaluation_session(self):
        rows=[{'session':'a','split':'development','target_speaker':'x'},
              {'session':'b','split':'evaluation','target_speaker':'y'}]
        with self.assertRaises(ValueError):
            validate_split({'fit_sessions':['a'],'calibration_sessions':['b']},rows)

    def test_split_keeps_sessions_grouped(self):
        rows=[{'session':'a','split':'development','target_speaker':'x'},
              {'session':'b','split':'development','target_speaker':'x'},
              {'session':'c','split':'evaluation','target_speaker':'y'}]
        validate_split({'fit_sessions':['a'],'calibration_sessions':['b']},rows)

    def test_cut_preserves_calibration_recall(self):
        cut,trials=choose_cut([1,1,0,0],[.9,.6,.4,.1],[.2,.5,.7],.95)
        self.assertEqual(cut,.5)

    def test_router_has_annotation_free_signature(self):
        for f in (route_wave,frame_features,aggregate_features):
            self.assertFalse(set(inspect.signature(f).parameters)&{'reference','labels','target_intervals','example'})

    def test_segment_low_confidence_zero(self):
        out,kept,_=route_wave(np.ones(16000),np.ones(16000),[.1,.9],[[0,.5],[.5,1]],.5,'segment_mlp')
        self.assertEqual(float(out[:8000].sum()),0.)
        self.assertEqual(float(out[8000:].sum()),8000.)
        self.assertEqual(len(out),16000)
        self.assertEqual(kept,[[.5,1.]])

    def test_uncertainty_falls_back_to_wesep(self):
        ext=np.ones(16000);verified=np.zeros(16000)
        out,kept,fallback=route_wave(ext,verified,[.6,.9],[[0,.5],[.5,1]],.5,'segment_router')
        self.assertEqual(float(out[:8000].sum()),8000.)
        self.assertEqual(float(out[8000:].sum()),0.)
        self.assertEqual(fallback,[[0.,.5]])

    def test_energies_are_finite_for_silence(self):
        features={'frame_spans':np.array([[0,1,0,.5],[0,1,.5,1]]),
            'frame_emb':np.zeros((2,192)),'vad':np.zeros((0,2))}
        x,spans=frame_features(features,features,np.zeros(192),np.zeros(16000),np.zeros(16000),6)
        self.assertTrue(np.isfinite(x).all())
        self.assertEqual(x.shape,(2,12))
        self.assertEqual(x[0,-1],6)

    def test_gate_ignores_ground_truth_retained_fraction(self):
        def run(fraction):
            preds=[];per={}
            for split in ('development','evaluation'):
                sid=split
                for method in ('target_vad','wesep','wesep_verify'):
                    preds.append({'source_id':sid,'registration':'same_session','method':method,
                        'reference':'甲','prediction':'甲乙','retained_intervals':[]})
                per[sid]={'source_id':sid,'registration':'same_session','method':'target_vad',
                    'kind':'conversation','split':split,'speaker':'P0247','duration':20,
                    'target_activity_retained_fraction':fraction,'reference_units':1}
            with tempfile.TemporaryDirectory() as tmp:
                return route_metrics(preds,per,Path(tmp))
        a,b=run(0.),run(1.)
        self.assertEqual(a,b)
        self.assertEqual(a[0]['cer'],1.)

    def test_wrong_registration_has_two_reference_scores(self):
        task={'source_id':'x','session':'001','speaker':'P0247','split':'development',
            'kind':'conversation','registration':'wrong_speaker','duration':1.,'method':'m'}
        row=score_row(task,'乙',{'reference':'甲','competitor_reference':'乙'})
        self.assertEqual(row['errors'],1)
        self.assertEqual(row['registered_errors'],0)

class AcousticDiagnosticTests(unittest.TestCase):
    def test_energy_retention_keeps_same_gain(self):
        from scripts.target_benchmark.stage2_diagnostics import energy_retention
        parent=np.ones(16000)
        output=parent.copy();output[:8000]=0
        self.assertAlmostEqual(energy_retention(parent,output,[[0,1]]),.5)
        self.assertEqual(energy_retention(parent,output,[[0,.5]]),0)
        self.assertIsNone(energy_retention(parent,output,[]))

    def test_sdi_attributes_all_reference_anchored_edits(self):
        from scripts.target_benchmark.stage2_diagnostics import attribute_sdi
        from scripts.evaluate import edit_counts
        features=[{'char_start':0,'char_end':1},{'char_start':1,'char_end':2}]
        for text in ('甲乙','甲丙','丙甲乙丁','甲',''):
            rows=attribute_sdi({'reference':'甲乙'},text,features)
            expected=edit_counts('甲乙',text)
            for k in ('substitutions','deletions','insertions'):
                self.assertEqual(sum(r[k] for r in rows),expected[k])

    def test_router_retention_tracks_verified_support(self):
        output,retained,_=route_wave(np.ones(16000),np.zeros(16000),[.9],[[0,1]],.5,
            'segment_router',[[.2,.3]])
        self.assertEqual(retained,[[.2,.3]])

    def test_evaluation_identity_leak_is_rejected(self):
        rows=[{'session':'a','split':'development','target_speaker':'x'},
              {'session':'b','split':'development','target_speaker':'x'},
              {'session':'c','split':'evaluation','target_speaker':'x'}]
        with self.assertRaises(ValueError):
            validate_split({'fit_sessions':['a'],'calibration_sessions':['b']},rows)

    def test_probability_metrics_perfect_and_uncertain(self):
        # The optional training dependency is absent in the minimal CPU CI environment.
        import importlib.util
        if importlib.util.find_spec('sklearn') is None:
            self.skipTest('Training dependency is optional in CPU protocol tests')
        from scripts.target_benchmark.stage2 import probability_metrics
        perfect=probability_metrics([0,1],[0,1])
        uncertain=probability_metrics([0,1],[.5,.5])
        self.assertLess(perfect['brier'],1e-10)
        self.assertAlmostEqual(uncertain['brier'],.25)
        self.assertLess(perfect['ece_10_equal_width'],1e-6)

    def test_router_rejects_nonfinite_probabilities(self):
        with self.assertRaises(ValueError):
            route_wave(np.ones(10),np.ones(10),[np.nan],[[0,.0005]],.5,'segment_mlp')

    def test_batch_groups_ignore_dictionary_order(self):
        from scripts.target_benchmark.stage2 import canonical_batches
        a={'z':{'duration':2},'b':{'duration':1},'a':{'duration':1},'y':{'duration':2}}
        b=dict(reversed(list(a.items())))
        self.assertEqual(canonical_batches(a,2),canonical_batches(b,2))
        self.assertEqual([k for k,v in canonical_batches(a,2)[0]],['a','b'])

    def test_gain_changes_vad_copy_only(self):
        from scripts.target_benchmark.stage2_vad_sensitivity import gain_wave
        original=np.array([.1,-.2],dtype=np.float32)
        adjusted,gain=gain_wave(original,'gain4')
        np.testing.assert_allclose(adjusted,[.4,-.8])
        np.testing.assert_allclose(original,[.1,-.2])
        self.assertEqual(gain,4.)

    def test_local_model_pickle_is_rejected_by_release(self):
        from scripts.target_benchmark.release import scan_tree
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'model.joblib').write_bytes(b'private')
            self.assertEqual(scan_tree(tmp)['status'],'failed')

if __name__=='__main__':unittest.main()
