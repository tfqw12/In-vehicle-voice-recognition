"""CPU tests for feature-only cosine protection and development selection."""
import copy
import unittest
import numpy as np
from scripts.target_benchmark.protocol import load_json,intersection_seconds,mask_audio
from scripts.target_benchmark.stage4 import protected_intervals,route_intervals,selected_candidates
from scripts.target_benchmark.stage3 import conservative_intervals

class ProtectionTests(unittest.TestCase):
    def setUp(self):
        self.c=load_json('configs/target_speaker_stage4.json')
        self.v=dict(self.c['variants'][0]);self.spans=[[i/2,(i+1)/2] for i in range(8)]
        self.x=np.zeros((8,12));self.x[:,10]=1;self.x[:,6]=-20
    def test_original_matches_previous_rule(self):
        c3=load_json('configs/target_speaker_stage3.json')
        self.assertEqual(route_intervals([[0,4]],self.spans,self.x,self.v,self.c),
            conservative_intervals([[0,4]],self.spans,np.zeros(8),self.x,.3,c3))
    def test_no_anchor_means_no_exemption(self):
        for mode in ('anchor','short','low_energy','short_energy'):
            self.v['protection']=mode
            self.assertEqual(protected_intervals(self.spans,self.x,self.v,self.c),[])
    def test_anchor_expands_bounded_context(self):
        self.x[2,1]=.4;self.v.update(protection='anchor',expansion_seconds=.5)
        self.assertEqual(protected_intervals(self.spans,self.x,self.v,self.c),[[.5,2.]])
    def test_short_island_requires_nearby_anchor(self):
        self.x[2,1]=.4;self.x[[3,7],4]=1;self.v['protection']='short'
        self.assertEqual(protected_intervals(self.spans,self.x,self.v,self.c),[[1.5,2.]])
    def test_long_active_island_is_unprotected(self):
        self.x[2,1]=.4;self.x[:,4]=1;self.v['protection']='short'
        self.assertEqual(protected_intervals(self.spans,self.x,self.v,self.c),[])
    def test_low_energy_requires_activity_and_anchor(self):
        self.x[2,1]=.4;self.x[3:5,6]=-30;self.x[3,4]=1;self.v['protection']='low_energy'
        self.assertEqual(protected_intervals(self.spans,self.x,self.v,self.c),[[1.5,2.]])
    def test_raw_anchor_requires_embedding(self):
        self.x[2,0]=.4;self.v['protection']='anchor'
        self.assertEqual(protected_intervals(self.spans,self.x,self.v,self.c),[])
        self.x[2,9]=1
        self.assertTrue(protected_intervals(self.spans,self.x,self.v,self.c))
    def test_nonfinite_feature_rejected(self):
        self.x[0,0]=np.nan
        with self.assertRaises(ValueError):protected_intervals(self.spans,self.x,self.v,self.c)
    def test_every_variant_preserves_parent_or_zeros(self):
        rng=np.random.default_rng(42);parent_intervals=[[.2,1.8],[2.2,3.9]]
        for v in self.c['variants']:
            x=self.x.copy();x[:,0:2]=rng.uniform(0,.4,(8,2));x[:,4]=rng.uniform(size=8)
            retained=route_intervals(parent_intervals,self.spans,x,v,self.c)
            parent=mask_audio(rng.normal(size=64000).astype(np.float32),parent_intervals)
            out=mask_audio(parent,retained)
            self.assertTrue(np.all((out==parent)|(out==0)))
            for a,b in retained:self.assertAlmostEqual(intersection_seconds(parent_intervals,a,b),b-a)
    def test_zero_parent_remains_zero(self):
        for v in self.c['variants']:self.assertEqual(route_intervals([],self.spans,self.x,v,self.c),[])
    def test_selection_respects_deletion_constraints(self):
        c=copy.deepcopy(self.c);c['variants']=c['variants'][:3];rows=[]
        for i,v in enumerate(c['variants']):
            for kind in ('conversation','target_absent','synthetic_silence'):
                rows.append({'method':v['name'],'kind':kind,'cer':.6-i*.01,'deletions':10+i,
                    'short_deletions':3,'low_energy_deletions':2,'empty_ref_nonempty_output_rate':.4})
        out=selected_candidates(rows,c)
        self.assertEqual(out['primary'],'cosine_original');self.assertEqual(out['efficacy_secondary'],'run_15')
    def test_annotation_columns_do_not_enter_router(self):
        import inspect
        source=inspect.getsource(route_intervals)+inspect.getsource(protected_intervals)
        for name in ('reference','nearfield','window_label','occupancy','registered_speaker'):
            self.assertNotIn(name,source)


class SoftProtectionTests(unittest.TestCase):
    def setUp(self):
        from scripts.target_benchmark.stage4_soft import soft_wave
        self.route=soft_wave;self.c=load_json('configs/target_speaker_stage4_soft.json')
        self.parent=np.ones(32000,np.float32);self.hard=self.parent.copy();self.hard[:24000]=0
        self.spans=[[0,.5],[.5,1],[1,1.5],[1.5,2]]
        self.x=np.zeros((4,12));self.x[:,10]=1
    def test_uniform_preserves_kept_samples(self):
        v={'mode':'uniform','gain':.1};out=self.route(self.parent,self.hard,self.spans,self.x,v,self.c)
        self.assertTrue(np.all(out[:24000]==np.float32(.1)))
        self.assertTrue(np.array_equal(out[24000:],self.parent[24000:]))
    def test_uncertainty_is_feature_conditioned(self):
        self.x[1,1]=.15;v={'mode':'uncertain','gain':.3}
        out=self.route(self.parent,self.hard,self.spans,self.x,v,self.c)
        self.assertTrue(np.all(out[:8000]==0));self.assertTrue(np.all(out[8000:16000]==np.float32(.3)))
    def test_short_island_gain(self):
        self.x[1,4]=1;v={'mode':'short','gain':.3}
        out=self.route(self.parent,self.hard,self.spans,self.x,v,self.c)
        self.assertTrue(np.all(out[8000:16000]==np.float32(.3)));self.assertTrue(np.all(out[:8000]==0))
    def test_zero_parent_remains_zero(self):
        zero=np.zeros_like(self.parent)
        self.assertTrue(np.array_equal(self.route(zero,zero,self.spans,self.x,{'mode':'uniform','gain':.3},self.c),zero))
    def test_gain_budget(self):
        for gain in (-.1,1.1):
            with self.assertRaises(ValueError):self.route(self.parent,self.hard,self.spans,self.x,{'mode':'uniform','gain':gain},self.c)
    def test_attenuation_never_amplifies(self):
        for mode in ('uniform','uncertain','short'):
            out=self.route(self.parent,self.hard,self.spans,self.x,{'mode':mode,'gain':.3},self.c)
            self.assertTrue(np.all(np.abs(out)<=np.abs(self.parent)))


class RescueSelectionTests(unittest.TestCase):
    def setUp(self):
        from scripts.target_benchmark.stage4_soft_rescue import choose_rescue
        self.choose=choose_rescue;self.rows=[]
        for name,cer,d,short,low,absent in [('hard_025',.65,100,15,20,2/12),('soft',.651,90,14,19,3/12)]:
            for kind in ('conversation','target_absent','synthetic_silence'):
                self.rows.append({'method':name,'kind':kind,'cer':cer,'deletions':d,'short_deletions':short,
                    'low_energy_deletions':low,'empty_ref_nonempty_output_rate':0 if kind=='synthetic_silence' else absent})
    def test_single_additional_absent_window_fails_small_control(self):
        self.assertIsNone(self.choose(self.rows))
    def test_deletion_rescue_admitted_when_absent_control_preserved(self):
        for r in self.rows:
            if r['method']=='soft' and r['kind']=='target_absent':r['empty_ref_nonempty_output_rate']=2/12
        self.assertEqual(self.choose(self.rows),'soft')
    def test_cer_allowance_is_enforced(self):
        for r in self.rows:
            if r['method']=='soft':r['cer']=.66;r['empty_ref_nonempty_output_rate']=0
        self.assertIsNone(self.choose(self.rows))

if __name__=='__main__':unittest.main()
