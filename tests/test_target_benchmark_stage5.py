"""Unit tests for annotation-free local identity rescue and dev-only selection."""
import copy
import unittest
import numpy as np
from scripts.target_benchmark.stage5 import split_islands,crop_span,eligible_islands,rescue_wave,choose
from scripts.target_benchmark.protocol import ROOT,load_json


class IslandRescueTests(unittest.TestCase):
    def setUp(self):
        self.c=load_json(ROOT/'configs/target_speaker_stage5.json')
        self.v=next(v for v in self.c['variants'] if v['name']=='local_short_03')
        self.island=dict(start=.2,end=.8,island_seconds=.6,extracted_cosine=.35,raw_cosine=.15,
            extracted_available=True,raw_available=True,dbfs=-30.)

    def test_split_conserves_support(self):
        s=split_islands([[.2,7.2]],3)
        self.assertEqual(len(s),3)
        self.assertAlmostEqual(sum(b-a for a,b,_ in s),7)
        self.assertTrue(all(abs(whole-7)<1e-8 for _,_,whole in s))
        self.assertTrue(all(b-a<=3 for a,b,_ in s))

    def test_long_island_stays_long_after_split(self):
        island=dict(self.island,island_seconds=5.)
        self.assertEqual(eligible_islands([island],self.v,self.c),[])

    def test_invalid_split(self):
        for vad,limit in [([[1,0]],3),([[-1,2]],3),([[0,1]],0)]:
            with self.assertRaises(ValueError):split_islands(vad,limit)

    def test_crop_at_start(self):
        lo,hi=crop_span(0,.15,2,.4)
        self.assertEqual(lo,0);self.assertAlmostEqual(hi,.4)

    def test_crop_at_end(self):
        lo,hi=crop_span(1.9,2,2,.4)
        self.assertAlmostEqual(lo,1.6);self.assertEqual(hi,2)

    def test_crop_short_recording(self):
        self.assertEqual(crop_span(0,.15,.15,.4),(0,.15))

    def test_identity_conjunction(self):
        self.assertEqual(eligible_islands([self.island],self.v,self.c),[[.2,.8]])
        for k,v in [('raw_cosine',.09),('extracted_cosine',.29),('raw_available',False),('extracted_available',False)]:
            self.assertEqual(eligible_islands([dict(self.island,**{k:v})],self.v,self.c),[])

    def test_stronger_identity_cut(self):
        v=dict(self.v,threshold=.4)
        self.assertEqual(eligible_islands([self.island],v,self.c),[])

    def test_only_restores_rejected_samples(self):
        p=np.linspace(.1,.9,100,dtype='float32');h=p.copy();h[30:70]=0
        out=rescue_wave(p,h,p,[self.island],self.v,self.c,100)
        np.testing.assert_array_equal(out,p)
        np.testing.assert_array_equal(out[h!=0],h[h!=0])

    def test_parent_zero_preserved_in_local_mode(self):
        p=np.ones(100,dtype='float32');p[30:50]=0;h=np.zeros_like(p)
        out=rescue_wave(p,h,np.ones_like(p),[self.island],self.v,self.c,100)
        self.assertTrue(np.all(out[30:50]==0));self.assertTrue(np.all(out[:20]==0))

    def test_upstream_can_restore_parent_zero(self):
        p=np.zeros(100,dtype='float32');e=np.full_like(p,.3)
        out=rescue_wave(p,p,e,[self.island],dict(self.v,source='extracted'),self.c,100)
        np.testing.assert_array_equal(out[20:80],e[20:80]);self.assertTrue(np.all(out[:20]==0))

    def test_absent_and_silence_evidence_restores_nothing(self):
        p=np.zeros(100,dtype='float32')
        for islands in ([],[dict(self.island,raw_available=False,extracted_available=False)]):
            np.testing.assert_array_equal(rescue_wave(p,p,p,islands,self.v,self.c,100),p)

    def test_no_output_gain_changes(self):
        rng=np.random.default_rng(3);e=rng.normal(size=100).astype('float32')*.03
        p=e.copy();h=p.copy();h[15:90]=0
        out=rescue_wave(p,h,e,[self.island],dict(self.v,source='extracted'),self.c,100)
        self.assertTrue(np.all((out==h)|(out==e)))

    def test_low_energy_requires_anchor(self):
        v=dict(self.v,scope='weak');long=dict(self.island,island_seconds=2,dbfs=-40)
        self.assertEqual(eligible_islands([long],v,self.c),[])
        anchor=dict(self.island,start=.8,end=1.4,extracted_cosine=.5,dbfs=-20)
        self.assertIn([.2,1.4],eligible_islands([long,anchor],v,self.c))

    def rows(self):
        out=[]
        for v in self.c['variants']:
            for kind in ('conversation','target_absent','synthetic_silence'):
                out.append(dict(method=v['name'],kind=kind,cer=.65,deletions=100,short_deletions=10,low_energy_deletions=20,
                    empty_ref_nonempty_output_rate=.1 if kind=='target_absent' else 0))
        return out

    def test_no_qualifying_candidate_falls_back(self):
        self.assertIsNone(choose(self.rows(),self.c)['rescue'])

    def test_qualified_rescue_selected(self):
        rows=self.rows()
        r=next(r for r in rows if r['method']=='local_short_03' and r['kind']=='conversation')
        r.update(deletions=99,short_deletions=9)
        self.assertEqual(choose(rows,self.c)['rescue'],'local_short_03')

    def test_absent_regression_rejects_rescue(self):
        rows=self.rows()
        for r in rows:
            if r['method']=='local_short_03':
                if r['kind']=='conversation':r.update(deletions=90,short_deletions=8)
                if r['kind']=='target_absent':r['empty_ref_nonempty_output_rate']=.2
        self.assertIsNone(choose(rows,self.c)['rescue'])

    def test_input_shapes_checked(self):
        with self.assertRaises(ValueError):rescue_wave(np.zeros(3),np.zeros(4),np.zeros(3),[],self.v,self.c)




class BoundedRepairTests(unittest.TestCase):
    def setUp(self):
        from scripts.target_benchmark.stage5_bounded import restore_intervals
        self.restore=restore_intervals
        self.c=load_json(ROOT/'configs/target_speaker_stage5_bounded.json')
        self.v=dict(name='test',scope='all',source='parent',threshold=.2,limit='edge',limit_seconds=.1)
        self.islands=[dict(start=.2,end=.8,island_seconds=.6,raw_cosine=.2,extracted_cosine=.25,
            raw_available=True,extracted_available=True,dbfs=-25.)]

    def test_edge_support_is_bounded(self):
        r=self.restore(self.islands,[[.4,.6]],self.v,self.c,1.)
        np.testing.assert_allclose(r,[[.3,.7]])

    def test_edge_stays_in_island(self):
        r=self.restore(self.islands,[[.25,.75]],self.v,self.c,1.)
        np.testing.assert_allclose(r,[[.2,.8]])

    def test_no_edges_without_kept_support(self):
        self.assertEqual(self.restore(self.islands,[],self.v,self.c,1.),[])

    def test_small_gap_filled(self):
        v=dict(self.v,limit='gap',limit_seconds=.25)
        np.testing.assert_allclose(self.restore(self.islands,[[.2,.4],[.6,.8]],v,self.c,1.),[[.4,.6]])

    def test_large_gap_rejected(self):
        v=dict(self.v,limit='gap',limit_seconds=.1)
        self.assertEqual(self.restore(self.islands,[[.2,.4],[.6,.8]],v,self.c,1.),[])

    def test_gap_requires_same_island(self):
        v=dict(self.v,limit='gap',limit_seconds=.5)
        islands=[dict(self.islands[0],end=.4),dict(self.islands[0],start=.6)]
        self.assertEqual(self.restore(islands,[[.2,.4],[.6,.8]],v,self.c,1.),[])

    def test_bounded_wave_exact_gain(self):
        from scripts.target_benchmark.stage5_bounded import bounded_wave
        parent=np.full(100,.3,dtype='float32');hard=np.zeros_like(parent);hard[40:60]=.3
        r=bounded_wave(parent,hard,parent,self.islands,[[.4,.6]],self.v,self.c,100)
        np.testing.assert_array_equal(r[30:70],parent[30:70])
        self.assertTrue(np.all(r[:30]==0));self.assertTrue(np.all(r[70:]==0))



class RawFallbackTests(unittest.TestCase):
    def setUp(self):
        from scripts.target_benchmark.stage5_raw import raw_intervals,raw_wave
        self.intervals=raw_intervals;self.wave=raw_wave
        self.c=load_json(ROOT/'configs/target_speaker_stage5_raw.json')
        self.v=next(v for v in self.c['variants'] if v['name']=='raw_missing_short_02')
        self.s=dict(start=.2,end=.8,island_seconds=.6,raw_cosine=.25,raw_available=True,extracted_vad_fraction=0.)

    def test_missing_only_rejects_extracted_speech(self):
        self.assertEqual(self.intervals([dict(self.s,extracted_vad_fraction=.2)],self.v,self.c),[])
        self.assertEqual(self.intervals([self.s],self.v,self.c),[[.2,.8]])

    def test_raw_identity_required(self):
        for patch in [dict(raw_cosine=.19),dict(raw_available=False),dict(island_seconds=2.)]:
            self.assertEqual(self.intervals([dict(self.s,**patch)],self.v,self.c),[])

    def test_raw_peak_match_preserves_kept_samples(self):
        raw=np.full(100,.03,dtype='float32');ew=np.full(100,.9,dtype='float32');hard=np.zeros_like(raw);hard[40:60]=.5
        out,gain=self.wave(raw,hard,ew,[self.s],self.v,self.c,100)
        np.testing.assert_array_equal(out[40:60],hard[40:60]);self.assertAlmostEqual(gain,30,places=4)
        np.testing.assert_allclose(out[20:40],.9,atol=1e-6);self.assertTrue(np.all(out[:20]==0))

    def test_all_zero_extraction_allows_raw_rescue(self):
        raw=np.full(100,.03,dtype='float32');hard=np.zeros_like(raw)
        out,gain=self.wave(raw,hard,hard,[self.s],self.v,self.c,100)
        np.testing.assert_allclose(out[20:80],.9,atol=1e-6)

    def test_zero_raw_has_finite_zero_output(self):
        raw=np.zeros(100,dtype='float32')
        out,gain=self.wave(raw,raw,raw,[self.s],self.v,self.c,100)
        self.assertEqual(gain,0);self.assertTrue(np.all(out==0))

    def test_native_relative_amplitude_preserved(self):
        raw=np.linspace(.001,.03,100,dtype='float32');hard=np.zeros_like(raw);ew=np.full_like(raw,.9)
        out,gain=self.wave(raw,hard,ew,[self.s],self.v,self.c,100)
        np.testing.assert_array_equal(out[20:80],(raw*gain)[20:80])

    def test_nonfinite_audio_rejected(self):
        x=np.zeros(100,dtype='float32');x[30]=np.nan
        with self.assertRaises(ValueError):self.wave(x,np.zeros_like(x),np.zeros_like(x),[self.s],self.v,self.c,100)



class LowVadSelectionTests(unittest.TestCase):
    def setUp(self):
        from scripts.target_benchmark.stage5_low_vad import stricter_choice,low_vad_wave
        self.choose=stricter_choice;self.wave=low_vad_wave
        self.c=load_json(ROOT/'configs/target_speaker_stage5_low_vad.json')

    def rows(self):
        out=[]
        for v in self.c['variants']:
            for kind in ('conversation','target_absent','synthetic_silence'):
                out.append(dict(method=v['name'],kind=kind,cer=.65,deletions=100,short_deletions=10,low_energy_deletions=20,
                    short_sd=12,low_energy_sd=25,short_restored_samples=0,low_energy_restored_samples=0,
                    empty_ref_nonempty_output_rate=.1 if kind=='target_absent' else 0))
        return out

    def test_deletion_to_substitution_shift_rejected(self):
        rows=self.rows();r=next(r for r in rows if r['method']=='vad25_all_30' and r['kind']=='conversation')
        r.update(deletions=99,low_energy_deletions=19,low_energy_restored_samples=300)
        self.assertIsNone(self.choose(rows,self.c)['rescue'])

    def test_acoustic_recovery_required(self):
        rows=self.rows();r=next(r for r in rows if r['method']=='vad25_all_30' and r['kind']=='conversation')
        r.update(deletions=99,low_energy_deletions=19,low_energy_sd=24)
        self.assertIsNone(self.choose(rows,self.c)['rescue'])

    def test_full_constraints_select_candidate(self):
        rows=self.rows();r=next(r for r in rows if r['method']=='vad25_all_30' and r['kind']=='conversation')
        r.update(deletions=99,low_energy_deletions=19,low_energy_sd=24,low_energy_restored_samples=300)
        self.assertEqual(self.choose(rows,self.c)['rescue'],'vad25_all_30')

    def test_vad_proposal_families_remain_separate(self):
        v=next(v for v in self.c['variants'] if v['name']=='vad25_all_30')
        raw=np.ones(100,dtype='float32')*.03;hard=np.zeros_like(raw);ew=np.ones_like(raw)*.9
        island=dict(start=.2,end=.8,island_seconds=.6,raw_cosine=.4,raw_available=True,extracted_vad_fraction=0.,vad_threshold=.15)
        out,_=self.wave(raw,hard,ew,[island],v,self.c,100)
        self.assertTrue(np.all(out==0))



class Stage5ReleaseTests(unittest.TestCase):
    def test_new_assets_in_release_whitelist(self):
        from scripts.target_benchmark.release import source_paths
        config=load_json(ROOT/'configs/target_speaker_v1.json')
        names={p.as_posix() for p in source_paths(config)}
        for path in ('configs/target_speaker_stage5.json','configs/target_speaker_stage5_bounded.json',
            'configs/target_speaker_stage5_raw.json','configs/target_speaker_stage5_low_vad.json',
            'docs/STAGE5_PROTOCOL.md','docs/JOURNAL_AUTHOR_GUIDES.md','scripts/run_target_stage5.sh',
            'scripts/target_benchmark/stage5_recovery_audit.py','tests/test_target_benchmark_stage5.py'):
            self.assertIn(path,names)

    def test_four_configs_keep_original_deployment_values(self):
        for path in ('configs/target_speaker_stage5.json','configs/target_speaker_stage5_bounded.json',
            'configs/target_speaker_stage5_raw.json','configs/target_speaker_stage5_low_vad.json'):
            c=load_json(ROOT/path)
            self.assertEqual(c['calibration_sessions'],['002','012','013'])
            self.assertEqual(c['base_config'],'configs/target_speaker_v1.json')
            self.assertEqual([v['name'] for v in c['variants'][:2]],['cosine_original','hard_025'])

if __name__=='__main__':unittest.main()
