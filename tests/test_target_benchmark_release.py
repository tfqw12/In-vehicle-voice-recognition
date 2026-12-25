"""Release privacy and package-integrity tests using synthetic fixtures."""
from pathlib import Path
import tempfile
import unittest
from scripts.target_benchmark.protocol import dump_json
from scripts.target_benchmark.release import scan_tree,private_json_keys
from scripts.target_benchmark.prepare import make_enrollment
import numpy as np
import soundfile as sf


class TargetReleaseTest(unittest.TestCase):
    def test_clean_source_passes(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'README.md').write_text('Synthetic benchmark',encoding='utf8')
            self.assertEqual(scan_tree(folder)['status'],'passed')

    def test_waveform_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'recording.wav').write_bytes(b'fixture')
            self.assertEqual(scan_tree(folder)['status'],'failed')

    def test_machine_path_excluded(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'README.md').write_text('/ho'+'me/example/private',encoding='utf8')
            self.assertTrue(any(x['reason']=='machine-specific absolute path' for x in scan_tree(folder)['issues']))

    def test_remote_url_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'README.md').write_text('https://example.org/research',encoding='utf8')
            self.assertEqual(scan_tree(folder)['status'],'passed')

    def test_synthetic_secret_detected(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder)/'settings.txt').write_text('hf_'+'x'*32,encoding='utf8')
            self.assertEqual(scan_tree(folder)['status'],'failed')

    def test_public_prediction_field_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'results/public/fixture.json'
            dump_json(path,{'prediction':'synthetic'})
            self.assertEqual(scan_tree(folder)['status'],'failed')

    def test_public_metric_fields_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'results/public/fixture.json'
            dump_json(path,{'reference_units':10,'prediction_characters':3})
            self.assertEqual(scan_tree(folder)['status'],'passed')

    def test_nested_private_fields(self):
        self.assertEqual(private_json_keys({'rows':[{'embedding':[1,2]}]}),{'embedding'})

    def test_enrollment_integer_sample_budget(self):
        # Durations chosen to expose floating-point residuals after concatenation.
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'near.wav';output=root/'enroll.wav'
            sf.write(source,np.ones(200000,np.float32)*.01,16000,subtype='FLOAT')
            rows=[{'speaker':'p','start':i*1.51,'end':i*1.51+.73,'text':'synthetic'} for i in range(9)]
            # make_enrollment reports root-relative paths, patch only this formatter.
            from unittest.mock import patch
            with patch('scripts.target_benchmark.prepare.relative',side_effect=lambda p:Path(p).name):
                result=make_enrollment(rows,'p',source,15.,6.,output)
            self.assertEqual(len(sf.read(output)[0]),96000)
            self.assertTrue(all(b>a for a,b in result['source_spans']))
            self.assertAlmostEqual(sum(b-a for a,b in result['source_spans']),6.)


if __name__=='__main__':unittest.main()
