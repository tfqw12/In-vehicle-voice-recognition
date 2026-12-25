import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('evaluate', Path(__file__).resolve().parents[1] / 'scripts/evaluate.py')
evaluate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluate)


class MetricsTest(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(evaluate.normalize('ＡSR， 测试！'), 'asr 测试')

    def test_known_edit_counts(self):
        self.assertEqual(evaluate.edit_counts('abc', 'adc')['substitutions'], 1)
        self.assertEqual(evaluate.edit_counts('abc', 'ac')['deletions'], 1)
        self.assertEqual(evaluate.edit_counts('ac', 'abc')['insertions'], 1)
        self.assertEqual(evaluate.edit_counts('', 'ab')['insertions'], 2)

    def test_micro_average(self):
        refs = {'a': {'text': '你好世界'}, 'b': {'text': '好'}}
        hyps = {'a': {'text': '你好世界'}, 'b': {'text': '坏'}}
        self.assertAlmostEqual(evaluate.score(refs, hyps)['summary']['cer']['rate'], 0.2)

    def test_english(self):
        refs = {'a': {'text': 'Hello, world!', 'language': 'en'}}
        hyps = {'a': {'text': 'hello word'}}
        self.assertEqual(evaluate.score(refs, hyps)['summary']['wer']['rate'], 0.5)

    def test_mismatched_ids(self):
        with self.assertRaises(ValueError):
            evaluate.score({'a': {'text': 'x'}}, {})

    def test_silence_insertions(self):
        refs = {'a': {'text': ''}}
        hyps = {'a': {'text': '幻觉'}}
        result = evaluate.score(refs, hyps)['summary']['cer']
        self.assertEqual(result['insertions'], 2)
        self.assertIsNone(result['rate'])


if __name__ == '__main__':
    unittest.main()
