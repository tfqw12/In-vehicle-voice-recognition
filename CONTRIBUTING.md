# Contributing

Run the CPU tests before submitting a change.

```bash
python -m unittest discover -s tests -p 'test_*.py'
```

Keep dataset recordings, transcripts, speaker embeddings, model weights and local prediction files in the ignored data and results directories. Use synthetic fixtures in unit tests.

Changes to sampling, speaker partitions, registration construction, normalization or threshold selection require a new benchmark version after evaluation has been inspected. Document model revisions, checkpoint hashes and numerical settings in experiment results.

Report failures with a sample ID, configuration hash, package versions and a sanitized traceback. Keep natural conversation text and enrollment recordings in local review material.
