# Stage-1 time-extension ablation

{
  "scope": "same-session conversation windows, target_vad mask with symmetric boundary expansion",
  "extensions_ms": [
    0,
    100,
    200,
    300
  ],
  "rows": 1152,
  "fresh_gpu_inference_rows": 0,
  "zero_ms_source": "cached target_vad predictions",
  "summary": [
    {
      "eval_subset": "development",
      "extension_ms": 0,
      "n": 96,
      "reference_units": 4635,
      "errors": 3918,
      "substitutions": 1125,
      "deletions": 1868,
      "insertions": 925,
      "cer": 0.8453074433656957,
      "mean_retained_fraction": 0.334348418555239
    },
    {
      "eval_subset": "development",
      "extension_ms": 100,
      "n": 96,
      "reference_units": 4635,
      "errors": 3978,
      "substitutions": 1189,
      "deletions": 1758,
      "insertions": 1031,
      "cer": 0.858252427184466,
      "mean_retained_fraction": 0.37744008592322587
    },
    {
      "eval_subset": "development",
      "extension_ms": 200,
      "n": 96,
      "reference_units": 4635,
      "errors": 4004,
      "substitutions": 1204,
      "deletions": 1669,
      "insertions": 1131,
      "cer": 0.8638619201725998,
      "mean_retained_fraction": 0.4140746488188407
    },
    {
      "eval_subset": "development",
      "extension_ms": 300,
      "n": 96,
      "reference_units": 4635,
      "errors": 4051,
      "substitutions": 1225,
      "deletions": 1596,
      "insertions": 1230,
      "cer": 0.8740021574973031,
      "mean_retained_fraction": 0.4440088143084238
    },
    {
      "eval_subset": "eval1",
      "extension_ms": 0,
      "n": 96,
      "reference_units": 3777,
      "errors": 3470,
      "substitutions": 867,
      "deletions": 1677,
      "insertions": 926,
      "cer": 0.9187185597034684,
      "mean_retained_fraction": 0.26522840719498525
    },
    {
      "eval_subset": "eval1",
      "extension_ms": 100,
      "n": 96,
      "reference_units": 3777,
      "errors": 3453,
      "substitutions": 800,
      "deletions": 1599,
      "insertions": 1054,
      "cer": 0.9142176330420969,
      "mean_retained_fraction": 0.3042653891848415
    },
    {
      "eval_subset": "eval1",
      "extension_ms": 200,
      "n": 96,
      "reference_units": 3777,
      "errors": 3491,
      "substitutions": 844,
      "deletions": 1518,
      "insertions": 1129,
      "cer": 0.9242785279322213,
      "mean_retained_fraction": 0.33904541899129786
    },
    {
      "eval_subset": "eval1",
      "extension_ms": 300,
      "n": 96,
      "reference_units": 3777,
      "errors": 3525,
      "substitutions": 816,
      "deletions": 1486,
      "insertions": 1223,
      "cer": 0.9332803812549643,
      "mean_retained_fraction": 0.36808269016522993
    },
    {
      "eval_subset": "eval2",
      "extension_ms": 0,
      "n": 96,
      "reference_units": 4559,
      "errors": 3394,
      "substitutions": 1190,
      "deletions": 397,
      "insertions": 1807,
      "cer": 0.7444615047159465,
      "mean_retained_fraction": 0.5430359439773443
    },
    {
      "eval_subset": "eval2",
      "extension_ms": 100,
      "n": 96,
      "reference_units": 4559,
      "errors": 3518,
      "substitutions": 1202,
      "deletions": 332,
      "insertions": 1984,
      "cer": 0.7716604518534766,
      "mean_retained_fraction": 0.5984279591780576
    },
    {
      "eval_subset": "eval2",
      "extension_ms": 200,
      "n": 96,
      "reference_units": 4559,
      "errors": 3631,
      "substitutions": 1183,
      "deletions": 272,
      "insertions": 2176,
      "cer": 0.7964465891642905,
      "mean_retained_fraction": 0.6441582119543715
    },
    {
      "eval_subset": "eval2",
      "extension_ms": 300,
      "n": 96,
      "reference_units": 4559,
      "errors": 3753,
      "substitutions": 1166,
      "deletions": 254,
      "insertions": 2333,
      "cer": 0.823206843606054,
      "mean_retained_fraction": 0.6810266863381859
    }
  ],
  "known_limitations": [
    "Expansion is applied to the target-VAD retained mask before ASR. It may admit neighboring competitor speech near annotation boundaries.",
    "This ablation covers same-session conversation windows. Registration stress conditions remain in the existing benchmark."
  ]
}
