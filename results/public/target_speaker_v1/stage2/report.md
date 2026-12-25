# Stage 2 local target-presence and routing experiments

Routing uses observable audio features and frozen probabilities. Annotations enter training labels and offline scoring.

## Corrections

The earlier Stage-1 60.86% evaluation gate CER is withdrawn. The corrected gate uses the actual union duration of predicted target-VAD intervals. See the correction note.

![Stage-2 overview](overview.svg)

## Evaluation conversation results

| Method | Internal subset | CER | S | D | I |
|---|---|---:|---:|---:|---:|
| calibrated_window | evaluation | 64.11% | 1670 | 1886 | 1788 |
| gain_target_vad | evaluation | 80.69% | 2062 | 1506 | 3158 |
| nearfield | evaluation | 48.40% | 941 | 216 | 2878 |
| oracle_activity | evaluation | 33.53% | 1769 | 707 | 319 |
| raw | evaluation | 114.24% | 1907 | 371 | 7245 |
| segment_mlp | evaluation | 79.38% | 1993 | 943 | 3681 |
| segment_router | evaluation | 70.19% | 1929 | 1526 | 2396 |
| target_vad | evaluation | 82.34% | 2057 | 2074 | 2733 |
| valid_simple_gate | evaluation | 65.03% | 1568 | 2150 | 1703 |
| wesep | evaluation | 81.54% | 2013 | 908 | 3876 |
| wesep_verify | evaluation | 64.11% | 1674 | 1882 | 1788 |
| calibrated_window | internal_eval1 | 82.53% | 795 | 1022 | 1300 |
| gain_target_vad | internal_eval1 | 88.91% | 894 | 1229 | 1235 |
| nearfield | internal_eval1 | 41.54% | 311 | 81 | 1177 |
| oracle_activity | internal_eval1 | 36.01% | 800 | 415 | 145 |
| raw | internal_eval1 | 111.99% | 915 | 226 | 3089 |
| segment_mlp | internal_eval1 | 105.27% | 989 | 395 | 2592 |
| segment_router | internal_eval1 | 89.41% | 968 | 818 | 1591 |
| target_vad | internal_eval1 | 91.87% | 867 | 1677 | 926 |
| valid_simple_gate | internal_eval1 | 84.62% | 693 | 1286 | 1217 |
| wesep | internal_eval1 | 105.88% | 991 | 390 | 2618 |
| wesep_verify | internal_eval1 | 82.53% | 799 | 1018 | 1300 |
| calibrated_window | internal_eval2 | 48.85% | 875 | 864 | 488 |
| gain_target_vad | internal_eval2 | 73.88% | 1168 | 277 | 1923 |
| nearfield | internal_eval2 | 54.09% | 630 | 135 | 1701 |
| oracle_activity | internal_eval2 | 31.48% | 969 | 292 | 174 |
| raw | internal_eval2 | 116.10% | 992 | 145 | 4156 |
| segment_mlp | internal_eval2 | 57.93% | 1004 | 548 | 1089 |
| segment_router | internal_eval2 | 54.27% | 961 | 708 | 805 |
| target_vad | internal_eval2 | 74.45% | 1190 | 397 | 1807 |
| valid_simple_gate | internal_eval2 | 48.80% | 875 | 864 | 486 |
| wesep | internal_eval2 | 61.37% | 1022 | 518 | 1258 |
| wesep_verify | internal_eval2 | 48.85% | 875 | 864 | 488 |

## Protocol and compute

Development fitting uses sessions 001/011/018 and calibration uses 002/012/013. The activity MLP has 16 hidden units. Calibration labels select thresholds. Seeds 42/43/44 assess training sensitivity. ASR uses seed 42.

The internal evaluation subsets contain four unseen identities. Each subset shares recordings within its speaker pair. Bootstrap results use session and pair clusters with five bootstrap seeds.

Segment routing uses fresh ASR. Full-window choices reuse exact cached hypotheses. CPU timing excludes cached ECAPA and WeSep extraction. GPU batch timing describes throughput.

## Remaining submission work

Expand independent identities and external acoustic conditions. Validate reference delay and channel response. Compare a second extraction model. Prepare manuscript and submission files after these studies.

GPU rental remains deferred. Local CPU training and 8 GB GPU inference cover this experiment.
