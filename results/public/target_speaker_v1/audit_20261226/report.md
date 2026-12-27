# Internal absence and allocator audit

The frozen evaluation outputs were audited on 2026-12-26. No thresholds were changed.

| Method | Nonempty / 48 | Output characters | Characters / clip | Descriptive Wilson 95% |
| --- | --- | --- | --- | --- |
| Hard 0.20 | 20/48 | 91 | 1.90 | 28.8–55.7% |
| Hard 0.25 | 18/48 | 61 | 1.27 | 25.2–51.6% |
| Fallback | 18/48 | 61 | 1.27 | 25.2–51.6% |
| Sensitive | 18/48 | 63 | 1.31 | 25.2–51.6% |
| Union | 18/48 | 63 | 1.31 | 25.2–51.6% |

Wilson intervals treat clips as independent. Clips share sessions and speakers. Intervals are descriptive and optimistic under clustering.

## Paired and waveform checks

Local verification status is skipped.

## Memory interpretation

Historical whole-request allocator peaks with both models resident. Allocated and reserved maxima may occur at different instants. Windows sampled usage and CUDA peaks have distinct scopes.
Each displayed maximum is recomputed from 12 individual records. Record-level minima and medians are released alongside maxima. Model residency, shared extraction and uncached feature computation contribute to all methods. The separate 24-request phase diagnostic retains the maximum counter from every phase within each full request.

| Method | Requests | Allocated min / median / max (GiB) | Reserved max (GiB) | Peak phase counts |
| --- | ---: | --- | ---: | --- |
| cosine_original | 6 | 3.17 / 3.52 / 4.61 | 6.85 | extraction=6 |
| hard_025 | 6 | 3.17 / 3.52 / 6.66 | 6.85 | extraction=5; raw_features=1 |
| raw_all_03 | 6 | 3.17 / 4.06 / 6.66 | 6.85 | extraction=5; fallback_embedding=1 |
| vad15_all_30 | 6 | 3.17 / 3.52 / 4.61 | 6.86 | extraction=6 |
