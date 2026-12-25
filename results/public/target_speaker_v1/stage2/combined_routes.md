# Exploratory combinations of observable guards

These post-hoc diagnostic combinations reuse frozen models and hypotheses. The zero guard detects an exactly zero waveform. The window guard reuses the previously frozen classifier.

| Method | Conversation CER | Target-absent nonempty | Silence nonempty |
|---|---:|---:|---:|
| router_with_zero_guard | 70.19% | 83.33% | 0.00% |
| router_with_window_gate | 70.19% | 79.17% | 0.00% |
| router_with_both_guards | 70.19% | 68.75% | 0.00% |
