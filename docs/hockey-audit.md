# Hockey Fights — local audit, 2026-12-10

The public source archive contained 1000 videos. SHA-256 deduplication retained 997 unique videos. The complete audit decoded each retained video without errors.

| Measure | Observed value |
|---|---:|
| Unique videos | 997 |
| Violence label 1 | 500 |
| Nonviolence label 0 | 497 |
| Train videos | 691 |
| Validation videos | 145 |
| Test videos | 161 |

The local manifest is `data/hockey-manifest.csv`; audit evidence is `data/hockey-audit.json`; figures and the generated report are in `data/reports/hockey/`. These files and all footage remain excluded from Git.

Partitions were generated deterministically with seed 42 at exact-content-hash group level. Source match identifiers were not supplied by the archive; near-duplicate scenes and shared matches may still cross partitions. Therefore these partitions support an initial experiment, not a claim of match-independent generalization. The labels are video-level and do not establish temporal incident ground truth.

No training or detection performance is reported in this audit.
