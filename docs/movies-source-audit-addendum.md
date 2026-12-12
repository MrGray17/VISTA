# Movies Fight source admission addendum — 2026-12-12

This amendment is recorded after source inspection and **before any Movies model
predictions**. It changes source admission counts only. Frozen checkpoints,
preprocessing, thresholds, overlap screening and statistical reporting remain
as specified in [the external protocol](external-evaluation-protocol.md).
The initial frozen-selection file and the earlier SCFD evaluation are preserved.

The nominal Movies benchmark is described as 200 clips, 100 per class. The exact
Kaggle version 1 archive actually downloaded contains **201 videos: 100 AVI files
in `Peliculas/fights` and 101 MPG files in `Peliculas/noFights`**. Its size is
465,677,291 bytes and its SHA-256 is
`d95ed70c19dfcf0e1b94256ad1ab164156f3a5bca6abd7e5133678328185b5fa`.
The initial runner correctly stopped at the raw-count mismatch before inference.
This archive is now admitted only with that exact fingerprint and the observed
100/101 raw class counts. No file is arbitrarily removed to match a paper's count.

Full sequential source decoding found 201 nonempty videos, with reported and
decoded frame counts agreeing for every file. Nonfight files `73.mpg`/`93.mpg`
are exact copies, as are `74.mpg`/`94.mpg`; normal exact-deduplication rules apply.
Further exact/perceptual exclusions follow the unchanged predeclared rules.
Every extracted movie video must match its corresponding ZIP member's content
hash before decoding or inference; the complete archive CRC is also checked.

An append-only source-admission record must include this addendum's hash, the
original frozen-selection hash, archive hash, observed counts and a UTC timestamp.
Movies reports must reference that record. A changed archive or altered extracted
file fails validation. A missing admission record cannot be added retrospectively
after metrics have already been produced.

The mirror's licence is marked Unknown and its file-level inventory differs from
the nominal benchmark. Its numbers must therefore be described as results on the
audited mirror cohort, not an exact reproduction of published 200-clip protocols.
Container and source confounding is substantial: the fight class is AVI movie
footage while the nonfight class is MPG footage from another source domain.
Even high classification scores do not establish CCTV generalization. Residual
scene and pretraining overlap remain unproven, as in the base protocol.
