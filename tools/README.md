# Helper Tools & Audits

The repository root exposes the core probabilistic composition generation pipeline (`target_corpus_gen.py`, `chord_gen.py`, `render.py`, `audio_render.py`). Supporting corpus projection, distribution extraction, overlap deduplication, and realism/parity audits live here:

## Production Pipeline Helpers (`tools/`)
- **`project_condition_corpus.py`** — Step 3 audio condition projector (reuses canonical multi-role stems and renders naturalistic / ablation FLAC mixes).
- **`curate_target_corpus.py`** — Greedy balanced subset curator for compact listening/inspection bundles.

## Distribution Extraction & Leakage Auditing (`tools/distributions/`)
- **`extract_distributions.py`** — Extracts Stage 1–3 empirical transition, bass, and extension count tables from normalized JAMS + in-repo Chordonomicon Harte CSV splits (`--seed-unison-from-power` supported).
- **`check_corpus_overlap.py`** — 3-tier artist/title/composer benchmark overlap auditor (used to certify 0 overlap on `ireal-pro` + `weimar-jazz`).
- **`dedup_chordonomicon_against_1217.py`** — Transposition-invariant 10-gram chord-progression deduplicator against all 1,217 real evaluation tracks.
- **`fingerprint_normalized.py`** — SHA-256 fingerprint utility for normalized JAMS partitions.

## Realism, Parity & Performance Audits (`tools/audit/`)
- **`audit_preflight.py`** — Mandatory 100-song pre-flight CQT, macro-structure, and symbolic proportion gate (Spec 22 / 23).
- **`verify_parity.py`** — Dual-backend golden-master parity verifier (`PCG_BACKEND=python` vs. `PCG_BACKEND=native` C++20 `pcg_native`).
- **`bench_pipeline.py`** — Steady-state throughput benchmark harness across pipeline stages.
- **`analyze_label_corpus.py` / `analyze_voicings_detailed.py` / `compute_metrics.py`** — Symbolic corpus and voicing distribution analyzers.
