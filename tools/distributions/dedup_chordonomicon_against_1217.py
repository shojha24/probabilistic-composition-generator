#!/usr/bin/env python3
"""Transposition-invariant chord-progression deduplicator: Chordonomicon vs. 1,217 Benchmark.

Because chordonomicon_v2.csv stores Spotify IDs rather than plain-text artist/title
strings, this script fingerprints all 1,217 real benchmark songs by their collapsed,
transposition-invariant interval+triad chord progressions:
    step_i = ((root_i - root_{i-1}) % 12, triad_i)
and flags any Chordonomicon song that shares >= 2 distinct non-trivial 8-grams (or any
10-gram with >= 4 distinct chords) with any song in the 1,217 benchmark.

This catches both exact matches and transposed (capo / key-shifted) covers/charts of
Billboard, Isophonics, USPop2002, and RWC-Pop songs while avoiding false positives on
generic 4-chord pop loops (I-V-vi-IV).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.distributions.extract_distributions import parse_harte, resolve_chordonomicon_csv_paths

DEFAULT_REFS_DIR = (
    REPO_ROOT.parent
    / "ChordFormer-Artificial-Dataset-Benchmarking"
    / "chord_data_1217"
    / "references_v2"
)
DEFAULT_CHORDONOMICON_CSVS = sorted(
    str(p) for p in (REPO_ROOT / "data").glob("chordonomicon_v2_pop_rock_harte_part*.csv")
) or [str(REPO_ROOT / "data" / "chordonomicon_v2_pop_rock_harte.csv")]
DEFAULT_OUT_JSON = REPO_ROOT / "distributions" / "chordonomicon_1217_overlap_audit.json"
DEFAULT_EXCLUDE_OUT = REPO_ROOT / "distributions" / "chordonomicon_1217_exclude_ids.txt"


def _collapse_harte_tokens(tokens: list[str]) -> list[tuple[int, str]]:
    """Parse Harte tokens into collapsed (root_pc, triad) sequence, skipping N/section tags."""
    seq: list[tuple[int, str]] = []
    for tok in tokens:
        if not tok or tok.startswith("<") or tok in ("N", "X"):
            continue
        pc = parse_harte(tok, 0)
        if pc is None:
            continue
        item = (pc.root_interval, pc.triad)
        if not seq or seq[-1] != item:
            seq.append(item)
    return seq


def _delta_sequence(seq: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Convert absolute (root_pc, triad) sequence to transposition-invariant ((delta_root)%12, triad)."""
    if len(seq) < 2:
        return []
    out: list[tuple[int, str]] = []
    prev_r = seq[0][0]
    for r, tr in seq[1:]:
        out.append(((r - prev_r) % 12, tr))
        prev_r = r
    return out


def _is_nontrivial_ngram(gram: tuple[tuple[int, str], ...], min_unique_steps: int = 4) -> bool:
    """Reject degenerate 2-chord or pure 4-chord-loop n-grams (e.g. I-V-vi-IV repeated twice)."""
    if len(set(gram)) < min_unique_steps:
        return False
    # Reject exact period-2 or period-4 repetition inside the n-gram
    n = len(gram)
    if n >= 8 and gram[:4] == gram[4:8]:
        return False
    return True


def build_1217_index(
    refs_dir: Path,
    *,
    ngram_len: int = 8,
) -> tuple[dict[tuple, list[int]], list[dict[str, Any]]]:
    if not refs_dir.is_dir():
        raise FileNotFoundError(f"1,217 references_v2 dir not found: {refs_dir}")

    inv_index: dict[tuple, list[int]] = defaultdict(list)
    bench_meta: list[dict[str, Any]] = []

    for idx, jp in enumerate(sorted(refs_dir.glob("*.jams"))):
        d = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
        fm = d.get("file_metadata") or {}
        tokens: list[str] = []
        corpus = "1217"
        for ann in d.get("annotations") or []:
            if ann.get("namespace") in ("chord", "chord_harte"):
                corpus = (ann.get("annotation_metadata") or {}).get("corpus") or corpus
                tokens = [str(obs.get("value") or "") for obs in (ann.get("data") or [])]
                break

        seq = _collapse_harte_tokens(tokens)
        dseq = _delta_sequence(seq)
        grams: set[tuple] = set()
        if len(dseq) >= ngram_len:
            for i in range(len(dseq) - ngram_len + 1):
                g = tuple(dseq[i : i + ngram_len])
                if _is_nontrivial_ngram(g):
                    grams.add(g)
        for g in grams:
            inv_index[g].append(idx)

        bench_meta.append({
            "bench_id": jp.stem,
            "corpus": corpus,
            "artist": str(fm.get("artist") or "").strip(),
            "title": str(fm.get("title") or "").strip(),
            "n_chords": len(seq),
            "n_grams": len(grams),
        })

    return inv_index, bench_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        nargs="+",
        default=None,
        help="Path(s) or glob to Harte-converted Chordonomicon CSVs (default: in-repo data/chordonomicon_v2_pop_rock_harte_part*.csv).",
    )
    parser.add_argument(
        "--refs-dir",
        default=str(DEFAULT_REFS_DIR),
        help="Path to 1,217 benchmark references_v2 JAMS directory.",
    )
    parser.add_argument(
        "--ngram-len",
        type=int,
        default=10,
        help="Transposition-invariant chord-transition n-gram length (default: 10).",
    )
    parser.add_argument(
        "--min-shared-ngrams",
        type=int,
        default=2,
        help="Minimum distinct non-trivial n-grams shared with a single 1,217 song to flag overlap (default: 2).",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT_JSON),
        help="Output JSON audit report path (default: distributions/chordonomicon_1217_overlap_audit.json).",
    )
    parser.add_argument(
        "--exclude-out",
        default=str(DEFAULT_EXCLUDE_OUT),
        help="Output newline-separated Chordonomicon song ID exclude list (default: distributions/chordonomicon_1217_exclude_ids.txt).",
    )
    args = parser.parse_args()

    csv_paths = [Path(p).resolve() for p in resolve_chordonomicon_csv_paths(args.csv)]
    if not csv_paths:
        raise FileNotFoundError(
            "No Chordonomicon CSV files found (expected data/chordonomicon_v2_pop_rock_harte_part*.csv)."
        )

    t0 = time.time()
    print(f"Building transposition-invariant {args.ngram_len}-gram index over 1,217 benchmark songs...", flush=True)
    inv_index, bench_meta = build_1217_index(Path(args.refs_dir), ngram_len=args.ngram_len)
    print(f"  Indexed {len(bench_meta)} benchmark songs -> {len(inv_index):,} unique non-trivial {args.ngram_len}-grams ({time.time()-t0:.1f}s)", flush=True)
    print(f"Scanning {len(csv_paths)} Chordonomicon CSV file(s): {[p.name for p in csv_paths]}", flush=True)

    # Fast cache for Harte token -> (root_pc, triad)
    tok_cache: dict[str, tuple[int, str] | None] = {}
    ngram_len = args.ngram_len
    min_shared = args.min_shared_ngrams

    scanned = 0
    flagged_ids: list[str] = []
    matches: list[dict[str, Any]] = []

    for csv_path in csv_paths:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                scanned += 1
                sid = str(row.get("id") or "").strip()
                seq: list[tuple[int, str]] = []
                for tok in (row.get("chords") or "").split():
                    if not tok or tok.startswith("<") or tok in ("N", "X"):
                        continue
                    parsed = tok_cache.get(tok)
                    if parsed is None and tok not in tok_cache:
                        pc = parse_harte(tok, 0)
                        parsed = (pc.root_interval, pc.triad) if pc is not None else None
                        tok_cache[tok] = parsed
                    if parsed is not None and (not seq or seq[-1] != parsed):
                        seq.append(parsed)

                if len(seq) < ngram_len + 1:
                    continue
                dseq = _delta_sequence(seq)
                seen_grams: set[tuple] = set()
                hits_by_bench: dict[int, int] = defaultdict(int)
                for i in range(len(dseq) - ngram_len + 1):
                    g = tuple(dseq[i : i + ngram_len])
                    if g in seen_grams:
                        continue
                    seen_grams.add(g)
                    b_list = inv_index.get(g)
                    if b_list:
                        for b_idx in b_list:
                            hits_by_bench[b_idx] += 1

                if hits_by_bench:
                    best_b_idx, best_cnt = max(hits_by_bench.items(), key=lambda kv: kv[1])
                    if best_cnt >= min_shared:
                        flagged_ids.append(sid)
                        bm = bench_meta[best_b_idx]
                        matches.append({
                            "chordonomicon_id": sid,
                            "main_genre": row.get("main_genre", ""),
                            "spotify_song_id": row.get("spotify_song_id", ""),
                            "shared_ngrams": best_cnt,
                            "bench_id": bm["bench_id"],
                            "bench_corpus": bm["corpus"],
                            "bench_artist": bm["artist"],
                            "bench_title": bm["title"],
                        })

                if scanned % 50000 == 0:
                    print(f"  scanned {scanned:,} songs, flagged {len(flagged_ids):,} ({time.time()-t0:.1f}s)...", flush=True)

    matches.sort(key=lambda m: -m["shared_ngrams"])
    rel_csv_paths = []
    for p in csv_paths:
        try:
            rel_csv_paths.append(str(p.relative_to(REPO_ROOT)))
        except ValueError:
            rel_csv_paths.append(str(p))

    report = {
        "csv_paths": rel_csv_paths,
        "benchmark_songs_indexed": len(bench_meta),
        "ngram_len": ngram_len,
        "min_shared_ngrams": min_shared,
        "songs_scanned": scanned,
        "songs_flagged_overlap": len(flagged_ids),
        "songs_remaining_clean": scanned - len(flagged_ids),
        "elapsed_seconds": round(time.time() - t0, 2),
        "top_matches_sample": matches[:50],
    }

    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    ex_path = Path(args.exclude_out).expanduser().resolve()
    ex_path.parent.mkdir(parents=True, exist_ok=True)
    ex_path.write_text("\n".join(flagged_ids) + ("\n" if flagged_ids else ""), encoding="utf-8")

    print(f"\nDone in {time.time()-t0:.1f}s!")
    print(f"  Scanned         : {scanned:,} Chordonomicon songs")
    print(f"  Flagged overlap : {len(flagged_ids):,} ({100.0*len(flagged_ids)/max(1,scanned):.2f}%)")
    print(f"  Clean remaining : {scanned - len(flagged_ids):,}")
    print(f"  Audit JSON      : {out_path}")
    print(f"  Exclude IDs     : {ex_path}")
    print("\nTop 10 strongest sequence matches:")
    for m in matches[:10]:
        print(
            f"  [id={m['chordonomicon_id']}] ({m['main_genre']}) shared={m['shared_ngrams']} "
            f"<=> [{m['bench_id']} / {m['bench_corpus']}] {m['bench_artist']} — {m['bench_title']}"
        )


if __name__ == "__main__":
    main()
