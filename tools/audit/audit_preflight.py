#!/usr/bin/env python3
"""Spec 22 Pillar 0: Mandatory 100-Song Pre-Flight Realism & CQT Audit.

Generates, renders, and audits a 100-song smoke corpus (85 pop_rock + 15 jazz)
using the exact 288-bin ChordFormer CQTV2 representation (sr=22050, hop=512,
fmin=F#0, bins_per_octave=36, n_bins=288, amplitude_to_db(ref=max) / 100.0)
and fails loudly (exit code 1) if any Spec 22 acceptance gate G1-G7 misses.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chord_gen import ChordGenerator
from sound_design import resolve_soundfonts
from target_corpus_gen import generate_target_corpus

# Exact ChordFormer CQTV2 parameters (matches ChordFormer/extractors/cqt.py)
CQT_SR = 22050
CQT_HOP = 512
CQT_BINS = 288
CQT_BPO = 36
CQT_FMIN_NOTE = "F#0"

# Spec 22 / v6.1 Hard Acceptance Gates
GATES: dict[str, tuple[float, float]] = {
    "cqt_mean": (-0.420, -0.405),
    "cqt_std": (0.140, 0.152),
    "cqt_bass": (-0.385, -0.368),
    "cqt_mid": (-0.378, -0.362),
    "cqt_high": (-0.492, -0.474),
    "n_mean": (-0.71, -0.64),
    "delta_n": (0.24, 0.30),
    "n_frame_share": (0.038, 0.058),
    "mean_abs_tail_sec": (0.0, 3.5),
    "pop_unique_chords": (8.5, 11.0),
    "pop_top4_share": (0.76, 0.84),
    "pop_adj_4loop_rate": (0.10, 0.16),
    "five_share": (0.022, 0.030),
    "inv_rate": (0.080, 0.098),
    "min_share": (0.190, 0.250),
    "sus2_share": (0.0040, 0.0150),
    "per_stem_sf_diversity": (0.85, 1.00),
}


def compute_macro_structure_metrics(songs: list[list[dict[str, Any]]]) -> dict[str, float]:
    """Compute pop_rock song-level macro-structure stats on collapsed (root, triad) matching Real 1,217."""
    unique_counts: list[int] = []
    top4_shares: list[float] = []
    adj_4loop_rates: list[float] = []
    repeat_4gram_rates: list[float] = []

    for song in songs:
        labels: list[tuple[Any, Any]] = []
        for ev in song:
            if ev.get("is_no_chord") or ev.get("harte") in (None, "", "N"):
                continue
            key = (ev.get("root"), ev.get("triad"))
            if not labels or labels[-1] != key:
                labels.append(key)
        if not labels:
            continue
        counts = Counter(labels)
        unique_counts.append(len(counts))
        top4 = sum(c for _, c in counts.most_common(4))
        top4_shares.append(top4 / len(labels))

        if len(labels) >= 8:
            adj_hits = sum(
                1 for i in range(len(labels) - 7)
                if labels[i : i + 4] == labels[i + 4 : i + 8]
            )
            adj_4loop_rates.append(adj_hits / (len(labels) - 7))
        if len(labels) >= 5:
            ngrams = [tuple(labels[i : i + 4]) for i in range(len(labels) - 3)]
            ng_counts = Counter(ngrams)
            repeated = sum(1 for ng in ngrams if ng_counts[ng] >= 2)
            repeat_4gram_rates.append(repeated / len(ngrams))

    return {
        "pop_unique_chords": float(np.mean(unique_counts)) if unique_counts else 0.0,
        "pop_top4_share": float(np.mean(top4_shares)) if top4_shares else 0.0,
        "pop_adj_4loop_rate": float(np.mean(adj_4loop_rates)) if adj_4loop_rates else 0.0,
        "pop_4gram_repeat_rate": float(np.mean(repeat_4gram_rates)) if repeat_4gram_rates else 0.0,
    }


def compute_symbolic_metrics(
    results: dict[str, list[list[dict[str, Any]]]],
    dist_dir: str = "./distributions",
) -> dict[str, Any]:
    """Check 5 power-chord share, inversion rate, and Markov seam attestation."""
    total_non_n_dur = 0.0
    five_dur = 0.0
    inv_dur = 0.0
    min_dur = 0.0
    sus2_dur = 0.0
    total_transitions = 0
    attested_transitions = 0

    for genre, songs in results.items():
        cg = ChordGenerator(genre, dist_dir=dist_dir)
        l1_counts = cg.stage1["level1"]["counts"]
        for song in songs:
            prev_state: str | None = None
            for ev in song:
                if ev.get("is_no_chord") or ev.get("harte") == "N":
                    prev_state = None
                    continue
                dur = float(ev.get("duration_seconds", 0.0))
                if dur <= 0.0:
                    dur = float(ev.get("time_end", 0.0)) - float(ev.get("time_start", 0.0))
                total_non_n_dur += dur
                if ev.get("triad") == "5":
                    five_dur += dur
                elif ev.get("triad") == "minor":
                    min_dur += dur
                elif ev.get("triad") == "sus2":
                    sus2_dur += dur
                if ev.get("bass_interval", 0) not in (0, None):
                    inv_dur += dur

                st = f"{ev['root_interval']}_{ev['triad']}"
                if prev_state is not None and st != prev_state:
                    total_transitions += 1
                    if l1_counts.get(prev_state, {}).get(st, 0) > 0:
                        attested_transitions += 1
                prev_state = st

    return {
        "five_share": five_dur / max(1e-9, total_non_n_dur),
        "inv_rate": inv_dur / max(1e-9, total_non_n_dur),
        "min_share": min_dur / max(1e-9, total_non_n_dur),
        "sus2_share": sus2_dur / max(1e-9, total_non_n_dur),
        "markov_attestation_rate": attested_transitions / max(1, total_transitions),
        "total_transitions": total_transitions,
        "attested_transitions": attested_transitions,
    }


def extract_cqt_stats_for_song(args: tuple[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Extract exact 288-bin ChordFormer CQTV2 stats for one rendered mix.flac."""
    audio_path_str, events = args
    y, _ = librosa.load(audio_path_str, sr=CQT_SR, mono=True)
    if len(y) == 0:
        return {"n_frames": 0}
    cqt = librosa.core.hybrid_cqt(
        y,
        sr=CQT_SR,
        bins_per_octave=CQT_BPO,
        fmin=librosa.note_to_hz(CQT_FMIN_NOTE),
        n_bins=CQT_BINS,
        tuning=None,
        hop_length=CQT_HOP,
    ).T
    cqt_db = librosa.amplitude_to_db(np.abs(cqt).astype(np.float32), ref=np.max)
    # Match ChordFormer FramedH5DataStorage(dtype=int16) -> / 100.0 normalization
    cqt_norm = np.rint(cqt_db).astype(np.float64) / 100.0

    n_frames = cqt_norm.shape[0]
    times = np.arange(n_frames, dtype=np.float64) * (CQT_HOP / CQT_SR)
    audio_dur = len(y) / float(CQT_SR)
    lab_end = max((float(ev.get("time_end", 0.0)) for ev in events), default=0.0)
    abs_tail_sec = abs(audio_dur - lab_end)

    is_n = np.zeros(n_frames, dtype=bool)
    for ev in events:
        if ev.get("is_no_chord") or ev.get("harte") == "N":
            t0 = float(ev.get("time_start", 0.0))
            t1 = float(ev.get("time_end", 0.0))
            is_n |= (times >= t0) & (times < t1)
    # Trailing frames past lab_end are also labeled N by ChordFormer
    if lab_end > 0.0:
        is_n |= (times >= lab_end)

    chord_mask = ~is_n
    n_sum = float(cqt_norm[is_n].sum()) if np.any(is_n) else 0.0
    n_cnt = int(is_n.sum()) * CQT_BINS
    ch_sum = float(cqt_norm[chord_mask].sum()) if np.any(chord_mask) else 0.0
    ch_cnt = int(chord_mask.sum()) * CQT_BINS

    return {
        "n_frames": n_frames,
        "abs_tail_sec": abs_tail_sec,
        "song_std": float(cqt_norm.std()),
        "sum_all": float(cqt_norm.sum()),
        "sum_sq_all": float(np.square(cqt_norm).sum()),
        "cnt_all": int(cqt_norm.size),
        "sum_bass": float(cqt_norm[:, 0:72].sum()),
        "cnt_bass": int(n_frames * 72),
        "sum_mid": float(cqt_norm[:, 72:180].sum()),
        "cnt_mid": int(n_frames * 108),
        "sum_high": float(cqt_norm[:, 180:288].sum()),
        "cnt_high": int(n_frames * 108),
        "n_sum": n_sum,
        "n_cnt": n_cnt,
        "ch_sum": ch_sum,
        "ch_cnt": ch_cnt,
    }


def evaluate_gates(metrics: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """Evaluate all Spec 22 hard gates and return (all_passed, rows)."""
    rows: list[dict[str, Any]] = []
    all_ok = True

    def check_range(key: str, label: str, ref: str) -> None:
        nonlocal all_ok
        lo, hi = GATES[key]
        val = float(metrics[key])
        ok = lo <= val <= hi
        if not ok:
            all_ok = False
        rows.append({
            "gate": label,
            "key": key,
            "value": val,
            "target": f"[{lo:.4f}, {hi:.4f}]",
            "real_ref": ref,
            "passed": ok,
        })

    check_range("cqt_mean", "G1: CQT Global Mean", "-0.414")
    check_range("cqt_std", "G1: CQT Global Std", "0.146")
    check_range("cqt_bass", "G2: CQT Bass (0-72)", "-0.377")
    check_range("cqt_mid", "G2: CQT Mid (72-180)", "-0.370")
    check_range("cqt_high", "G2: CQT High (180-288)", "-0.483")
    check_range("n_mean", "G3: N-Frame CQT Mean", "-0.688")
    check_range("delta_n", "G3: Chord - N Contrast (Δ_N)", "0.281")
    check_range("n_frame_share", "G3: N-Frame Total Share (incl. tail)", "0.0472")
    check_range("mean_abs_tail_sec", "G3: Mean |Audio - Lab| Tail (s)", "<=3.5s")
    check_range("pop_unique_chords", "G4: Pop/Rock Unique Chords/Song", "9.32")
    check_range("pop_top4_share", "G4: Pop/Rock Top-4 Chord Share", "0.811")
    check_range("pop_adj_4loop_rate", "G4: Pop/Rock Adj 4-Loop Rate", "0.136")
    check_range("five_share", "G6: Power Chord ('5') Share", "0.0255")
    check_range("inv_rate", "G6: Inversion Rate", "0.0818")
    check_range("min_share", "G6: Minor Triad Share", "0.2220")
    check_range("sus2_share", "G6: Sus2 Triad Share", "0.0050")
    if metrics.get("per_stem_soundfonts", False):
        check_range("per_stem_sf_diversity", "G7: Per-Stem SF Diversity (>=2 SFs)", ">=0.85")

    markov_ok = metrics.get("markov_attestation_rate", 0.0) >= 0.995
    if not markov_ok:
        all_ok = False
    rows.append({
        "gate": "G5: Markov Seam Attestation",
        "key": "markov_attestation_rate",
        "value": float(metrics.get("markov_attestation_rate", 0.0)),
        "target": ">= 0.9950",
        "real_ref": "1.000",
        "passed": markov_ok,
    })
    return all_ok, rows


def run_preflight(
    out_dir: Path,
    *,
    num_pop: int = 85,
    num_jazz: int = 15,
    seed: int = 22001,
    detune_cents: float = 15.0,
    per_stem_soundfonts: bool = False,
    soundfont_dir: Path | None = None,
    dist_dir: Path | None = None,
    overlap_cert: Path | None = None,
    workers: int = 8,
) -> tuple[bool, dict[str, Any]]:
    t0 = time.time()
    out_dir = out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sf_dir = soundfont_dir or (REPO_ROOT / "soundfonts")
    eff_dist_dir = (dist_dir or (REPO_ROOT / "distributions")).expanduser().resolve()
    sfs = resolve_soundfonts(soundfont_dir=sf_dir)
    if not sfs:
        raise RuntimeError(f"No .sf2 SoundFonts found in {sf_dir}")

    if overlap_cert is not None:
        cert_path = overlap_cert.expanduser().resolve()
        if not cert_path.is_file():
            raise FileNotFoundError(f"Overlap certificate not found: {cert_path}")
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
        if not cert.get("certified_clean") or int(cert.get("overlapping_tracks_remaining", 1)) != 0:
            raise RuntimeError(f"Overlap certificate failed G0 zero-leakage gate: {cert}")

    total_songs = num_pop + num_jazz
    pop_events = num_pop * 100
    jazz_events = num_jazz * 100

    labels_dir = out_dir / "labels"
    print(f"[preflight] 1/4 Generating {total_songs}-song target corpus ({num_pop} pop_rock, {num_jazz} jazz, seed={seed}, dist={eff_dist_dir})...", flush=True)
    results = generate_target_corpus(
        events_by_genre={"pop_rock": pop_events, "jazz": jazz_events},
        songs_by_genre={"pop_rock": num_pop, "jazz": num_jazz},
        bimodal_natural_ratio=0.60,
        triad_target_scale=1.0,
        sustained_inversion_rate=0.085,
        temperature=1.60,
        no_chord_rate=0.036,
        macro_structure_rate=0.85,
        slice_inversions=True,
        random_tonic=True,
        random_bpm=True,
        seed=seed,
        dist_dir=str(eff_dist_dir),
        output_dirs={
            "pop_rock": str(labels_dir / "pop-rock-labels"),
            "jazz": str(labels_dir / "jazz-labels"),
        },
    )

    macro_metrics = compute_macro_structure_metrics(results["pop_rock"])
    sym_metrics = compute_symbolic_metrics(results, dist_dir=str(eff_dist_dir))

    # Collect ordered song events matching render.py input order (pop-rock then jazz)
    ordered_events: list[list[dict[str, Any]]] = []
    for sub in ("pop-rock-labels", "jazz-labels"):
        subdir = labels_dir / sub
        for jf in sorted(subdir.glob("*.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            ordered_events.append(data["chords"] if isinstance(data, dict) else data)

    print(f"[preflight] 2/4 Rendering canonical all-role scores ({total_songs} songs)...", flush=True)
    canonical_score = out_dir / "canonical_all_roles.txt"
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "render.py"),
            "--in-dir", str(labels_dir / "pop-rock-labels"),
            "--in-dir", str(labels_dir / "jazz-labels"),
            "--out", str(canonical_score),
            "--seed", str(seed + 10000),
            "--mode", "mixed",
            "--arpeggio-percent", "30",
            "--pad-percent", "70",
            "--bass-percent", "85",
            "--percussion-percent", "100",
            "--melody-condition", "naturalistic",
            "--melody-percent", "100",
            "--melody-profile", "mixed",
            "--melody-decoder", "sequence_beam",
            "--melody-phrase-bars", "4",
            "--melody-breath-beats", "2.0",
            "--melody-stepwise-bonus", "2.00",
            "--melody-repeat-penalty", "-0.60",
            "--stage", "score",
        ],
        check=True,
        cwd=str(REPO_ROOT),
    )

    print(f"[preflight] 3/4 Projecting & rendering naturalistic audio (detune={detune_cents}c, {len(sfs)} SFs, per-stem={per_stem_soundfonts})...", flush=True)
    cond_dir = out_dir / "conditions"
    stems_dir = cond_dir / "_stems"
    if stems_dir.exists():
        import shutil
        shutil.rmtree(stems_dir)
    subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools" / "project_condition_corpus.py"),
            "--canonical", str(canonical_score),
            "--out-dir", str(cond_dir),
            "--conditions", "naturalistic",
            "--seed", str(seed + 10000),
            "--melody-percent", "70",
            "--percussion-percent", "70",
            "--stage", "audio",
            "--soundfont-dir", str(sf_dir),
            "--gain-jitter-db", "3.0",
            "--reverb",
            "--detune-cents", str(detune_cents),
            "--production-fx",
            "--power-chord-distortion",
            "--noise-floor",
            "--codec-aug",
            "--per-stem-soundfonts" if per_stem_soundfonts else "--no-per-stem-soundfonts",
        ],
        check=True,
        cwd=str(REPO_ROOT),
    )

    # Audit G7: per-stem SoundFont diversity from condition manifest
    cond_manifest_path = cond_dir / "naturalistic" / "scores.txt.manifest.json"
    cond_manifest = json.loads(cond_manifest_path.read_text(encoding="utf-8"))
    multi_sf_songs = 0
    total_manifest_songs = 0
    for rec in cond_manifest.get("records", []):
        total_manifest_songs += 1
        sf_map = rec.get("audio", {}).get("soundfonts_by_role", {})
        distinct_sfs = {info.get("path") for info in sf_map.values() if isinstance(info, dict) and info.get("path")}
        if len(distinct_sfs) >= 2:
            multi_sf_songs += 1
    per_stem_div = multi_sf_songs / max(1, total_manifest_songs)

    print(f"[preflight] 4/4 Extracting 288-bin ChordFormer CQTV2 across {total_songs} songs...", flush=True)
    canon_manifest = json.loads(
        (out_dir / "canonical_all_roles.txt.manifest.json").read_text(encoding="utf-8")
    )
    audio_dir = cond_dir / "naturalistic" / "audio"
    tasks = []
    for rec in canon_manifest["records"]:
        ord_i = rec["ordinal"]
        src_path = Path(rec["source_dir"]) / rec["source_file"]
        data = json.loads(src_path.read_text(encoding="utf-8"))
        evs = data["chords"] if isinstance(data, dict) else data
        mix_path = audio_dir / f"song_{ord_i}" / "mix.flac"
        if not mix_path.is_file():
            raise FileNotFoundError(f"Missing rendered mix: {mix_path}")
        tasks.append((str(mix_path), evs))

    with ProcessPoolExecutor(max_workers=max(1, min(workers, os.cpu_count() or 1))) as ex:
        song_stats = list(ex.map(extract_cqt_stats_for_song, tasks))

    sum_all = sum(s.get("sum_all", 0.0) for s in song_stats)
    cnt_all = sum(s.get("cnt_all", 0) for s in song_stats)
    cqt_mean = sum_all / max(1, cnt_all)
    # Match Real 1,217 / V5 diagnostic: mean per-song CQT std
    song_stds = [s["song_std"] for s in song_stats if s.get("n_frames", 0) > 0]
    cqt_std = float(np.mean(song_stds)) if song_stds else 0.0

    cqt_bass = sum(s.get("sum_bass", 0.0) for s in song_stats) / max(1, sum(s.get("cnt_bass", 0) for s in song_stats))
    cqt_mid = sum(s.get("sum_mid", 0.0) for s in song_stats) / max(1, sum(s.get("cnt_mid", 0) for s in song_stats))
    cqt_high = sum(s.get("sum_high", 0.0) for s in song_stats) / max(1, sum(s.get("cnt_high", 0) for s in song_stats))

    n_cnt = sum(s.get("n_cnt", 0) for s in song_stats)
    ch_cnt = sum(s.get("ch_cnt", 0) for s in song_stats)
    n_mean = sum(s.get("n_sum", 0.0) for s in song_stats) / max(1, n_cnt)
    ch_mean = sum(s.get("ch_sum", 0.0) for s in song_stats) / max(1, ch_cnt)
    delta_n = ch_mean - n_mean
    n_frame_share = n_cnt / max(1, n_cnt + ch_cnt)
    mean_abs_tail_sec = float(np.mean([s.get("abs_tail_sec", 0.0) for s in song_stats]))

    metrics: dict[str, Any] = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "num_pop": num_pop,
        "num_jazz": num_jazz,
        "seed": seed,
        "per_stem_soundfonts": per_stem_soundfonts,
        "cqt_mean": cqt_mean,
        "cqt_std": cqt_std,
        "cqt_bass": cqt_bass,
        "cqt_mid": cqt_mid,
        "cqt_high": cqt_high,
        "n_mean": n_mean,
        "chord_mean": ch_mean,
        "delta_n": delta_n,
        "n_frame_share": n_frame_share,
        "mean_abs_tail_sec": mean_abs_tail_sec,
        "per_stem_sf_diversity": per_stem_div,
        **macro_metrics,
        **sym_metrics,
    }

    all_ok, rows = evaluate_gates(metrics)
    report = {"passed": all_ok, "metrics": metrics, "gates": rows}
    report_path = out_dir / "preflight_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== Spec 22 Pre-Flight Realism Audit Report ===")
    print(f"{'Gate':<38} {'Measured':>10} {'Target':>20} {'Real Ref':>10} {'Status':>8}")
    print("-" * 92)
    for r in rows:
        status = "PASS" if r["passed"] else "FAIL"
        print(f"{r['gate']:<38} {r['value']:>10.4f} {r['target']:>20} {r['real_ref']:>10} {status:>8}")
    print("-" * 92)
    print(f"Elapsed: {metrics['elapsed_seconds']:.1f}s | Report: {report_path}")
    print("OVERALL:", "ALL GATES PASSED" if all_ok else "FAILED (DO NOT LAUNCH 5K RENDER)")
    return all_ok, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="./gen/preflight-v6", help="Working directory for 100-song smoke audit.")
    parser.add_argument("--num-pop", type=int, default=85, help="Number of pop_rock songs (default: 85).")
    parser.add_argument("--num-jazz", type=int, default=15, help="Number of jazz songs (default: 15).")
    parser.add_argument("--seed", type=int, default=22001, help="Root seed (default: 22001).")
    parser.add_argument("--detune-cents", type=float, default=15.0, help="Song-level pitch-only micro-tuning range in cents (default: 15.0).")
    parser.add_argument("--per-stem-soundfonts", action=argparse.BooleanOptionalAction, default=False, help="Enable per-stem SoundFont mixing (default: False in v6.1).")
    parser.add_argument("--soundfont-dir", default=None, help="SoundFont directory (default: ./soundfonts).")
    parser.add_argument("--dist-dir", default=None, help="Distribution tables directory (default: ./distributions).")
    parser.add_argument("--overlap-cert", default=None, help="Optional zero-leakage overlap_certificate.json to verify (Gate G0).")
    parser.add_argument("--workers", type=int, default=8, help="Parallel CQT extraction workers (default: 8).")
    args = parser.parse_args()

    ok, _ = run_preflight(
        Path(args.out_dir),
        num_pop=args.num_pop,
        num_jazz=args.num_jazz,
        seed=args.seed,
        detune_cents=args.detune_cents,
        per_stem_soundfonts=args.per_stem_soundfonts,
        soundfont_dir=Path(args.soundfont_dir) if args.soundfont_dir else None,
        dist_dir=Path(args.dist_dir) if args.dist_dir else None,
        overlap_cert=Path(args.overlap_cert) if args.overlap_cert else None,
        workers=args.workers,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
