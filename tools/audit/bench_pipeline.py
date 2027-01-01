#!/usr/bin/env python3
"""Pre/Post Benchmark & Speedup Reporting Suite (SPEEDUP.md §9.1)."""
from __future__ import annotations

import argparse
import contextlib
import cProfile
import csv
import datetime
import io
import json
import os
import platform
import pstats
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _git_info() -> dict[str, Any]:
    sha = "unknown"
    dirty = False
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True
        ).strip()
        dirty = bool(status)
    except Exception:
        pass
    return {"git_sha": sha, "git_dirty": dirty}


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def _tool_ver(cmd: list[str]) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unavailable"


def _hw_metadata() -> dict[str, Any]:
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cpu_model": _cpu_model(),
        "cpu_count": os.cpu_count() or 1,
        "python_version": platform.python_version(),
        "java_version": _tool_ver(["java", "-version"]),
        "fluidsynth_version": _tool_ver(["fluidsynth", "--version"]),
        "ffmpeg_version": _tool_ver(["ffmpeg", "-version"]),
        **_git_info(),
    }


def _summarize(samples: list[float]) -> dict[str, float]:
    if not samples:
        return {"median": 0.0, "mean": 0.0, "min": 0.0, "max": 0.0}
    return {
        "median": float(statistics.median(samples)),
        "mean": float(statistics.mean(samples)),
        "min": float(min(samples)),
        "max": float(max(samples)),
    }


def _peak_rss_mb() -> float:
    self_ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_ru = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return max(self_ru, child_ru) / 1024.0


def _time_subproc(cmd: list[str], env: dict[str, str]) -> float:
    t0 = time.perf_counter()
    subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    return time.perf_counter() - t0


def _profile_stage2_single(in_dirs: list[Path], out_dir: Path, seed: int, backend: str) -> dict[str, float]:
    """Single-threaded sub-profile over 6 songs (1 per voicer)."""
    from pcg_backend import backend_override
    import render as render_mod

    files = render_mod._source_files([str(d) for d in in_dirs])[:6]
    pr = cProfile.Profile()
    t0 = time.perf_counter()
    with backend_override(backend):
        pr.enable()
        for idx, (_sid, _path, raw, _prog, _sdir) in enumerate(files):
            genre = _prog.get("genre", "pop_rock")
            voicers = render_mod._voicers_for_genre(genre)
            render_mod._render_source((
                idx,
                raw,
                seed,
                "arpeggios" if idx % 2 == 0 else "pads",
                voicers,
                70.0,
                True,
                {
                    "melody_condition": "naturalistic",
                    "melody_profile": "mixed",
                    "melody_included": True,
                    "melody_percent": 70.0,
                    "melody_selection_mode": "exact_quota",
                    "melody_omission_reason": None,
                    "melody_collapse_probability": 0.25,
                    "melody_decoder": "sequence_beam",
                    "melody_phrase_bars": 4,
                    "melody_breath_beats": 2.0,
                    "melody_stepwise_bonus": 0.40,
                    "melody_repeat_penalty": -0.60,
                },
            ))
        pr.disable()
    total_s = time.perf_counter() - t0

    stats = pstats.Stats(pr).stats
    voicing_s = 0.0
    vl_s = 0.0
    doubling_s = 0.0
    melody_beam_s = 0.0
    for (_fname, _line, funcname), (_cc, _nc, tt, ct, _callers) in stats.items():
        if funcname == "step" and "voicing" in _fname:
            voicing_s += ct
        elif funcname == "vl_distance":
            vl_s += ct
        elif funcname == "apply_doubling_variants":
            doubling_s += ct
        elif funcname == "_choose_sequence_beam":
            melody_beam_s += ct
    other_s = max(0.0, total_s - voicing_s - melody_beam_s)
    return {
        "stage2_6song_1w_total": total_s,
        "stage2_voicing_total": voicing_s,
        "stage2_voicing_vl_distance": vl_s,
        "stage2_voicing_doubling": doubling_s,
        "stage2_melody_beam": melody_beam_s,
        "stage2_other": other_s,
    }


def run_record(args: argparse.Namespace) -> None:
    cohort_songs = 14 if args.cohort == "small" else 140
    cohort_events = cohort_songs * 100
    os.environ["PCG_BACKEND"] = args.backend
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PCG_BACKEND"] = args.backend

    from pcg_backend import backend_override
    import target_corpus_gen as tcg_mod
    import render as render_mod
    from audio_render import render_audio_bundle
    from voicing.guitar.pop_shapes import get_shape_library

    # Ensure the on-disk guitar shape cache is built/loaded once before timing
    # so cold cache generation never distorts steady-state stage latencies.
    get_shape_library()

    pop_songs = max(1, int(round(cohort_songs * 0.65)))
    jazz_songs = max(1, cohort_songs - pop_songs)
    pop_events = max(pop_songs, int(round(cohort_events * 0.65)))
    jazz_events = max(jazz_songs, cohort_events - pop_events)
    events_by_genre = {"pop_rock": pop_events, "jazz": jazz_events}
    songs_by_genre = {"pop_rock": pop_songs, "jazz": jazz_songs}

    tmp_root = Path(tempfile.mkdtemp(prefix=f"pcg_bench_{args.backend}_"))
    try:
        sections: dict[str, Any] = {}

        if args.include_extract:
            times = []
            for it in range(args.warmup + args.repeats):
                ext_dir = tmp_root / f"dist_{it}"
                dt = _time_subproc(
                    [sys.executable, "tools/distributions/extract_distributions.py", "--out-dir", str(ext_dir)],
                    env,
                )
                if it >= args.warmup:
                    times.append(dt)
            sections["stage0_extract"] = {**_summarize(times), "peak_rss_mb": _peak_rss_mb()}

        # Stage 1 (in-process, steady-state without interpreter startup noise)
        stage1_dir = tmp_root / "stage1"
        s1_times = []
        s1_out_dirs = {
            "pop_rock": str(stage1_dir / "pop-rock-labels"),
            "jazz": str(stage1_dir / "jazz-labels"),
        }
        s1_params = tcg_mod.GenParams()
        for it in range(args.warmup + args.repeats):
            if stage1_dir.exists():
                shutil.rmtree(stage1_dir)
            t0 = time.perf_counter()
            with backend_override(args.backend), contextlib.redirect_stdout(io.StringIO()):
                tcg_mod.generate_target_corpus(
                    events_by_genre=events_by_genre,
                    songs_by_genre=songs_by_genre,
                    tonic_pc=0,
                    bpm=120,
                    temperature=1.0,
                    self_transition_discount=0.35,
                    seed=15001,
                    dist_dir="distributions",
                    params=s1_params,
                    output_dirs=s1_out_dirs,
                    random_tonic=False,
                    no_chord_rate=0.05,
                    random_bpm=False,
                    random_bpm_range=(60, 180),
                    triad_target_scale=3.0,
                    bimodal_natural_ratio=0.5,
                    slice_inversions=True,
                    sustained_inversion_rate=0.10,
                )
            dt = time.perf_counter() - t0
            if it >= args.warmup:
                s1_times.append(dt)
        sections["stage1_chord_gen"] = {**_summarize(s1_times), "peak_rss_mb": _peak_rss_mb()}

        in_dirs = [stage1_dir / "pop-rock-labels", stage1_dir / "jazz-labels"]

        # Stage 2 (14w, in-process steady-state)
        s2_times = []
        score_out = tmp_root / "scores" / "scores.txt"
        for it in range(args.warmup + args.repeats):
            if score_out.parent.exists():
                shutil.rmtree(score_out.parent)
            score_out.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            with backend_override(args.backend), contextlib.redirect_stdout(io.StringIO()):
                render_mod.render_directory(
                    [str(in_dirs[0]), str(in_dirs[1])],
                    str(score_out),
                    25001,
                    "mixed",
                    arpeggio_percent=30.0,
                    pad_percent=70.0,
                    melody_condition="naturalistic",
                    melody_decoder="sequence_beam",
                    stage="score",
                )
            dt = time.perf_counter() - t0
            if it >= args.warmup:
                s2_times.append(dt)
        sections["stage2_symbolic_total"] = {**_summarize(s2_times), "peak_rss_mb": _peak_rss_mb()}

        # Stage 2 single-threaded 6-song sub-profile
        sub_prof = _profile_stage2_single(in_dirs, tmp_root, 25001, args.backend)
        for k, v in sub_prof.items():
            sections[k] = {"median": v, "mean": v, "min": v, "max": v, "peak_rss_mb": _peak_rss_mb()}

        # Stage 3: MIDI Humanize (5 tracks)
        manifest = json.loads(Path(f"{score_out}.manifest.json").read_text(encoding="utf-8"))
        tempo_by_ord = {r["ordinal"]: r["bpm"] for r in manifest["records"]}
        track_paths = render_mod._track_output_paths(score_out, include_melody=True)
        score_paths = {t: track_paths[t] for t in ("mixed", "chords", "bass", "melody", "percussion")}

        s3_times = []
        midi_dir = tmp_root / "midi"
        for it in range(args.warmup + args.repeats):
            if midi_dir.exists():
                shutil.rmtree(midi_dir)
            t0 = time.perf_counter()
            with backend_override(args.backend):
                midi_records = render_mod.render_midi_bundle(
                    score_paths, midi_dir, seed=25001, tempo_by_ordinal=tempo_by_ord
                )
            dt = time.perf_counter() - t0
            if it >= args.warmup:
                s3_times.append(dt)
        sections["stage3_midi_humanize"] = {**_summarize(s3_times), "peak_rss_mb": _peak_rss_mb()}

        # Stage 4: Audio Stems & Mix
        sf_dir = REPO_ROOT / "soundfonts"
        audio_dir = tmp_root / "audio"
        s4_total_times = []
        s4_stems_times = []
        s4_mix_times = []
        for it in range(args.warmup + args.repeats):
            if audio_dir.exists():
                shutil.rmtree(audio_dir)
            t0 = time.perf_counter()
            with backend_override(args.backend):
                audio_res = render_audio_bundle(
                    manifest,
                    midi_records,
                    audio_dir,
                    soundfont_dir=sf_dir,
                    seed=25001,
                    render_mix=True,
                    reverb="room",
                    detune_cents=25.0,
                    production_fx=True,
                    power_chord_distortion=True,
                )
            dt = time.perf_counter() - t0
            if it >= args.warmup:
                s4_total_times.append(dt)
                if args.backend == "native":
                    nt = audio_res.get("native_timing_ms")
                    if nt:
                        stems_cpu = nt["synth_ms"] + nt["stem_flac_ms"]
                        mix_cpu = nt["mix_dsp_ms"] + nt["mix_flac_ms"]
                        tot_cpu = max(1e-6, stems_cpu + mix_cpu)
                        s4_stems_times.append(dt * (stems_cpu / tot_cpu))
                        s4_mix_times.append(dt * (mix_cpu / tot_cpu))

        if not s4_stems_times:
            stems_only_dir = tmp_root / "audio_stems_only"
            t0 = time.perf_counter()
            with backend_override(args.backend):
                render_audio_bundle(
                    manifest,
                    midi_records,
                    stems_only_dir,
                    soundfont_dir=sf_dir,
                    seed=25001,
                    render_mix=False,
                )
            stems_dt = time.perf_counter() - t0
            total_audio_med = statistics.median(s4_total_times)
            s4_stems_times = [stems_dt]
            s4_mix_times = [max(0.001, total_audio_med - stems_dt)]

        sections["stage4_audio_stems"] = {**_summarize(s4_stems_times), "peak_rss_mb": _peak_rss_mb()}
        sections["stage4_audio_mix"] = {**_summarize(s4_mix_times), "peak_rss_mb": _peak_rss_mb()}

        # Composite rollups
        s1_m = sections["stage1_chord_gen"]["median"]
        s2_m = sections["stage2_symbolic_total"]["median"]
        s3_m = sections["stage3_midi_humanize"]["median"]
        s4_m = sections["stage4_audio_stems"]["median"] + sections["stage4_audio_mix"]["median"]
        sections["rollup_symbolic_only"] = {"median": s1_m + s2_m, "mean": s1_m + s2_m, "min": s1_m + s2_m, "max": s1_m + s2_m}
        sections["rollup_audio_total"] = {"median": s4_m, "mean": s4_m, "min": s4_m, "max": s4_m}
        sections["rollup_end_to_end"] = {"median": s1_m + s2_m + s3_m + s4_m, "mean": s1_m + s2_m + s3_m + s4_m, "min": s1_m + s2_m + s3_m + s4_m, "max": s1_m + s2_m + s3_m + s4_m}

        payload = {
            "backend": args.backend,
            "cohort": args.cohort,
            "cohort_songs": cohort_songs,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "hardware": _hw_metadata(),
            "sections": sections,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote benchmark results to {out_path}")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def _fmt_dur(sec: float) -> str:
    if sec >= 3600:
        return f"{sec / 3600:.2f}h"
    if sec >= 60:
        return f"{sec / 60:.1f}m"
    return f"{sec:.1f}s"


_STAGE2_SUBPROFILE_SECTIONS = {
    "stage2_6song_1w_total",
    "stage2_voicing_total",
    "stage2_voicing_vl_distance",
    "stage2_voicing_doubling",
    "stage2_melody_beam",
    "stage2_other",
}


def run_compare(args: argparse.Namespace) -> None:
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    songs = base.get("cohort_songs", 14)

    header = "| Section | Baseline (s) | Native (s) | Speedup (×) | Throughput (songs/s) | Peak RSS (MB) | Projected 5k Time (pre → post) |"
    sep = "|---|---:|---:|---:|---:|---:|---|"
    print(header)
    print(sep)

    report_rows = []
    for name, b_sec in base["sections"].items():
        if name not in cand["sections"]:
            continue
        c_sec = cand["sections"][name]
        b_med = float(b_sec["median"])
        c_med = float(c_sec["median"])
        speedup = b_med / c_med if c_med > 0 else 0.0
        sec_songs = 6 if name in _STAGE2_SUBPROFILE_SECTIONS else (1 if name == "stage0_extract" else songs)
        b_tput = sec_songs / b_med if b_med > 0 else 0.0
        c_tput = sec_songs / c_med if c_med > 0 else 0.0
        rss = float(c_sec.get("peak_rss_mb", 0.0))
        if name == "stage0_extract":
            b_5k_s = b_med
            c_5k_s = c_med
        else:
            scale_5k = 5000.0 / float(sec_songs)
            b_5k_s = b_med * scale_5k
            c_5k_s = c_med * scale_5k
        proj = f"{_fmt_dur(b_5k_s)} → {_fmt_dur(c_5k_s)}"
        print(f"| `{name}` | {b_med:.3f} | {c_med:.3f} | **{speedup:.2f}×** | {c_tput:.2f} | {rss:.0f} | {proj} |")
        report_rows.append({
            "section": name,
            "songs": sec_songs,
            "baseline_s": round(b_med, 6),
            "native_s": round(c_med, 6),
            "speedup_factor": round(speedup, 4),
            "baseline_throughput_songs_s": round(b_tput, 4),
            "native_throughput_songs_s": round(c_tput, 4),
            "peak_rss_mb": round(rss, 2),
            "projected_5k_baseline_s": round(b_5k_s, 2),
            "projected_5k_native_s": round(c_5k_s, 2),
            "projected_5k_baseline_fmt": _fmt_dur(b_5k_s),
            "projected_5k_native_fmt": _fmt_dur(c_5k_s),
        })

    if args.out:
        Path(args.out).write_text(json.dumps({"baseline": args.baseline, "candidate": args.candidate, "rows": report_rows}, indent=2) + "\n", encoding="utf-8")

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "section",
            "songs",
            "baseline_s",
            "native_s",
            "speedup_factor",
            "baseline_throughput_songs_s",
            "native_throughput_songs_s",
            "peak_rss_mb",
            "projected_5k_baseline_s",
            "projected_5k_native_s",
            "projected_5k_baseline_fmt",
            "projected_5k_native_fmt",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(report_rows)
        print(f"Wrote speedup CSV to {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    rec = sub.add_parser("record", help="Record timings for a backend")
    rec.add_argument("--backend", choices=("python", "native"), required=True)
    rec.add_argument("--cohort", choices=("small", "medium"), default="small")
    rec.add_argument("--warmup", type=int, default=1)
    rec.add_argument("--repeats", type=int, default=3)
    rec.add_argument("--include-extract", action="store_true")
    rec.add_argument("--out", required=True)

    cmp_p = sub.add_parser("compare", help="Compare baseline and candidate JSONs")
    cmp_p.add_argument("--baseline", required=True)
    cmp_p.add_argument("--candidate", required=True)
    cmp_p.add_argument("--out", default=None)
    cmp_p.add_argument("--csv", default=None, help="Write comparison table with speedup_factor column to CSV")

    args = parser.parse_args()
    if args.cmd == "record":
        run_record(args)
    else:
        run_compare(args)


if __name__ == "__main__":
    main()
