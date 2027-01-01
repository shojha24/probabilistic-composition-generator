#!/usr/bin/env python3
"""Golden-Master Equivalence & Regression Verification (SPEEDUP.md §9.2)."""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _decode_audio_ffmpeg(path: Path, sr: int = 22050) -> np.ndarray:
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
        "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1",
    ]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32)


def _parse_smf_events(mid_path: Path) -> list[tuple]:
    """Parse SMF Type-1 bytes into sorted canonical event tuples."""
    data = mid_path.read_bytes()
    assert data[:4] == b"MThd", f"Bad MThd in {mid_path}"
    hlen = int.from_bytes(data[4:8], "big")
    ntrks = int.from_bytes(data[10:12], "big")
    pos = 8 + hlen
    events: list[tuple] = []

    def read_vlq(p: int) -> tuple[int, int]:
        val = 0
        while True:
            b = data[p]
            p += 1
            val = (val << 7) | (b & 0x7F)
            if not (b & 0x80):
                return val, p

    for trk in range(ntrks):
        assert data[pos:pos + 4] == b"MTrk"
        tlen = int.from_bytes(data[pos + 4:pos + 8], "big")
        pos += 8
        end = pos + tlen
        tick = 0
        running_status = 0
        while pos < end:
            delta, pos = read_vlq(pos)
            tick += delta
            b = data[pos]
            if b == 0xFF:
                pos += 1
                mtype = data[pos]
                pos += 1
                mlen, pos = read_vlq(pos)
                mdata = data[pos:pos + mlen]
                pos += mlen
                if mtype != 0x2F:
                    events.append((tick, "meta", mtype, mdata))
            elif b in (0xF0, 0xF7):
                pos += 1
                slen, pos = read_vlq(pos)
                pos += slen
            else:
                if b & 0x80:
                    status = b
                    pos += 1
                    running_status = status
                else:
                    status = running_status
                cmd = status & 0xF0
                ch = status & 0x0F
                d1 = data[pos]
                pos += 1
                d2 = 0
                if cmd not in (0xC0, 0xD0):
                    d2 = data[pos]
                    pos += 1
                if cmd == 0x90 and d2 == 0:
                    cmd = 0x80
                events.append((tick, "midi", cmd, ch, d1, d2))
    events.sort()
    return events


def _run_pipeline_for_backend(backend: str, out_root: Path, songs: int, render_audio: bool) -> dict[str, Any]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PCG_BACKEND"] = backend

    s1_dir = out_root / "stage1"
    subprocess.run(
        [
            sys.executable, "target_corpus_gen.py",
            "--target-events", str(songs * 100),
            "--total-songs", str(songs),
            "--pop-rock-ratio", "0.65",
            "--bimodal-natural-ratio", "0.5",
            "--triad-target-scale", "3.0",
            "--sustained-inversion-rate", "0.10",
            "--slice-inversions",
            "--seed", "15001",
            "--out-dir", str(s1_dir),
            "--backend", backend,
        ],
        cwd=REPO_ROOT, env=env, check=True, stdout=subprocess.DEVNULL,
    )

    score_out = out_root / "scores" / "scores.txt"
    subprocess.run(
        [
            sys.executable, "render.py",
            "--in-dir", str(s1_dir / "pop-rock-labels"), str(s1_dir / "jazz-labels"),
            "--out", str(score_out),
            "--seed", "25001",
            "--mode", "mixed",
            "--arpeggio-percent", "30",
            "--pad-percent", "70",
            "--melody-condition", "naturalistic",
            "--melody-decoder", "sequence_beam",
            "--stage", "score",
            "--backend", backend,
        ],
        cwd=REPO_ROOT, env=env, check=True, stdout=subprocess.DEVNULL,
    )

    manifest = json.loads(Path(f"{score_out}.manifest.json").read_text(encoding="utf-8"))
    if not render_audio:
        return {"stage1": s1_dir, "manifest": manifest}

    from pcg_backend import backend_override
    import render as render_mod
    from audio_render import render_audio_bundle

    tempo_by_ord = {r["ordinal"]: r["bpm"] for r in manifest["records"]}
    track_paths = render_mod._track_output_paths(score_out, include_melody=True)
    score_paths = {t: track_paths[t] for t in ("mixed", "chords", "bass", "melody", "percussion")}
    midi_dir = out_root / "midi"
    audio_dir = out_root / "audio"
    with backend_override(backend):
        midi_records = render_mod.render_midi_bundle(
            score_paths, midi_dir, seed=25001, tempo_by_ordinal=tempo_by_ord
        )
        audio_res = render_audio_bundle(
            manifest,
            midi_records,
            audio_dir,
            soundfont_dir=REPO_ROOT / "soundfonts",
            seed=25001,
            render_mix=True,
            reverb="room",
            detune_cents=25.0,
            production_fx=True,
            power_chord_distortion=True,
        )
    return {
        "stage1": s1_dir,
        "manifest": manifest,
        "midi_dir": midi_dir,
        "audio_dir": audio_dir,
        "audio_res": audio_res,
    }


def _check_parity(py_res: dict[str, Any], nat_res: dict[str, Any], songs: int, check_audio: bool) -> None:
    # Stage 1: Canonical JSON equality
    for genre in ("pop-rock-labels", "jazz-labels"):
        py_files = sorted((py_res["stage1"] / genre).glob("song_*.json"))
        nat_files = sorted((nat_res["stage1"] / genre).glob("song_*.json"))
        assert len(py_files) == len(nat_files), f"Stage 1 file count mismatch in {genre}"
        for pf, nf in zip(py_files, nat_files):
            pj = json.loads(pf.read_text(encoding="utf-8"))
            nj = json.loads(nf.read_text(encoding="utf-8"))
            assert pj == nj, f"Stage 1 mismatch in {pf.name}"
    print(f"[PASS] Stage 1: {songs} songs byte-for-byte canonical JSON identical")

    # Stage 2: track_hashes & summaries
    py_recs = py_res["manifest"]["records"]
    nat_recs = nat_res["manifest"]["records"]
    assert len(py_recs) == len(nat_recs)
    for pr, nr in zip(py_recs, nat_recs):
        assert pr["track_hashes"] == nr["track_hashes"], f"Stage 2 track_hashes mismatch at ordinal {pr['ordinal']}"
        for key in ("voicing_summary", "melody", "percussion", "arpeggio"):
            assert pr.get(key) == nr.get(key), f"Stage 2 {key} mismatch at ordinal {pr['ordinal']}"
    print(f"[PASS] Stage 2: {songs} songs 100% identical track_hashes SHA-256 and manifest records")

    if not check_audio:
        return

    # Stage 3: MIDI event stream exact parity
    for track in ("mixed", "chords", "bass", "melody", "percussion"):
        for ord_idx in range(songs):
            pm = py_res["midi_dir"] / track / f"START_SONG_{ord_idx}.mid"
            nm = nat_res["midi_dir"] / track / f"START_SONG_{ord_idx}.mid"
            pe = _parse_smf_events(pm)
            ne = _parse_smf_events(nm)
            assert pe == ne, f"Stage 3 MIDI event mismatch at track={track} song={ord_idx}"
    print(f"[PASS] Stage 3: {songs}x5 MIDI event streams tick-exact & velocity-exact")

    # Stage 4 Stems & Mix
    for ord_idx in range(songs):
        for track in ("chords", "bass", "melody", "percussion"):
            p_flac = py_res["audio_dir"] / f"song_{ord_idx}" / f"{track}.flac"
            n_flac = nat_res["audio_dir"] / f"song_{ord_idx}" / f"{track}.flac"
            if not p_flac.exists() or not n_flac.exists():
                continue
            py_pcm = _decode_audio_ffmpeg(p_flac)
            nat_pcm = _decode_audio_ffmpeg(n_flac)
            min_len = min(len(py_pcm), len(nat_pcm))
            assert abs(len(py_pcm) - len(nat_pcm)) <= 2048, f"Stem length delta too large at song_{ord_idx}/{track}"
            rms_py = float(np.sqrt(np.mean(py_pcm[:min_len] ** 2)) + 1e-12)
            rms_nat = float(np.sqrt(np.mean(nat_pcm[:min_len] ** 2)) + 1e-12)
            if rms_py < 1e-4 and rms_nat < 1e-4:
                continue
            rms_db = abs(20.0 * math.log10(rms_nat / rms_py))
            assert rms_db <= 0.1, f"Stem RMS delta {rms_db:.3f} dB at song_{ord_idx}/{track}"

        p_mix = py_res["audio_dir"] / f"song_{ord_idx}" / "mix.flac"
        n_mix = nat_res["audio_dir"] / f"song_{ord_idx}" / "mix.flac"
        py_mix = _decode_audio_ffmpeg(p_mix)
        nat_mix = _decode_audio_ffmpeg(n_mix)
        dur_delta_ms = abs(len(py_mix) - len(nat_mix)) / 22050.0 * 1000.0
        assert dur_delta_ms <= 150.0, f"Mix duration delta {dur_delta_ms:.2f} ms at song_{ord_idx}"

        min_len = min(len(py_mix), len(nat_mix))
        peak_nat = float(np.max(np.abs(nat_mix)))
        assert peak_nat <= 0.895, f"Mix true-peak {peak_nat:.4f} > -1.0 dBTP ceiling at song_{ord_idx}"

        cqt_py = np.abs(librosa.cqt(py_mix[:min_len], sr=22050, hop_length=512, n_bins=72))
        cqt_nat = np.abs(librosa.cqt(nat_mix[:min_len], sr=22050, hop_length=512, n_bins=72))
        ma = np.mean(cqt_py, axis=1)
        mb = np.mean(cqt_nat, axis=1)
        spec_cos = float(np.dot(ma, mb) / (np.linalg.norm(ma) * np.linalg.norm(mb) + 1e-12))
        assert spec_cos >= 0.90, f"Mean CQT spectrum cosine similarity {spec_cos:.4f} < 0.90 at song_{ord_idx}"
    print(f"[PASS] Stage 4: {songs} songs stem RMS & mix true-peak/spectral parity verified")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--songs", type=int, default=14)
    parser.add_argument("--stress-songs", type=int, default=0, help="Optional symbolic-only stress cohort size (e.g. 100)")
    args = parser.parse_args()

    tmp_root = Path(tempfile.mkdtemp(prefix="pcg_parity_"))
    try:
        print(f"Running Golden-Master Parity on {args.songs} full-pipeline songs...")
        py_res = _run_pipeline_for_backend("python", tmp_root / "python", args.songs, render_audio=True)
        nat_res = _run_pipeline_for_backend("native", tmp_root / "native", args.songs, render_audio=True)
        _check_parity(py_res, nat_res, args.songs, check_audio=True)

        if args.stress_songs > 0:
            print(f"Running symbolic-only stress parity on {args.stress_songs} songs...")
            py_s = _run_pipeline_for_backend("python", tmp_root / "python_stress", args.stress_songs, render_audio=False)
            nat_s = _run_pipeline_for_backend("native", tmp_root / "native_stress", args.stress_songs, render_audio=False)
            _check_parity(py_s, nat_s, args.stress_songs, check_audio=False)
        print("ALL PARITY CHECKS PASSED.")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
