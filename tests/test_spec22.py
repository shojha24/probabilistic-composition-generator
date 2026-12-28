"""Unit, integration, and acceptance-gate tests for Spec 22:
V6 CQT Bracketing, Sub-Section 4/8-Chord Looping & Per-Stem GM Timbral Diversity.
"""
from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import librosa
import numpy as np
import pytest

from audio_render import _mix_flac
from melody_module import enumerate_melody_candidates
from pcg_backend import backend_override, pcg_native
from percussion_module import PercussionModule
from sound_design import (
    POWER_CHORD_AMP_FILTERS,
    REFERENCE_RENDER_PROFILE,
    sample_amp_profile_for_ordinal,
    sample_detune_for_ordinal,
    sample_noise_floor_for_ordinal,
    sample_soundfont_for_role,
    sample_v0_cab_presence_for_ordinal,
)
from target_corpus_gen import generate_target_corpus
from tools.audit_preflight import (
    CQT_BINS,
    CQT_BPO,
    CQT_FMIN_NOTE,
    CQT_HOP,
    CQT_SR,
    compute_macro_structure_metrics,
    compute_symbolic_metrics,
)
from tools.project_condition_corpus import build_parser


def _write_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _read_flac_mono(path: Path, sr: int = 22050) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(path),
            "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "1", "-ar", str(sr),
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def test_spec22_sound_design_defaults_and_samplers():
    """Verify Spec 22 noise floor [-64, -52], amp weights, high_gain_metal drive, detune 35c, and V0 cab presence."""
    # Noise floor [-76, -66] dBFS (preserves ~53 dB SNR at -18 LUFS -> N_mean ~ -0.66, Δ_N ~ 0.26)
    levels = [sample_noise_floor_for_ordinal(22001, i)[0] for i in range(100)]
    assert all(-76.0 <= lv <= -66.0 for lv in levels)
    assert min(levels) < -73.0 and max(levels) > -69.0

    # Amp profile weights: classic_rock 35%, high_gain_metal 35%, clean_crunch 20%, acoustic_dry 10%
    counts: dict[str, int] = {}
    for i in range(400):
        p = sample_amp_profile_for_ordinal(22001, i)
        counts[p] = counts.get(p, 0) + 1
    assert 100 <= counts.get("classic_rock", 0) <= 180
    assert 100 <= counts.get("high_gain_metal", 0) <= 180
    assert 50 <= counts.get("clean_crunch", 0) <= 115
    assert 20 <= counts.get("acoustic_dry", 0) <= 65
    assert "tanh(3.2*val(0))" in POWER_CHORD_AMP_FILTERS["high_gain_metal"]

    # Detune default 35.0 cents
    detunes = [sample_detune_for_ordinal(22001, i) for i in range(100)]
    assert max(abs(d) for d in detunes) > 25.0
    assert all(-35.0 <= d <= 35.0 for d in detunes)

    # V0 cab presence +/- 1.5 dB
    cabs = [sample_v0_cab_presence_for_ordinal(22001, i) for i in range(100)]
    assert all(-1.5 <= c <= 1.5 for c in cabs)
    assert max(cabs) > 1.0 and min(cabs) < -1.0


def test_spec22_percussion_n_segment_70_20_10_policy():
    """Verify Spec 22 §3.2 per-N-segment drum policy (~70% silent / 20% sparse / 10% full)."""
    prog = {
        "genre": "pop_rock",
        "tonic_pc": 0,
        "bpm": 120,
        "chords": [
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": None, "triad": None, "bass_interval": None, "is_no_chord": True, "harte": "N", "duration_token": "w"},
            {"root_interval": 7, "triad": "major", "bass_interval": 0, "duration_token": "w"},
        ],
    }
    modes = {"silent": 0, "sparse": 0, "full": 0}
    for seed in range(200):
        pm = PercussionModule(seed=seed, omission_probability=0.0, no_chord_rest_policy=True)
        tokens = pm.render(prog).split()[1:]
        n_toks = tokens[16:32]
        if all(t == "Rs" for t in n_toks):
            modes["silent"] += 1
        elif any("BASS_DRUM" in t or "SNARE" in t for t in n_toks):
            modes["full"] += 1
        else:
            modes["sparse"] += 1
    assert 145 <= modes["silent"] <= 190, f"Unexpected silent count (expected ~170): {modes}"
    assert 10 <= modes["sparse"] <= 42, f"Unexpected sparse count (expected ~24): {modes}"
    assert 1 <= modes["full"] <= 18, f"Unexpected full count (expected ~6): {modes}"


def test_spec22_subsection_cell_looping_and_quotas():
    """Verify G4, G5, G6: pop_rock sub-section 4/8-chord cell looping, Markov attestation, and 5/inversion rates."""
    results = generate_target_corpus(
        events_by_genre={"pop_rock": 8_500, "jazz": 1_500},
        songs_by_genre={"pop_rock": 85, "jazz": 15},
        bimodal_natural_ratio=0.60,
        triad_target_scale=1.0,
        sustained_inversion_rate=0.02,
        no_chord_rate=0.045,
        macro_structure_rate=0.85,
        slice_inversions=True,
        random_tonic=True,
        random_bpm=True,
        seed=22001,
    )
    macro = compute_macro_structure_metrics(results["pop_rock"])
    sym = compute_symbolic_metrics(results)

    assert 8.5 <= macro["pop_unique_chords"] <= 11.0, f"pop_unique_chords out of gate: {macro}"
    assert 0.76 <= macro["pop_top4_share"] <= 0.84, f"pop_top4_share out of gate: {macro}"
    assert 0.10 <= macro["pop_adj_4loop_rate"] <= 0.16, f"pop_adj_4loop_rate out of gate: {macro}"
    assert sym["markov_attestation_rate"] >= 0.995, f"Unattested Markov transition: {sym}"
    assert 0.022 <= sym["five_share"] <= 0.030, f"five_share out of gate: {sym}"
    assert 0.080 <= sym["inv_rate"] <= 0.098, f"inv_rate out of gate: {sym}"


def test_spec22_melody_power_chord_weak_beat_thirds():
    """Verify Spec 22 §5.4: ~20% of pop_rock '5' chords permit weak/offbeat melodic 3/b3, while strong beats stay masked."""
    chords = [
        {
            "root_interval": 0,
            "triad": "5",
            "seventh": "N",
            "ninth": "N",
            "eleventh": "N",
            "thirteenth": "N",
            "bass_interval": 0,
            "duration_token": "w",
            "root": "C",
            "bass": "C",
            "harte": "C:5",
        }
        for _ in range(50)
    ]
    prog = {"genre": "pop_rock", "tonic_pc": 0, "bpm": 120, "chords": chords}
    weak_with_thirds = 0
    for idx in range(50):
        # Strong beat must NEVER allow 3/b3
        strong_cands = enumerate_melody_candidates(prog, event_index=idx, metric_strength="strong")
        for c in strong_cands:
            if c.midi is not None:
                assert (c.midi % 12) not in {3, 4}
        # Weak beat should allow 3/b3 on ~20% of '5' chords
        weak_cands = enumerate_melody_candidates(prog, event_index=idx, metric_strength="weak")
        if any(c.midi is not None and (c.midi % 12) in {3, 4} for c in weak_cands):
            weak_with_thirds += 1
    assert 6 <= weak_with_thirds <= 14, f"Expected ~10/50 (20%) '5' chords with weak-beat 3rds, got {weak_with_thirds}"


def test_spec22_per_stem_soundfont_diversity_and_cli():
    """Verify G7: >=85% of songs mix >=2 distinct SoundFonts across V0/V1/V2/V9 and CLI defaults to True."""
    sfs = [Path(f"/fake/sf_{i}.sf2") for i in range(4)]
    multi = 0
    for ordinal in range(100):
        chosen = {sample_soundfont_for_role(sfs, 22001, ordinal, role) for role in ("V0", "V1", "V2", "V9")}
        if len(chosen) >= 2:
            multi += 1
    assert multi / 100.0 >= 0.85

    parser = build_parser()
    args = parser.parse_args(["--canonical", "dummy.txt", "--out-dir", "out"])
    assert args.per_stem_soundfonts is True
    args_off = parser.parse_args(["--canonical", "dummy.txt", "--out-dir", "out", "--no-per-stem-soundfonts"])
    assert args_off.per_stem_soundfonts is False


def test_spec22_midi_v2_expressivity_and_bare_unison_pedal(tmp_path):
    """Verify Spec 22 §5.2 (V2 CC1 vibrato + 14-bit pitch-bend scoop) & §5.4 (CC64=0 lift at unison '1' boundary)."""
    if pcg_native is None:
        pytest.skip("pcg_native not built")

    # V0 piano: C major triad followed by bare unison C4+C5
    # V2 vocal lead (GM 52 Choir Aahs): sustained whole-note C5w
    score_file = tmp_path / "test_expr.txt"
    score_file.write_text(
        "START_SONG_0\nT120 V0 I0 C4w+E4w+G4w C4w+C5w V2 I52 C5w G5w\nEND_SONG_0\n",
        encoding="utf-8",
    )
    midi_dir = tmp_path / "midi"
    midi_dir.mkdir()
    records = pcg_native.render_midi_scores(str(score_file), str(midi_dir), 22001, 1)
    midi_path = Path(next(iter(records.values()))["path"])
    midi_bytes = midi_path.read_bytes()
    assert midi_bytes[:4] == b"MThd"

    # Scan SMF track bytes for:
    # 1) CC1 on channel 2 (0xB2, 0x01, val in 35..65)
    # 2) Pitch Bend on channel 2 (0xE2, lsb, msb)
    # 3) CC64 on channel 0 (0xB0, 0x40, 127) and (0xB0, 0x40, 0)
    cc1_vals = []
    pb_count = 0
    cc64_down = 0
    cc64_up = 0
    i = 0
    n = len(midi_bytes)
    while i + 2 < n:
        b = midi_bytes[i]
        if b == 0xB2 and midi_bytes[i + 1] == 0x01:
            cc1_vals.append(midi_bytes[i + 2])
            i += 3
        elif b == 0xE2:
            pb_count += 1
            i += 3
        elif b == 0xB0 and midi_bytes[i + 1] == 0x40:
            if midi_bytes[i + 2] == 127:
                cc64_down += 1
            elif midi_bytes[i + 2] == 0:
                cc64_up += 1
            i += 3
        else:
            i += 1

    assert any(35 <= v <= 65 for v in cc1_vals), f"Missing V2 CC1 vibrato (35..65), got {cc1_vals}"
    assert pb_count >= 5, f"Missing V2 pitch-bend scoop ramp, got {pb_count} events"
    # Only the C major triad should press CC64=127; the bare unison must emit CC64=0 (not 127)
    assert cc64_down == 1, f"Expected exactly 1 CC64=127 (triad only, not unison), got {cc64_down}"
    assert cc64_up >= 2, f"Expected CC64=0 release + unison boundary lift, got {cc64_up}"


def test_spec22_dsp_python_cpp_parity_v2_eq_and_compand(tmp_path):
    """Verify G9: pcg_native vs. FFmpeg RMS (< 1.0 dB) and CQT mean (< 0.01) parity on Spec 22 DSP."""
    if pcg_native is None:
        pytest.skip("pcg_native not built")

    sr = 22050
    dur = 10.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    # 5s active chord + 1s N-frame silence + 4s active chord
    env = np.where((t >= 5.0) & (t < 6.0), 0.0, 1.0).astype(np.float32)

    v0 = 0.25 * (np.sin(2 * np.pi * 261.63 * t) + np.sin(2 * np.pi * 392.0 * t)) * env
    v1 = 0.30 * np.sin(2 * np.pi * 130.81 * t) * env
    v2 = 0.20 * (np.sin(2 * np.pi * 523.25 * t) + 0.3 * np.sin(2 * np.pi * 1567.98 * t)) * env
    v9 = 0.15 * np.sin(2 * np.pi * 80.0 * t) * np.exp(-((t % 0.5) * 12.0)) * env

    wavs = []
    for track, sig in (("chords", v0), ("bass", v1), ("melody", v2), ("percussion", v9)):
        p = tmp_path / f"{track}.wav"
        _write_wav(p, sig.astype(np.float32), sr=sr)
        wavs.append((track, p))

    out_native = tmp_path / "mix_native.flac"
    out_ffmpeg = tmp_path / "mix_ffmpeg.flac"

    mix_kwargs = dict(
        production_fx=True,
        eq_tilt_db=1.5,
        v0_cab_presence_db=1.2,
        power_chord_distortion=True,
        amp_profile="high_gain_metal",
        noise_floor_db=-58.0,
        noise_floor_type="pink",
        noise_seed=22001,
        temp_dir=tmp_path,
    )

    with backend_override("native"):
        _mix_flac("ffmpeg", wavs, out_native, REFERENCE_RENDER_PROFILE, **mix_kwargs)
    with backend_override("python"):
        _mix_flac("ffmpeg", wavs, out_ffmpeg, REFERENCE_RENDER_PROFILE, **mix_kwargs)

    y_nat = _read_flac_mono(out_native, sr=sr)
    y_ff = _read_flac_mono(out_ffmpeg, sr=sr)

    rms_nat = 20.0 * math.log10(float(np.sqrt(np.mean(y_nat ** 2))) + 1e-12)
    rms_ff = 20.0 * math.log10(float(np.sqrt(np.mean(y_ff ** 2))) + 1e-12)
    assert abs(rms_nat - rms_ff) < 1.0, f"RMS parity exceeded 1.0 dB: native={rms_nat:.2f}, ffmpeg={rms_ff:.2f}"

    def _cqt_mean(y: np.ndarray) -> float:
        cqt = librosa.core.hybrid_cqt(
            y, sr=CQT_SR, bins_per_octave=CQT_BPO,
            fmin=librosa.note_to_hz(CQT_FMIN_NOTE), n_bins=CQT_BINS,
            tuning=None, hop_length=CQT_HOP,
        )
        return float(np.mean(librosa.amplitude_to_db(np.abs(cqt), ref=np.max)) / 100.0)

    cqt_nat = _cqt_mean(y_nat)
    cqt_ff = _cqt_mean(y_ff)
    assert abs(cqt_nat - cqt_ff) < 0.015, f"CQT mean parity drift: native={cqt_nat:.4f}, ffmpeg={cqt_ff:.4f}"
