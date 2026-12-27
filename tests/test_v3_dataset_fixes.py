"""Regression & pre-flight gate tests for v3 dataset fixes (P0-P2)."""
from __future__ import annotations

import math
import tempfile
import wave
from pathlib import Path

import pytest

from bass_module import BassModule
from melody_module import enumerate_melody_candidates, filter_melody_pitch_candidates
from sound_design import REFERENCE_RENDER_PROFILE
from target_corpus_gen import generate_target_corpus


def test_v3_preflight_corpus_distribution_gates():
    """Verify a 200-song v3 corpus meets Section 2.6 pre-flight quantitative gates."""
    results = generate_target_corpus(
        events_by_genre={"pop_rock": 17_000, "jazz": 3_000},
        songs_by_genre={"pop_rock": 170, "jazz": 30},
        bimodal_natural_ratio=0.60,
        triad_target_scale=1.0,
        sustained_inversion_rate=0.02,
        no_chord_rate=0.045,
        slice_inversions=True,
        random_tonic=True,
        random_bpm=True,
        random_bpm_range=(60, 180),
        seed=15001,
    )

    exotic_set = {1, 6, 8, 9, 11}
    total_dur = 0.0
    non_n_dur = 0.0
    n_dur = 0.0
    inv_dur = 0.0
    exotic_dur = 0.0
    maj_dur = 0.0
    maj_b7_dur = 0.0
    triad_durs: dict[str, float] = {}
    n_seg_durs: list[float] = []
    chord_seg_durs: list[float] = []

    for songs in results.values():
        for song in songs:
            # Merge adjacent identical Harte labels into segments (matching HDF5 frame evaluation)
            seg_harte = None
            seg_dur = 0.0
            for ev in song:
                dur = float(ev["duration_seconds"])
                total_dur += dur
                harte = ev["harte"]
                if harte == seg_harte:
                    seg_dur += dur
                else:
                    if seg_harte is not None:
                        chord_seg_durs.append(seg_dur)
                        if seg_harte == "N":
                            n_seg_durs.append(seg_dur)
                    seg_harte = harte
                    seg_dur = dur

                if ev.get("is_no_chord"):
                    n_dur += dur
                else:
                    non_n_dur += dur
                    triad = ev["triad"]
                    triad_durs[triad] = triad_durs.get(triad, 0.0) + dur
                    bi = ev.get("bass_interval", 0) or 0
                    if bi != 0:
                        inv_dur += dur
                        if bi in exotic_set:
                            exotic_dur += dur
                    if triad == "major":
                        maj_dur += dur
                        if ev.get("seventh") == "b7":
                            maj_b7_dur += dur
            if seg_harte is not None:
                chord_seg_durs.append(seg_dur)
                if seg_harte == "N":
                    n_seg_durs.append(seg_dur)

    inv_rate = inv_dur / non_n_dur
    exotic_rate = exotic_dur / non_n_dur
    n_share = n_dur / total_dur
    n_mean_dur = sum(n_seg_durs) / len(n_seg_durs)
    p_b7_given_maj = maj_b7_dur / maj_dur
    sus2_share = triad_durs.get("sus2", 0.0) / total_dur
    dim_share = triad_durs.get("diminished", 0.0) / total_dur
    aug_share = triad_durs.get("augmented", 0.0) / total_dur
    mean_chord_dur = sum(chord_seg_durs) / len(chord_seg_durs)

    assert 0.08 <= inv_rate <= 0.115, f"Inversion rate {inv_rate:.2%} outside [8%, 11.5%]"
    assert exotic_rate < 0.006, f"Exotic bass rate {exotic_rate:.2%} >= 0.6%"
    assert 0.040 <= n_share <= 0.055, f"No-chord share {n_share:.2%} outside [4.0%, 5.5%]"
    assert 3.0 <= n_mean_dur <= 5.2, f"No-chord mean seg dur {n_mean_dur:.2f}s outside [3.0s, 5.2s]"
    assert 0.14 <= p_b7_given_maj <= 0.20, f"P(b7|maj) = {p_b7_given_maj:.2%} outside [14%, 20%]"
    assert sus2_share < 0.015, f"sus2 share {sus2_share:.2%} >= 1.5%"
    assert dim_share < 0.020, f"dim share {dim_share:.2%} >= 2.0%"
    assert aug_share < 0.008, f"aug share {aug_share:.2%} >= 0.8%"
    assert 2.00 <= mean_chord_dur <= 2.35, f"Mean chord dur {mean_chord_dur:.2f}s outside [2.00s, 2.35s]"


def test_v3_unison_and_power_chord_bass_and_melody_purity():
    """Verify '1' (unison) never emits 3rd/5th/approach in bass or non-root in melody."""
    prog = {
        "genre": "jazz",
        "tonic_pc": 0,
        "bpm": 120,
        "chords": [
            {
                "root_interval": 0,
                "triad": "1",
                "seventh": "N",
                "ninth": "N",
                "eleventh": "N",
                "thirteenth": "N",
                "bass_interval": 0,
                "duration_token": "w",
                "root": "C",
                "bass": "C",
                "harte": "C:1",
            },
            {
                "root_interval": 7,
                "triad": "5",
                "seventh": "N",
                "ninth": "N",
                "eleventh": "N",
                "thirteenth": "N",
                "bass_interval": 0,
                "duration_token": "w",
                "root": "G",
                "bass": "G",
                "harte": "G:5",
            },
        ],
    }

    for seed in range(30):
        bass_tokens = BassModule(seed=seed).render(prog).split()[2:]
        # First chord C:1 must be a single whole-note C (no walking 3rd/5th/approach)
        b0 = bass_tokens[0].split("a")[0]
        assert b0.startswith("C") and b0.endswith("w"), (
            f"Seed {seed}: C:1 bass emitted non-pedal token {bass_tokens[0]}"
        )
        # Second chord G:5 must only contain G or D (never B/Bb/approach)
        for tok in bass_tokens[1:]:
            assert tok[0] in ("G", "D") and tok[1] not in ("#", "b"), (
                f"Seed {seed}: G:5 bass emitted forbidden pitch {tok}"
            )

    # Melody over C:1 must strictly be root pitch class C (0)
    filtered = filter_melody_pitch_candidates([60, 62, 64, 65, 67, 69, 71, 72], triad="1", root_pc=0)
    assert filtered == [60, 72]

    cands = enumerate_melody_candidates(prog, event_index=0)
    for c in cands:
        if c.midi is not None:
            assert (c.midi % 12) == 0, f"C:1 melody candidate leaked non-root pitch {c.midi}"


def test_v3_native_dsp_mix_parity_smoke(tmp_path):
    """Verify rebuilt pcg_native mix_wav_paths_and_encode_flac runs cleanly with v3 DSP."""
    import pcg_native

    sr = 22050
    n = sr // 4
    wav_path = tmp_path / "chords.wav"
    samples = bytearray()
    for i in range(n):
        val = int(math.sin(2.0 * math.pi * 440.0 * i / sr) * 14000)
        samples.extend(val.to_bytes(2, byteorder="little", signed=True))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples)

    out_flac = tmp_path / "mix.flac"
    res = pcg_native.mix_wav_paths_and_encode_flac(
        [("chords", str(wav_path))],
        str(out_flac),
        sr,
        16,
        1,
        dict(REFERENCE_RENDER_PROFILE["role_gains_db"]),
        -18.0,
        -1.0,
        "studio",
        0.0,
        True,
        1.5,
        False,
    )
    assert out_flac.is_file() and out_flac.stat().st_size > 200
    assert res["sha256"]
