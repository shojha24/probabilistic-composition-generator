"""Unit, integration, and acceptance-gate tests for Spec 21:
V5 Zero-Shot Calibration, N-Frame Contrast, Markov-Preserving Macro-Structure & Timbral Realism.
"""
from __future__ import annotations

import math
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

from audio_render import _mix_flac
from chord_gen import ChordGenerator, GenParams, sample_markov_bridge
from melody_module import enumerate_melody_candidates
from percussion_module import PercussionModule
from sound_design import (
    REFERENCE_RENDER_PROFILE,
    SOUNDFONT_ATTRIBUTIONS,
    sample_amp_profile_for_ordinal,
    sample_codec_profile_for_ordinal,
    sample_noise_floor_for_ordinal,
    soundfont_asset_manifest,
)
from target_corpus_gen import generate_target_corpus
from tools.project_condition_corpus import build_parser
from voicing.engine import Engine
from voicing.types import Song
from voicing.voicers import pop_synth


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


def test_spec21_soundfont_attribution_registry_and_manifest(tmp_path):
    """Verify all active & historical SoundFonts are attributed in SOUNDFONT_ATTRIBUTIONS."""
    expected = {
        "MuseScore_General_Full.sf2",
        "FatBoy-v0.786.sf2",
        "GeneralUser_GS.sf2",
        "TimGM6mb.sf2",
        "Musyng_Kite.sf2",
        "FluidR3_GM.sf2",
    }
    assert expected <= set(SOUNDFONT_ATTRIBUTIONS)
    fake_sf = tmp_path / "FatBoy-v0.786.sf2"
    fake_sf.write_bytes(b"RIFF0000sfbk")
    manifest = soundfont_asset_manifest(fake_sf)
    assert "Chris Wadge" in manifest["author"]
    assert "Chris Wadge" in manifest["attribution"]
    assert manifest["source_url"].startswith("https://")


def test_spec21_percussion_n_segment_rest_policy():
    """Verify per-N-segment drum policy produces silent, sparse, and full N segments (~50/30/20)."""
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
    for seed in range(120):
        pm = PercussionModule(seed=seed, omission_probability=0.0, no_chord_rest_policy=True)
        tokens = pm.render(prog).split()[1:]
        # Middle bar (slots 16..32) is the N segment
        n_toks = tokens[16:32]
        if all(t == "Rs" for t in n_toks):
            modes["silent"] += 1
        elif any("BASS_DRUM" in t or "SNARE" in t for t in n_toks):
            modes["full"] += 1
        else:
            modes["sparse"] += 1
    assert 40 <= modes["silent"] <= 80, f"Unexpected silent count: {modes}"
    assert 20 <= modes["sparse"] <= 55, f"Unexpected sparse count: {modes}"
    assert 10 <= modes["full"] <= 40, f"Unexpected full count: {modes}"


def test_spec21_macro_structure_quotas_and_markov_bridge():
    """Verify G4/G5/G6/G8: macro-structured songs repeat sections, preserve exact quotas, and hit 5 power-chord share."""
    results = generate_target_corpus(
        events_by_genre={"pop_rock": 8_000, "jazz": 2_000},
        songs_by_genre={"pop_rock": 80, "jazz": 20},
        bimodal_natural_ratio=0.60,
        triad_target_scale=1.0,
        sustained_inversion_rate=0.02,
        no_chord_rate=0.045,
        macro_structure_rate=0.85,
        slice_inversions=True,
        random_tonic=True,
        random_bpm=True,
        seed=21001,
    )
    structured_songs = 0
    total_songs = 0
    pop_non_n = 0
    pop_five = 0
    for genre, songs in results.items():
        for song in songs:
            total_songs += 1
            sections = [ev.get("section") for ev in song if not ev.get("is_no_chord")]
            if any(s in ("verse", "chorus", "bridge") for s in sections):
                structured_songs += 1
            if genre == "pop_rock":
                for ev in song:
                    if not ev.get("is_no_chord"):
                        pop_non_n += 1
                        if ev.get("triad") == "5":
                            pop_five += 1

    struct_rate = structured_songs / total_songs
    assert 0.72 <= struct_rate <= 0.96, f"Macro-structure rate {struct_rate:.2%} outside target"
    five_share = pop_five / pop_non_n
    assert five_share >= 0.020, f"Pop/rock '5' power-chord share {five_share:.2%} < 2.0%"

    # Direct unit test of sample_markov_bridge
    import random
    cg = ChordGenerator("pop_rock", dist_dir="./distributions")
    stage1 = cg.stage1
    bridged = sample_markov_bridge("0_major", None, "0_major", stage1, GenParams(), random.Random(7))
    assert bridged is not None
    assert stage1["level1"]["counts"]["0_major"].get(bridged, 0) > 0
    assert stage1["level1"]["counts"][bridged].get("0_major", 0) > 0


def test_spec21_section_context_and_melodic_blue_notes():
    """Verify ChordEvent.section flows into Engine.ctx and weak/off-beat blue notes appear over plain triads."""
    prog = {
        "genre": "pop_rock",
        "tonic_pc": 0,
        "bpm": 120,
        "chords": [
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "seventh": "N", "duration_token": "q", "section": "verse"},
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "seventh": "N", "duration_token": "q", "section": "chorus"},
        ],
    }
    song = Song.from_dict(prog)
    assert song.chords[0].section == "verse"
    assert song.chords[1].section == "chorus"
    voiced = Engine(pop_synth.POLICY, {"seed": 42, "bass_module_active": True}).run(song)
    assert len(voiced) == 2 and all(v is not None for v in voiced)

    # Event 0 is beat 1 (strong): no blue_passing candidates
    cands_beat1 = enumerate_melody_candidates(prog, event_index=0)
    assert not any(c.pitch_source == "blue_passing" for c in cands_beat1)

    # Event 1 is beat 2 (medium) -> make a weak/off-beat event at sixteenth offset 2
    prog_weak = {
        "genre": "pop_rock",
        "tonic_pc": 0,
        "bpm": 120,
        "chords": [
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "seventh": "N", "duration_token": "q."},
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "seventh": "N", "duration_token": "q"},
        ],
    }
    cands_weak = enumerate_melody_candidates(prog_weak, event_index=1)
    blue_pcs = {(c.midi % 12) for c in cands_weak if c.pitch_source == "blue_passing" and c.midi is not None}
    assert blue_pcs == {10, 2, 5}, f"Expected b7/9/4 blue passing PCs, got {blue_pcs}"


def test_spec21_amp_profiles_codec_roundtrip_and_cpp_parity(tmp_path):
    """Verify all 4 amp profiles, real MP3/AAC codec round-trip, vintage_lofi, and C++ <-> FFmpeg parity."""
    amps = {sample_amp_profile_for_ordinal(42, i) for i in range(100)}
    assert amps == {"clean_crunch", "classic_rock", "high_gain_metal", "acoustic_dry"}
    codecs = {sample_codec_profile_for_ordinal(42, i) for i in range(200)}
    assert "clean" in codecs and "vintage_lofi" in codecs
    assert any(c.startswith("mp3_") for c in codecs)
    assert any(c.startswith("aac_") for c in codecs)

    args = build_parser().parse_args(["--canonical", "c.txt", "--out-dir", "o"])
    assert args.codec_aug is True

    sr = 22050
    t = np.arange(sr, dtype=np.float32) / sr
    sig = (0.25 * np.sin(2 * np.pi * 220 * t) + 0.15 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    wav_path = tmp_path / "chords.wav"
    _write_wav(wav_path, sig, sr)

    from pcg_backend import backend_override

    # 1. Parity across all 4 amp profiles + vintage_lofi
    for amp in ("clean_crunch", "classic_rock", "high_gain_metal", "acoustic_dry"):
        f_nat = tmp_path / f"nat_{amp}.flac"
        f_py = tmp_path / f"py_{amp}.flac"
        kw = dict(
            production_fx=True,
            power_chord_distortion=True,
            amp_profile=amp,
            codec_profile="vintage_lofi" if amp == "clean_crunch" else "clean",
            noise_floor_db=-52.0,
            noise_floor_type="pink",
            noise_seed=123,
            temp_dir=tmp_path,
        )
        with backend_override("native"):
            _mix_flac("ffmpeg", [("chords", wav_path)], f_nat, REFERENCE_RENDER_PROFILE, **kw)
        with backend_override("python"):
            _mix_flac("ffmpeg", [("chords", wav_path)], f_py, REFERENCE_RENDER_PROFILE, **kw)
        a_nat = _read_flac_mono(f_nat, sr)
        a_py = _read_flac_mono(f_py, sr)
        rms_nat = 20.0 * math.log10(max(float(np.sqrt(np.mean(a_nat ** 2))), 1e-12))
        rms_py = 20.0 * math.log10(max(float(np.sqrt(np.mean(a_py ** 2))), 1e-12))
        assert abs(rms_nat - rms_py) < 1.0, f"Amp {amp}: native {rms_nat:.2f} vs python {rms_py:.2f}"

    # 2. Real MP3 and AAC round-trip produces valid FLAC audio
    for cprof in ("mp3_128", "aac_128"):
        out_f = tmp_path / f"rt_{cprof}.flac"
        with backend_override("native"):
            _mix_flac(
                "ffmpeg",
                [("chords", wav_path)],
                out_f,
                REFERENCE_RENDER_PROFILE,
                production_fx=True,
                codec_profile=cprof,
                temp_dir=tmp_path,
            )
        audio = _read_flac_mono(out_f, sr)
        assert len(audio) > sr // 2
        rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(audio ** 2))), 1e-12))
        assert -30.0 <= rms_db <= -10.0
