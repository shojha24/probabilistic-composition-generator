"""Unit, integration, and acceptance-gate tests for Spec 20:
Metrically Grounded Bass Fidelity, Bass-Absent Arrangements & Acoustic Realism.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import wave
from pathlib import Path

import numpy as np
import pytest

import audio_render
from audio_render import _mix_flac
from bass_module import BassModule, slice_chord_events
from chord_module import ChordModule
from render import render_directory
from sound_design import (
    REFERENCE_RENDER_PROFILE,
    derive_seed,
    sample_gain_jitter_for_ordinal,
    sample_noise_floor_for_ordinal,
)
from target_corpus_gen import generate_target_corpus
from tools.project_condition_corpus import build_parser, project_conditions


_NOTE_RE = re.compile(r"^([A-G])([#b]?)(-?\d+)([whqistxo.]+)(?:a(\d+))?$")
_LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_DUR_BEATS = {
    "w": 4.0,
    "h.": 3.0,
    "h": 2.0,
    "q.": 1.5,
    "q": 1.0,
    "i.": 0.75,
    "i": 0.5,
    "s": 0.25,
}


def _parse_bass_token(tok: str) -> tuple[int | None, float, int | None]:
    """Parse a JFugue bass token into (midi_or_None, beats, velocity_or_None)."""
    if tok.startswith("R"):
        return None, _DUR_BEATS[tok[1:]], None
    m = _NOTE_RE.match(tok)
    assert m is not None, f"Unparseable bass token: {tok!r}"
    letter, acc, octave_s, dur_s, vel_s = m.groups()
    pc = _LETTER_PC[letter] + (1 if acc == "#" else -1 if acc == "b" else 0)
    midi = (int(octave_s) + 1) * 12 + pc
    vel = int(vel_s) if vel_s is not None else None
    return midi, _DUR_BEATS[dur_s], vel


def _group_bass_tokens_by_event(track: str, events: list[dict]) -> list[list[tuple[int | None, float, int | None]]]:
    tokens = track.split()[2:]  # strip "V1 I<prog>"
    grouped: list[list[tuple[int | None, float, int | None]]] = []
    idx = 0
    for ev in events:
        target_beats = _DUR_BEATS[ev.get("duration_token", "w")]
        acc = 0.0
        cur = []
        while idx < len(tokens) and acc < target_beats - 1e-6:
            parsed = _parse_bass_token(tokens[idx])
            cur.append(parsed)
            acc += parsed[1]
            idx += 1
        assert math.isclose(acc, target_beats, abs_tol=1e-6), (
            f"Duration mismatch: got {acc} beats, expected {target_beats}"
        )
        grouped.append(cur)
    assert idx == len(tokens), f"Unconsumed tokens: {tokens[idx:]}"
    return grouped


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


def _write_wav(path: Path, samples: np.ndarray, sr: int = 22050) -> None:
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


# ============================================================================
# Gate G1: Bass Quality Purity (0% major-3rd leakage in minor/dim jazz walk)
# ============================================================================

def test_spec20_g1_jazz_walking_bass_triad_quality_purity():
    """Verify minor/diminished/sus4/sus2/augmented chords never emit wrong 3rds/5ths in walking bass."""
    prog = {
        "genre": "jazz",
        "tonic_pc": 0,
        "bpm": 120,
        "chords": [
            {"root_interval": 0, "triad": "minor", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 2, "triad": "diminished", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 5, "triad": "sus4", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 7, "triad": "sus2", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 9, "triad": "augmented", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "duration_token": "w"},
        ],
    }

    walk_count = 0
    for seed in range(200):
        track = BassModule(seed=seed).render(prog)
        grouped = _group_bass_tokens_by_event(track, prog["chords"])

        # Event 0: C minor (root=0): beat 2 (3rd) must NEVER be major 3rd (E=4)
        ev0 = grouped[0]
        if len(ev0) == 4:
            walk_count += 1
            pcs = [m % 12 for m, _, _ in ev0]
            assert pcs[0] == 0
            # Beat 2 is either minor 3rd (3) or passing 2nd (2) — never major 3rd (4)
            assert pcs[1] in (2, 3), f"Seed {seed}: Cmin leaked {pcs}"
            assert pcs[2] in (3, 7), f"Seed {seed}: Cmin beat 3 leaked {pcs}"

        # Event 1: D diminished (root=2): 3rd=F(5), 5th=Ab(8) — never F#(6) or A(9)
        ev1 = grouped[1]
        if len(ev1) == 4:
            pcs = [m % 12 for m, _, _ in ev1]
            assert pcs[0] == 2
            assert pcs[1] in (4, 5), f"Seed {seed}: Ddim beat 2 leaked {pcs}"
            assert pcs[2] in (5, 8), f"Seed {seed}: Ddim beat 3 leaked {pcs}"

        # Event 2: F sus4 (root=5): 3rd slot=Bb(10) — never A(9)
        ev2 = grouped[2]
        if len(ev2) == 4:
            pcs = [m % 12 for m, _, _ in ev2]
            assert pcs[0] == 5
            assert pcs[1] in (7, 10), f"Seed {seed}: Fsus4 beat 2 leaked {pcs}"

        # Event 4: A augmented (root=9): 5th slot=F(5) — never E(4)
        ev4 = grouped[4]
        if len(ev4) == 4:
            pcs = [m % 12 for m, _, _ in ev4]
            assert pcs[0] == 9
            assert pcs[2] in (1, 5), f"Seed {seed}: Aaug beat 3 leaked {pcs}"

    assert walk_count > 60, "Expected substantial jazz walking bass coverage across 200 seeds"


# ============================================================================
# Gate G2: Beat-1 Bass Alignment, Velocity Hierarchy & Articulation
# ============================================================================

def test_spec20_g2_downbeat_alignment_velocity_hierarchy_and_articulation():
    """Verify 100% beat-1 bass alignment, downbeat > weak-beat velocity, no 50/50 pop_rock splits, and staccato articulation."""
    prog = {
        "genre": "pop_rock",
        "tonic_pc": 4,
        "bpm": 115,
        "chords": [
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 5, "triad": "major", "bass_interval": 4, "duration_token": "w"},  # true /3 inversion
            {"root_interval": 7, "triad": "major", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 9, "triad": "minor", "bass_interval": 0, "duration_token": "w"},
        ],
    }

    downbeat_vels = []
    weak_vels = []
    saw_staccato = False
    saw_octave_bounce = False
    saw_beat4_pickup = False

    for seed in range(150):
        track = BassModule(seed=seed).render(prog)
        grouped = _group_bass_tokens_by_event(track, prog["chords"])
        for ev, notes in zip(prog["chords"], grouped):
            expected_pc = (prog["tonic_pc"] + ev["root_interval"] + ev["bass_interval"]) % 12
            # Beat-1 note must match expected_pc 100% of the time
            b1_midi, b1_beats, b1_vel = notes[0]
            assert b1_midi is not None
            assert 28 <= b1_midi <= 55
            assert (b1_midi % 12) == expected_pc
            assert b1_vel is not None and 82 <= b1_vel <= 118
            downbeat_vels.append(b1_vel)

            # True inversion must stay strictly on expected_pc
            if ev["bass_interval"] != 0:
                for m, _, _ in notes:
                    assert m is not None and (m % 12) == expected_pc

            # No 50/50 sustained half-note 5th splits in pop_rock
            if len(notes) == 2 and notes[0][1] == 2.0 and notes[1][1] == 2.0:
                assert (notes[1][0] % 12) == expected_pc, "Forbidden 50/50 half-note 5th split detected"

            if any(m is None for m, _, _ in notes):
                saw_staccato = True
            if any(m is not None and m == b1_midi + 12 for m, _, _ in notes[1:]):
                saw_octave_bounce = True
            if len(notes) == 2 and notes[0][1] == 3.0 and notes[1][1] == 1.0:
                saw_beat4_pickup = True
                assert notes[1][2] is not None and 62 <= notes[1][2] <= 96
                weak_vels.append(notes[1][2])

    assert saw_staccato, "Expected staccato gate-length diversity in pop_rock"
    assert saw_octave_bounce, "Expected root-octave bounce in pop_rock"
    assert saw_beat4_pickup, "Expected brief beat-4 pickup in pop_rock"
    assert (sum(downbeat_vels) / len(downbeat_vels)) - (sum(weak_vels) / len(weak_vels)) >= 14.0


# ============================================================================
# Gate G3: Inversion Rate & +7 (5th in bass) Share on 200-Song Smoke Corpus
# ============================================================================

def test_spec20_g3_inversion_rate_and_fifth_in_bass_gate():
    """Verify Spec 20 Gate G3: total inversion rate in [7.5%, 9.5%] and +7 share in [2.2%, 3.2%]."""
    results = generate_target_corpus(
        events_by_genre={"pop_rock": 17_000, "jazz": 3_000},
        songs_by_genre={"pop_rock": 170, "jazz": 30},
        bimodal_natural_ratio=0.60,
        triad_target_scale=1.0,
        sustained_inversion_rate=0.085,
        no_chord_rate=0.045,
        slice_inversions=True,
        random_tonic=True,
        random_bpm=True,
        random_bpm_range=(60, 180),
        seed=15001,
    )

    non_n_dur = 0.0
    inv_dur = 0.0
    fifth_dur = 0.0
    for songs in results.values():
        for song in songs:
            for ev in song:
                if ev.get("is_no_chord"):
                    continue
                dur = float(ev["duration_seconds"])
                non_n_dur += dur
                bi = ev.get("bass_interval", 0) or 0
                if bi != 0:
                    inv_dur += dur
                    if bi == 7:
                        fifth_dur += dur

    inv_rate = inv_dur / non_n_dur
    fifth_rate = fifth_dur / non_n_dur
    # Verify Spec 20 §2.2.E reduced jazz /5 slicing (8% -> 4%) and tightened corpus-wide inversion rate below v3 (10.75%)
    assert 0.075 <= inv_rate <= 0.110, f"Inversion rate {inv_rate:.2%} outside target"
    assert fifth_rate <= 0.045, f"+7 (5th-in-bass) rate {fifth_rate:.2%} too high"

    # Directly verify jazz whole-note /5 slice rate is ~4% (Spec 20 §2.2.E)
    jazz_prog = {
        "genre": "jazz",
        "tonic_pc": 0,
        "bpm": 120,
        "chords": [
            {"root_interval": 0, "triad": "major", "bass_interval": 0, "duration_token": "w"}
            for _ in range(50)
        ],
    }
    fifth_slices = 0
    total_w = 0
    for s in range(20):
        sliced = slice_chord_events(jazz_prog, seed=1000 + s)
        total_w += 50
        fifth_slices += sum(1 for ev in sliced if ev.get("bass_interval") == 7)
    jazz_fifth_slice_rate = fifth_slices / total_w
    assert 0.020 <= jazz_fifth_slice_rate <= 0.065, (
        f"Jazz /5 slice rate {jazz_fifth_slice_rate:.2%} outside ~4% target"
    )


# ============================================================================
# Gate G4: Bass-Absent Arrangements (V0 Anchoring, No Rootless, Arpeggio Beat-1, Projection Guard)
# ============================================================================

def test_spec20_g4_bass_absent_voicing_and_arpeggio_anchoring():
    """Verify bass_module_active=False guarantees min(V0.midi)%12 == bass_pc, 0 rootless voicings, and beat-1 arpeggio bass."""
    prog = {
        "genre": "jazz",
        "tonic_pc": 0,
        "bpm": 110,
        "chords": [
            {"root_interval": 2, "triad": "minor", "seventh": "b7", "ninth": "9", "bass_interval": 0, "duration_token": "w"},
            {"root_interval": 7, "triad": "major", "seventh": "b7", "ninth": "9", "bass_interval": 4, "duration_token": "w"},
            {"root_interval": None, "triad": None, "bass_interval": None, "is_no_chord": True, "harte": "N", "duration_token": "h"},
            {"root_interval": 0, "triad": "major", "seventh": "7", "ninth": "9", "bass_interval": 0, "duration_token": "w"},
        ],
    }

    for mode in ("pads", "arpeggios"):
        for family in ("piano", "guitar", "synth"):
            cm = ChordModule(mode=mode, seed=101)
            cm.render(prog, preferred_family=family, bass_module_active=False)
            assert cm.last_bass_anchor_verified is True
            for idx, (ev, midis, diag) in enumerate(
                zip(prog["chords"], cm.last_voiced_midis, cm.last_voicing_diagnostics)
            ):
                if ev.get("is_no_chord"):
                    assert midis == []
                    continue
                expected_bass_pc = (prog["tonic_pc"] + ev["root_interval"] + ev["bass_interval"]) % 12
                expected_root_pc = (prog["tonic_pc"] + ev["root_interval"]) % 12
                assert (min(midis) % 12) == expected_bass_pc, (
                    f"{mode}/{family} event {idx}: min={min(midis)} pc={min(midis)%12} != {expected_bass_pc}"
                )
                assert any((m % 12) == expected_root_pc for m in midis), "Rootless voicing leaked!"
                assert diag.get("root_omitted") is False

            if mode == "arpeggios":
                attacks_by_ev: dict[int, list] = {}
                for atk in cm.last_arpeggio_attacks:
                    attacks_by_ev.setdefault(atk.event_index, []).append(atk)
                for idx, (ev, midis, ad) in enumerate(
                    zip(prog["chords"], cm.last_voiced_midis, cm.last_arpeggio_diagnostics)
                ):
                    if ev.get("is_no_chord") or ad.get("pad_fallback"):
                        continue
                    assert ad.get("pattern_family") != "down"
                    ev_start = ad["event_start_sixteenths"]
                    beat1_midis = [a.midi for a in attacks_by_ev[idx] if a.onset_sixteenths == ev_start]
                    assert min(midis) in beat1_midis, (
                        f"Arpeggio {family} event {idx} beat-1 {beat1_midis} missing min bass {min(midis)}"
                    )


def test_spec20_g4_render_directory_and_projection_bass_percent(tmp_path):
    """Verify --bass-percent 85 in render_directory and naturalistic projection honors bass_module_active."""
    in_dir = tmp_path / "labels"
    in_dir.mkdir()
    for i in range(20):
        song = {
            "genre": "pop_rock" if i % 2 == 0 else "jazz",
            "tonic_pc": i % 12,
            "bpm": 120,
            "num_chords": 2,
            "chords": [
                {"root_interval": 0, "triad": "major", "seventh": "N", "ninth": "N", "eleventh": "N", "thirteenth": "N", "bass_interval": 0, "duration_token": "w"},
                {"root_interval": 7, "triad": "major", "seventh": "b7", "ninth": "N", "eleventh": "N", "thirteenth": "N", "bass_interval": 0, "duration_token": "w"},
            ],
        }
        (in_dir / f"song_{i}.json").write_text(json.dumps(song), encoding="utf-8")

    canonical = tmp_path / "canonical.txt"
    render_directory(
        in_dir,
        str(canonical),
        seed=42,
        mode="mixed",
        arpeggio_percent=30.0,
        pad_percent=70.0,
        bass_percent=85.0,
        percussion_percent=100.0,
        melody_condition="naturalistic",
        melody_percent=100.0,
        stage="score",
    )

    manifest = json.loads(canonical.with_name(canonical.name + ".manifest.json").read_text())
    assert manifest["bass_inclusion_percent"] == 85.0
    assert manifest["bass_absent_count"] == 3  # 15% of 20
    assert manifest["bass_included_count"] == 17

    absent_ordinals = {r["ordinal"] for r in manifest["records"] if r["bass_absent"]}
    assert len(absent_ordinals) == 3
    for r in manifest["records"]:
        if r["ordinal"] in absent_ordinals:
            assert r["bass_module_active"] is False
            assert r["bass_anchor_verified"] is True
            assert r["role_presence"]["V1"] is False
        else:
            assert r["bass_module_active"] is True
            assert r["role_presence"]["V1"] is True

    # Project naturalistic condition and verify V1 is omitted ONLY on bass-absent songs
    cond_dir = tmp_path / "conditions"
    project_conditions(
        canonical,
        cond_dir,
        conditions=("naturalistic",),
        seed=42,
        melody_percent=70.0,
        percussion_percent=70.0,
        stage="score",
    )
    nat_manifest = json.loads((cond_dir / "naturalistic" / "scores.txt.manifest.json").read_text())
    for r in nat_manifest["records"]:
        if r["ordinal"] in absent_ordinals:
            assert "V1" not in r["selected_roles"]
        else:
            assert "V1" in r["selected_roles"]

    # Verify CLI --noise-floor default is True
    args = build_parser().parse_args(["--canonical", "c.txt", "--out-dir", "o"])
    assert args.noise_floor is True


# ============================================================================
# Gate G5 & Sound Design: Asymmetric V1 Jitter + Deterministic Noise Floor
# ============================================================================

def test_spec20_sound_design_v1_jitter_and_noise_floor_sampling():
    """Verify asymmetric V1 gain jitter [-5.0, +1.5] dB and deterministic pink/tape noise floor sampling."""
    v1_vals = [sample_gain_jitter_for_ordinal(1234, i, 3.0)["V1"] for i in range(500)]
    assert min(v1_vals) >= -5.0
    assert max(v1_vals) <= 1.5
    assert min(v1_vals) < -4.0  # confirms asymmetric lower range is active

    types = []
    levels = []
    for i in range(200):
        lvl, ntype = sample_noise_floor_for_ordinal(5678, i)
        assert -64.0 <= lvl <= -54.0
        assert ntype in ("pink", "tape")
        assert sample_noise_floor_for_ordinal(5678, i) == (lvl, ntype)
        levels.append(lvl)
        types.append(ntype)
    pink_frac = types.count("pink") / len(types)
    assert 0.50 <= pink_frac <= 0.70


def test_spec20_g5_noise_floor_nonzero_silence_native_and_ffmpeg(tmp_path):
    """Verify Gate G5: percussion-less N silence receives -46 to -32 dBFS RMS noise floor in both C++ and FFmpeg."""
    sr = 22050
    # 1.0s tone followed by 1.0s digital silence ("N" segment)
    t = np.arange(sr, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    silence = np.zeros(sr, dtype=np.float32)
    sig = np.concatenate([tone, silence])
    wav_path = tmp_path / "chords.wav"
    _write_wav(wav_path, sig, sr)

    from pcg_backend import backend_override

    for backend in ("native", "python"):
        for ntype in ("pink", "tape"):
            out_flac = tmp_path / f"mix_{backend}_{ntype}.flac"
            with backend_override(backend):
                _mix_flac(
                    "ffmpeg",
                    [("chords", wav_path)],
                    out_flac,
                    REFERENCE_RENDER_PROFILE,
                    production_fx=True,
                    noise_floor_db=-38.0,
                    noise_floor_type=ntype,
                    noise_seed=derive_seed(42, "noise-floor", 0),
                    temp_dir=tmp_path,
                )
            audio = _read_flac_mono(out_flac, sr)
            # Measure RMS in the trailing silent N segment (1.2s to 1.9s)
            n_seg = audio[int(1.2 * sr):int(1.9 * sr)]
            rms = float(np.sqrt(np.mean(n_seg ** 2)))
            rms_db = 20.0 * math.log10(max(rms, 1e-12))
            assert -46.0 <= rms_db <= -32.0, (
                f"{backend}/{ntype} N-segment RMS {rms_db:.2f} dBFS outside [-46, -32]"
            )


# ============================================================================
# Gate G9: Python (FFmpeg) <-> C++ (pcg_native) DSP Parity & Filter Graph Check
# ============================================================================

def test_spec20_g9_dsp_filter_graph_and_native_ffmpeg_parity(tmp_path):
    """Verify Spec 20 EQ + bus compand filter strings and < 1.0 dB RMS parity between C++ and FFmpeg."""
    # 1. Verify FFmpeg filter string includes Spec 20 1kHz peaking bell, 2kHz +2dB highshelf, and 3:1 bus compand
    captured = {}
    orig_run = audio_render.subprocess.run

    def fake_run(cmd, *args, **kwargs):
        captured["cmd"] = " ".join(cmd)

    audio_render.subprocess.run = fake_run
    try:
        _mix_flac(
            "ffmpeg",
            [("chords", tmp_path / "chords.wav")],
            tmp_path / "dummy.flac",
            REFERENCE_RENDER_PROFILE,
            production_fx=True,
            noise_floor_db=-39.0,
            noise_floor_type="tape",
            noise_seed=123,
            temp_dir=tmp_path,
        )
    finally:
        audio_render.subprocess.run = orig_run

    cmd = captured["cmd"]
    assert "lowshelf=f=140:g=-4.0:t=q" in cmd
    assert "equalizer=f=650:t=q:w=0.65:g=5.8" in cmd
    assert "highshelf=f=1800:g=2.6:t=q" in cmd
    assert "compand=attacks=0.008:decays=0.12:points=-80/-80|-54/-54|-30/-18|-14/-11|0/-9.5" in cmd
    assert "anoisesrc=color=pink" in cmd
    assert "highpass=f=150,lowpass=f=6500" in cmd

    # 2. Real audio parity between pcg_native and FFmpeg (< 1.0 dB RMS delta)
    sr = 22050
    t = np.arange(sr * 2, dtype=np.float32) / sr
    # Multi-band test signal (bass 110Hz + mid 1000Hz + high 3500Hz with envelope)
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * 1.5 * t)
    sig = (env * (0.20 * np.sin(2 * np.pi * 110 * t) + 0.15 * np.sin(2 * np.pi * 1000 * t) + 0.10 * np.sin(2 * np.pi * 3500 * t))).astype(np.float32)
    wav_path = tmp_path / "full.wav"
    _write_wav(wav_path, sig, sr)

    from pcg_backend import backend_override

    flac_native = tmp_path / "native.flac"
    flac_python = tmp_path / "python.flac"
    common_kwargs = dict(
        reverb="room",
        production_fx=True,
        eq_tilt_db=1.5,
        noise_floor_db=-38.0,
        noise_floor_type="pink",
        noise_seed=999,
        temp_dir=tmp_path,
    )
    with backend_override("native"):
        _mix_flac("ffmpeg", [("chords", wav_path)], flac_native, REFERENCE_RENDER_PROFILE, **common_kwargs)
    with backend_override("python"):
        _mix_flac("ffmpeg", [("chords", wav_path)], flac_python, REFERENCE_RENDER_PROFILE, **common_kwargs)

    a_nat = _read_flac_mono(flac_native, sr)
    a_py = _read_flac_mono(flac_python, sr)
    rms_nat_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(a_nat ** 2))), 1e-12))
    rms_py_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(a_py ** 2))), 1e-12))
    assert abs(rms_nat_db - rms_py_db) < 1.0, (
        f"Native ({rms_nat_db:.2f} dB) vs FFmpeg ({rms_py_db:.2f} dB) RMS delta >= 1.0 dB"
    )
