"""Headless MIDI-to-audio rendering and role-aware mixing.

The audio stage deliberately keeps the synthesizer and mixer external. This
allows the repository to pin their executable names and input/output contract
without embedding a platform-specific audio engine.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Mapping

from sound_design import (
    POWER_CHORD_AMP_FILTERS,
    POWER_CHORD_DISTORTION_FILTER,
    REFERENCE_RENDER_PROFILE,
    SEED_DERIVATION_VERSION,
    derive_seed,
    resolve_soundfonts,
    sample_amp_profile_for_ordinal,
    sample_codec_profile_for_ordinal,
    sample_detune_for_ordinal,
    sample_eq_tilt_for_ordinal,
    sample_gain_jitter_for_ordinal,
    sample_noise_floor_for_ordinal,
    sample_soundfont_for_ordinal,
    sample_soundfont_for_role,
    sample_v0_cab_presence_for_ordinal,
    soundfont_asset_manifest,
)


ROLE_TO_TRACK = {
    "V0": "chords",
    "V1": "bass",
    "V2": "melody",
    "V9": "percussion",
}
TRACK_TO_ROLE = {track: role for role, track in ROLE_TO_TRACK.items()}
_ORIG_SUBPROCESS_RUN = subprocess.run


def _validate_profile(profile: Mapping[str, Any]) -> dict[str, Any]:
    result = dict(profile)
    if result.get("format") != "flac":
        raise ValueError("audio render profile format must be 'flac'")
    for key in ("sample_rate_hz", "bit_depth", "channels"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"audio render profile {key} must be positive")
    if result["channels"] not in (1, 2):
        raise ValueError("audio render profile channels must be 1 (mono) or 2 (stereo)")
    if result["bit_depth"] not in (16, 24):
        raise ValueError("audio render profile bit_depth must be 16 or 24")
    gains = result.get("role_gains_db")
    if not isinstance(gains, Mapping):
        raise ValueError("audio render profile must define role_gains_db")
    for role in ROLE_TO_TRACK:
        value = gains.get(role)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"missing numeric gain for {role}")
    for key in ("loudness_target_lufs", "true_peak_ceiling_dbtp"):
        value = result.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"audio render profile {key} must be numeric")
    return result


def _resolve_executable(binary: str, label: str) -> str:
    resolved = shutil.which(binary)
    if resolved is None:
        raise FileNotFoundError(
            f"{label} executable was not found: {binary!r}. "
            f"Install {label} and add it to PATH, or pass its full path."
        )
    return resolved


def _tool_version(executable: str, argument: str) -> str:
    result = subprocess.run(
        [executable, argument],
        check=True,
        capture_output=True,
        text=True,
    )
    output = (result.stdout or result.stderr).strip()
    return output.splitlines()[0] if output else "unknown"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_record(path: Path) -> dict[str, str]:
    return {
        "path": str(path.resolve()),
        "sha256": _sha256_file(path),
    }


def _write_fluidsynth_tuning_config(detune_cents: float, out_dir: Path) -> Path:
    """Write a FluidSynth shell command file applying uniform pitch-only micro-tuning.

    Mirrors ``fluid_synth_activate_octave_tuning`` in ``cpp/src/synth_pool.cpp``:
    shifts all 128 keys by ``detune_cents`` on bank 0 / program 0 and activates it
    on all MIDI channels except channel 9 (percussion), guaranteeing 0.0s time-stretch
    and zero chord-label drift.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = out_dir / f"tuning_{detune_cents:+.4f}.cfg"
    if cfg_path.is_file():
        return cfg_path
    lines = ["tuning detune 0 0"]
    for key in range(128):
        pitch_cents = max(0.0, key * 100.0 + detune_cents)
        lines.append(f"tune 0 0 {key} {pitch_cents:.6f}")
    for ch in range(16):
        if ch != 9:
            lines.append(f"settuning {ch} 0 0")
    cfg_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg_path


def _render_midi_to_wav(
    executable: str,
    midi_path: Path,
    wav_path: Path,
    soundfont: Path,
    sample_rate_hz: int,
    *,
    detune_cents: float = 0.0,
    temp_dir: Path | None = None,
) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [executable, "-ni"]
    if abs(detune_cents) > 0.001:
        cfg_dir = temp_dir if temp_dir is not None else wav_path.parent
        cfg_path = _write_fluidsynth_tuning_config(detune_cents, cfg_dir)
        cmd.extend(["-f", str(cfg_path)])
    cmd.extend([
        "-F",
        str(wav_path),
        "-r",
        str(sample_rate_hz),
        str(soundfont),
        str(midi_path),
    ])
    subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=True,
    )


def _encode_flac(
    executable: str,
    wav_path: Path,
    flac_path: Path,
    profile: Mapping[str, Any],
) -> None:
    flac_path.parent.mkdir(parents=True, exist_ok=True)
    sample_fmt = "s16" if profile["bit_depth"] == 16 else "s32"
    subprocess.run(
        [
            executable,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(wav_path),
            "-ar",
            str(profile["sample_rate_hz"]),
            "-ac",
            str(profile["channels"]),
            "-c:a",
            "flac",
            "-sample_fmt",
            sample_fmt,
            "-bits_per_raw_sample",
            str(profile["bit_depth"]),
            str(flac_path),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=True,
    )


def _generate_synthetic_rir(
    reverb_type: str,
    sample_rate_hz: int,
    out_dir: Path,
) -> Path:
    """Deterministically synthesize a room impulse response WAV file.

    Generates exponential decay noise e^{-t/tau} matching studio room acoustics.
    """
    import math
    import wave

    out_dir.mkdir(parents=True, exist_ok=True)
    rir_path = out_dir / f"rir_{reverb_type}_{sample_rate_hz}.wav"
    if rir_path.is_file():
        return rir_path

    # Duration and decay constants
    if reverb_type == "hall":
        duration_s = 1.2
        tau = 0.25
    elif reverb_type == "plate":
        duration_s = 0.8
        tau = 0.15
    else:  # room / studio default
        duration_s = 0.4
        tau = 0.08

    num_samples = int(duration_s * sample_rate_hz)
    # Deterministic pseudo-random sequence for RIR
    a = 1664525
    c = 1013904223
    m = 2**32
    state = 123456789

    samples = bytearray()
    for n in range(num_samples):
        state = (a * state + c) % m
        noise = (state / m) * 2.0 - 1.0
        t = n / sample_rate_hz
        envelope = math.exp(-t / tau)
        val = int(noise * envelope * 0.7 * 32767)
        val = max(-32768, min(32767, val))
        samples.extend(val.to_bytes(2, byteorder="little", signed=True))

    with wave.open(str(rir_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate_hz)
        wf.writeframes(samples)

    return rir_path


def _apply_lossy_codec_roundtrip(
    executable: str,
    flac_path: Path,
    codec_profile: str,
    profile: Mapping[str, Any],
) -> None:
    """Apply a real FFmpeg MP3/AAC encode-decode round-trip to flac_path in place (Spec 21 §5.1.A)."""
    if not codec_profile or not codec_profile.startswith(("mp3_", "aac_")):
        return
    codec_kind, bitrate_str = codec_profile.split("_", 1)
    bitrate = f"{bitrate_str}k"
    sr = str(profile["sample_rate_hz"])
    ch = str(profile["channels"])
    sample_fmt = "s16" if profile["bit_depth"] == 16 else "s32"
    bits = str(profile["bit_depth"])

    with tempfile.TemporaryDirectory(prefix=".codec_rt.", dir=flac_path.parent) as td:
        td_path = Path(td)
        if codec_kind == "mp3":
            encoded = td_path / "rt.mp3"
            enc_cmd = [
                executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(flac_path),
                "-c:a", "libmp3lame", "-b:a", bitrate,
                "-ar", sr, "-ac", ch,
                str(encoded),
            ]
        else:
            encoded = td_path / "rt.m4a"
            enc_cmd = [
                executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(flac_path),
                "-c:a", "aac", "-b:a", bitrate,
                "-ar", sr, "-ac", ch,
                str(encoded),
            ]
        subprocess.run(enc_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True)
        decoded_flac = td_path / "rt.flac"
        dec_cmd = [
            executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(encoded),
            "-ar", sr, "-ac", ch,
            "-c:a", "flac", "-sample_fmt", sample_fmt, "-bits_per_raw_sample", bits,
            str(decoded_flac),
        ]
        subprocess.run(dec_cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, check=True)
        os.replace(decoded_flac, flac_path)


def _mix_flac(
    executable: str,
    wav_paths: list[tuple[str, Path]],
    flac_path: Path,
    profile: Mapping[str, Any],
    *,
    reverb: str | None = None,
    detune_cents: float = 0.0,
    production_fx: bool = False,
    eq_tilt_db: float = 0.0,
    temp_dir: Path | None = None,
    power_chord_distortion: bool = False,
    amp_profile: str | None = None,
    codec_profile: str | None = None,
    noise_floor_db: float | None = None,
    noise_floor_type: str | None = None,
    noise_seed: int = 0,
    v0_cab_presence_db: float = 0.0,
) -> None:
    if not wav_paths:
        raise ValueError("cannot mix an empty role selection")

    eff_amp = str(amp_profile or ("classic_rock" if power_chord_distortion else ""))
    eff_codec = str(codec_profile or "")
    native_codec = "vintage_lofi" if eff_codec == "vintage_lofi" else ""

    from pcg_backend import pcg_native, use_native
    if (
        use_native()
        and subprocess.run is _ORIG_SUBPROCESS_RUN
        and Path(executable).name == "ffmpeg"
        and all(
            str(p).lower().endswith((".wav", ".flac"))
            and Path(p).is_file()
            and Path(p).stat().st_size >= 44
            for _, p in wav_paths
        )
    ):
        gains = {str(k): float(v) for k, v in profile["role_gains_db"].items()}
        nf_db = float(noise_floor_db) if noise_floor_db is not None else -120.0
        nf_type = "" if not noise_floor_type or noise_floor_type.lower() in ("none", "off", "false") else noise_floor_type.lower()
        pcg_native.mix_wav_paths_and_encode_flac(
            [(str(track), str(p)) for track, p in wav_paths],
            str(flac_path),
            int(profile["sample_rate_hz"]),
            int(profile["bit_depth"]),
            int(profile["channels"]),
            gains,
            float(profile["loudness_target_lufs"]),
            float(profile["true_peak_ceiling_dbtp"]),
            "" if not reverb or reverb.lower() in ("none", "off", "false") else reverb.lower(),
            float(detune_cents),
            bool(production_fx),
            float(eq_tilt_db),
            bool(power_chord_distortion),
            nf_db,
            nf_type,
            int(noise_seed) & ((1 << 64) - 1),
            eff_amp,
            native_codec,
            float(v0_cab_presence_db),
        )
        if eff_codec.startswith(("mp3_", "aac_")):
            _apply_lossy_codec_roundtrip(executable, flac_path, eff_codec, profile)
        return

    input_args: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    gains = profile["role_gains_db"]
    sample_rate = profile["sample_rate_hz"]

    v1_filter = "aeval='val(0)-0.05*val(0)*val(0)*val(0)':c=same,lowpass=f=3500"
    v2_filter = "highpass=f=220,equalizer=f=1200:t=q:w=1.0:g=1.5,lowpass=f=9000"

    for index, (track, wav_path) in enumerate(wav_paths):
        input_args.extend(["-i", str(wav_path)])
        label = f"role{index}"
        role = TRACK_TO_ROLE[track]
        gain = float(gains[role])
        role_filter_parts = [f"volume={gain:g}dB"]
        if role == "V1":
            role_filter_parts.append(v1_filter)
        elif role == "V2":
            role_filter_parts.append(v2_filter)
        elif role == "V0":
            if power_chord_distortion:
                amp_filter = POWER_CHORD_AMP_FILTERS.get(eff_amp, POWER_CHORD_DISTORTION_FILTER)
                if amp_filter:
                    role_filter_parts.append(amp_filter)
            if abs(v0_cab_presence_db) > 0.01:
                role_filter_parts.append(f"equalizer=f=3000:t=q:w=1.0:g={v0_cab_presence_db:g}")
        if profile.get("channels") == 2:
            if role == "V0":
                role_filter_parts.append("pan=stereo|c0=0.6*c0|c1=0.4*c0")
            elif role == "V9":
                role_filter_parts.append("pan=stereo|c0=0.4*c0|c1=0.6*c0")
            else:
                role_filter_parts.append("pan=stereo|c0=0.5*c0|c1=0.5*c0")
        filter_str = ",".join(role_filter_parts)
        filters.append(
            f"[{index}:a]{filter_str}[{label}]"
        )
        labels.append(f"[{label}]")

    loudness = (
        f"loudnorm=I={float(profile['loudness_target_lufs']):g}:"
        f"TP={float(profile['true_peak_ceiling_dbtp']):g}:"
        "LRA=7:print_format=none"
    )

    if len(wav_paths) == 1:
        mix_label = labels[0]
    else:
        # v6.1: Match cpp/src/audio_dsp.cpp — never let a trailing V9 cymbal ring pad
        # the mix past V0 (chords) duration when chords is present.
        chords_idx = next(
            (i for i, (track, _) in enumerate(wav_paths) if TRACK_TO_ROLE.get(track) == "V0"),
            None,
        )
        if chords_idx is not None:
            ordered_labels = [labels[chords_idx]] + [
                lbl for i, lbl in enumerate(labels) if i != chords_idx
            ]
            amix_duration = "first"
        else:
            ordered_labels = labels
            amix_duration = "longest"
        filters.append(
            "".join(ordered_labels)
            + (
                f"amix=inputs={len(wav_paths)}:duration={amix_duration}:"
                "dropout_transition=0:normalize=0[summed]"
            )
        )
        mix_label = "[summed]"

    current_label = mix_label

    # Studio convolution reverb via afir filter (Spec 18 §2.1 split-band low-end anchor)
    if reverb and reverb.lower() not in ("none", "off", "false"):
        rir_dir = temp_dir if temp_dir is not None else flac_path.parent
        rir_path = _generate_synthetic_rir(reverb.lower(), sample_rate, rir_dir)
        rir_index = len(wav_paths)
        input_args.extend(["-i", str(rir_path)])
        # asplit to dry and wet paths, highpass wet at 150Hz before RIR convolution, then blend
        filters.append(
            f"{current_label}asplit[dry_sig][to_rev];"
            f"[to_rev]highpass=f=150[hp_rev];"
            f"[hp_rev][{rir_index}:a]afir=dry=0:wet=1[wet_sig];"
            f"[dry_sig][wet_sig]amix=inputs=2:weights=0.82 0.18:duration=first[reverbed]"
        )
        current_label = "[reverbed]"

    # Micro-tuning pitch drift via asetrate & aresample
    if abs(detune_cents) > 0.001:
        factor = 2.0 ** (detune_cents / 1200.0)
        target_rate = int(round(sample_rate * factor))
        filters.append(
            f"{current_label}asetrate={target_rate},aresample={sample_rate}[detuned]"
        )
        current_label = "[detuned]"

    # Studio production FX (Spec 22 §3.1 calibrated: 140Hz -4.0dB low-shelf, 650Hz +5.8dB mid bell, 1800Hz +3.6dB high-shelf, EQ tilt, tape saturation, bracketed bus compand)
    if production_fx:
        filters.append(
            f"{current_label}lowshelf=f=140:g=-4.0:t=q,equalizer=f=650:t=q:w=0.65:g=5.8,highshelf=f=1800:g=2.6:t=q[brightened]"
        )
        current_label = "[brightened]"
        if abs(eq_tilt_db) > 0.01:
            filters.append(
                f"{current_label}lowshelf=f=1500:g={eq_tilt_db:g}:t=q,highshelf=f=1500:g={-eq_tilt_db:g}:t=q[eq_tilted]"
            )
            current_label = "[eq_tilted]"
        filters.append(
            f"{current_label}aeval='val(0)-0.1*val(0)*val(0)*val(0)|val(1)-0.1*val(1)*val(1)*val(1)'[saturated]"
        )
        current_label = "[saturated]"
        filters.append(
            f"{current_label}compand=attacks=0.008:decays=0.12:points=-80/-80|-54/-54|-30/-18|-14/-11|0/-9.5[compressed]"
        )
        current_label = "[compressed]"

    if eff_codec == "vintage_lofi":
        filters.append(f"{current_label}highpass=f=60,lowpass=f=7500[lofi]")
        current_label = "[lofi]"

    # Final loudness normalization + optional post-loudnorm room/tape noise floor (Spec 20 §4.1)
    apply_nf = (
        noise_floor_db is not None
        and float(noise_floor_db) > -100.0
        and bool(noise_floor_type)
        and str(noise_floor_type).lower() not in ("none", "off", "false")
    )
    if apply_nf:
        nf_type = str(noise_floor_type).lower()
        filters.append(f"{current_label}{loudness},aresample={sample_rate}[loudnormed]")
        # anoisesrc=color=pink + highpass=f=150 has ~-17.6 dBFS RMS (~-18.2 dBFS with tape lowpass=f=6500)
        nf_gain_db = float(noise_floor_db) + (18.2 if nf_type == "tape" else 17.6)
        nf_parts = [
            f"anoisesrc=color=pink:amplitude=1.0:seed={int(noise_seed) & 0x7fffffff}:sample_rate={sample_rate}",
            "highpass=f=150",
        ]
        if nf_type == "tape":
            nf_parts.append("lowpass=f=6500")
        nf_parts.append(f"volume={nf_gain_db:g}dB")
        if profile.get("channels") == 2:
            nf_parts.append("pan=stereo|c0=c0|c1=c0")
        filters.append(",".join(nf_parts) + "[nfloor]")
        ceiling_lin = 10.0 ** (float(profile["true_peak_ceiling_dbtp"]) / 20.0)
        filters.append(
            f"[loudnormed][nfloor]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"alimiter=limit={ceiling_lin:.6f}:level=false[mix]"
        )
    else:
        filters.append(f"{current_label}{loudness}[mix]")

    flac_path.parent.mkdir(parents=True, exist_ok=True)
    sample_fmt = "s16" if profile["bit_depth"] == 16 else "s32"
    subprocess.run(
        [
            executable,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            *input_args,
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[mix]",
            "-ar",
            str(profile["sample_rate_hz"]),
            "-ac",
            str(profile["channels"]),
            "-c:a",
            "flac",
            "-sample_fmt",
            sample_fmt,
            "-bits_per_raw_sample",
            str(profile["bit_depth"]),
            str(flac_path),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        check=True,
    )
    if (
        production_fx
        and subprocess.run is _ORIG_SUBPROCESS_RUN
        and Path(executable).name == "ffmpeg"
        and flac_path.is_file()
        and flac_path.stat().st_size >= 44
        and flac_path.read_bytes()[:4] == b"fLaC"
    ):
        _apply_production_room_air_fallback(
            executable, flac_path, profile, noise_seed=noise_seed
        )
    if eff_codec.startswith(("mp3_", "aac_")) and subprocess.run is _ORIG_SUBPROCESS_RUN:
        _apply_lossy_codec_roundtrip(executable, flac_path, eff_codec, profile)


def _apply_production_room_air_fallback(
    executable: str,
    flac_path: Path,
    profile: Mapping[str, Any],
    *,
    noise_seed: int = 0,
) -> None:
    """Mirror C++ Spec 22 §3.1 post-loudnorm tape drive + envelope-gated room/amp air on the FFmpeg fallback path."""
    import numpy as np
    from scipy.signal import butter, sosfilt

    sr = int(profile["sample_rate_hz"])
    channels = int(profile["channels"])
    proc = subprocess.run(
        [
            executable, "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(flac_path),
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", str(channels), "-ar", str(sr), "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    pcm = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if pcm.size == 0:
        return
    if channels == 2:
        frames = pcm.reshape(-1, 2)
        mono = 0.5 * (frames[:, 0] + frames[:, 1])
    else:
        mono = pcm

    n = mono.shape[0]
    win = max(1, int(0.06 * sr))
    sq = mono.astype(np.float64) ** 2
    kernel = np.ones(win, dtype=np.float64) / win
    env = np.sqrt(np.maximum(0.0, np.convolve(sq, kernel, mode="same")))
    eg = np.maximum(0.0, env - 0.020)
    env_shaped = np.where(eg > 0.0, np.power(eg, 0.35), 0.0).astype(np.float32)

    # Deterministic pink-shaped mid-body air (70-2500 Hz with +9.8 dB @ 650 Hz tilt)
    rng = np.random.default_rng((int(noise_seed) if noise_seed else 0x22022022) ^ 0xA5A5A5A5)
    white = rng.standard_normal(n).astype(np.float64)
    spec = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    pink = np.where(freqs > 10.0, 1.0 / np.sqrt(np.maximum(freqs, 10.0)), 0.0)
    mid_bell = 1.0 + 2.1 * np.exp(-0.5 * ((np.log2(np.maximum(freqs, 20.0) / 650.0)) / 0.8) ** 2)
    air = np.fft.irfft(spec * pink * mid_bell, n=n).astype(np.float32)
    sos_bp = butter(2, [70.0, min(2500.0, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    air = sosfilt(sos_bp, air).astype(np.float32)
    air_rms = float(np.sqrt(np.mean(air.astype(np.float64) ** 2) + 1e-12))
    air_sig = (0.050 / air_rms) * env_shaped * air

    in_rms = float(np.sqrt(np.mean(pcm.astype(np.float64) ** 2) + 1e-12))
    tanh_norm = float(1.0 / np.tanh(3.0))
    if channels == 2:
        out = np.tanh(3.0 * frames) * tanh_norm + air_sig[:, None]
    else:
        out = np.tanh(3.0 * mono) * tanh_norm + air_sig

    # Match input RMS (-18 LUFS) and apply true-peak ceiling
    out_rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2) + 1e-12))
    if out_rms > 1e-9:
        out = out * float(in_rms / out_rms)
    ceiling = float(10.0 ** (float(profile["true_peak_ceiling_dbtp"]) / 20.0))
    out = np.clip(out, -ceiling, ceiling).astype(np.float32)

    tmp_flac = flac_path.with_suffix(".air.flac")
    sample_fmt = "s16" if profile["bit_depth"] == 16 else "s32"
    subprocess.run(
        [
            executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "f32le", "-ar", str(sr), "-ac", str(channels), "-i", "pipe:0",
            "-c:a", "flac", "-sample_fmt", sample_fmt,
            "-bits_per_raw_sample", str(profile["bit_depth"]),
            str(tmp_flac),
        ],
        input=out.tobytes(),
        stdout=subprocess.DEVNULL,
        check=True,
    )
    tmp_flac.replace(flac_path)


def _normalize_midi_records(
    midi_records: Mapping[str, Any],
) -> dict[str, Mapping[str, Mapping[str, str]]]:
    nested = midi_records.get("roles")
    if isinstance(nested, Mapping):
        result = {
            str(key): value
            for key, value in nested.items()
            if isinstance(value, Mapping)
        }
        mixed = midi_records.get("mixed")
        if isinstance(mixed, Mapping):
            result["mixed"] = mixed
        return result

    known_tracks = set(ROLE_TO_TRACK.values()) | {"mixed"}
    if any(key in known_tracks for key in midi_records):
        return {
            str(key): value
            for key, value in midi_records.items()
            if isinstance(value, Mapping)
        }
    return {"mixed": midi_records}


def _midi_record(
    records: Mapping[str, Mapping[str, str]],
    ordinal: int,
    track: str,
) -> Path:
    value = records.get(str(ordinal))
    if not isinstance(value, Mapping) or not isinstance(value.get("path"), str):
        raise ValueError(
            f"MIDI records for {track} are missing song ordinal {ordinal}"
        )
    path = Path(value["path"])
    if not path.is_file():
        raise FileNotFoundError(f"MIDI file is missing: {path}")
    return path


def _selected_roles(
    record: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> tuple[str, ...]:
    selected = record.get("selected_roles")
    if not isinstance(selected, (list, tuple)):
        selected = manifest.get("selected_roles")
    if not isinstance(selected, (list, tuple)):
        selected = tuple(ROLE_TO_TRACK)
    result = tuple(str(role) for role in selected)
    unknown = set(result) - set(ROLE_TO_TRACK)
    if unknown:
        raise ValueError(
            f"manifest contains unsupported audio role(s): {sorted(unknown)}"
        )
    if not result:
        raise ValueError("manifest selected_roles cannot be empty")
    return result


def _render_song_audio(
    ordinal: int,
    selected_roles: tuple[str, ...],
    role_records: Mapping[str, Any],
    mixed_records: Mapping[str, Any] | None,
    root: Path,
    fluidsynth: str,
    ffmpeg: str,
    soundfont_path: Path,
    effective_profile: Mapping[str, Any],
    seed: int,
    render_mix: bool = True,
    gain_jitter_db: float = 0.0,
    reverb: str | None = None,
    detune_cents: float = 0.0,
    production_fx: bool = False,
    power_chord_distortion: bool = False,
    noise_floor: bool = False,
    codec_aug: bool = False,
    soundfonts_by_role: Mapping[str, Path] | None = None,
) -> tuple[str, dict[str, Any]]:
    song_dir = root / f"song_{ordinal}"
    song_dir.mkdir(parents=True, exist_ok=True)
    temporary_dir = Path(
        tempfile.mkdtemp(prefix=f".song_{ordinal}.", dir=root)
    )
    stem_wavs: dict[str, Path] = {}
    stem_records: dict[str, dict[str, str]] = {}
    eff_sf_by_role: dict[str, Path] = {}
    # Per-song detune cents (v6.1: applied pitch-only inside FluidSynth, zero time-stretch)
    song_detune = sample_detune_for_ordinal(seed, ordinal, detune_cents) if detune_cents > 0.0 else 0.0
    try:
        for track, track_records in sorted(role_records.items()):
            midi_path = _midi_record(track_records, ordinal, track)
            wav_path = temporary_dir / f"{track}.wav"
            role = TRACK_TO_ROLE[track]
            role_sf = soundfonts_by_role.get(role, soundfont_path) if soundfonts_by_role else soundfont_path
            eff_sf_by_role[role] = role_sf
            if abs(song_detune) > 0.001 and role != "V9":
                _render_midi_to_wav(
                    fluidsynth,
                    midi_path,
                    wav_path,
                    role_sf,
                    effective_profile["sample_rate_hz"],
                    detune_cents=song_detune,
                    temp_dir=temporary_dir,
                )
            else:
                _render_midi_to_wav(
                    fluidsynth,
                    midi_path,
                    wav_path,
                    role_sf,
                    effective_profile["sample_rate_hz"],
                )
            stem_wavs[track] = wav_path
            stem_path = song_dir / f"{track}.flac"
            _encode_flac(ffmpeg, wav_path, stem_path, effective_profile)
            stem_records[track] = _file_record(stem_path)

        mix_record = None
        # Per-song dynamic gain jitter
        song_profile = dict(effective_profile)
        song_gains = dict(effective_profile["role_gains_db"])
        jitter = sample_gain_jitter_for_ordinal(seed, ordinal, gain_jitter_db)
        for role, delta in jitter.items():
            if role in song_gains:
                song_gains[role] = float(song_gains[role]) + delta
        song_profile["role_gains_db"] = song_gains

        song_eq_tilt = sample_eq_tilt_for_ordinal(seed, ordinal) if production_fx else 0.0
        song_v0_cab = sample_v0_cab_presence_for_ordinal(seed, ordinal) if production_fx else 0.0
        if noise_floor:
            song_nf_db, song_nf_type = sample_noise_floor_for_ordinal(seed, ordinal)
            song_nf_seed = derive_seed(seed, "noise-floor", ordinal)
        else:
            song_nf_db, song_nf_type, song_nf_seed = None, None, 0
        song_amp = sample_amp_profile_for_ordinal(seed, ordinal) if power_chord_distortion else None
        song_codec = sample_codec_profile_for_ordinal(seed, ordinal) if codec_aug else "clean"

        if render_mix:
            if role_records:
                selected_tracks = [
                    ROLE_TO_TRACK[role]
                    for role in selected_roles
                ]
                missing = [
                    track for track in selected_tracks
                    if track not in stem_wavs
                ]
                if missing:
                    raise ValueError(
                        f"selected roles have no MIDI stems for song "
                        f"{ordinal}: {missing}"
                    )
                mix_inputs = [
                    (track, stem_wavs[track])
                    for track in selected_tracks
                ]
            else:
                if mixed_records is None:
                    raise ValueError("audio rendering requires mixed MIDI records")
                mixed_path = _midi_record(mixed_records, ordinal, "mixed")
                mixed_wav = temporary_dir / "mixed.wav"
                if abs(song_detune) > 0.001:
                    _render_midi_to_wav(
                        fluidsynth,
                        mixed_path,
                        mixed_wav,
                        soundfont_path,
                        effective_profile["sample_rate_hz"],
                        detune_cents=song_detune,
                        temp_dir=temporary_dir,
                    )
                else:
                    _render_midi_to_wav(
                        fluidsynth,
                        mixed_path,
                        mixed_wav,
                        soundfont_path,
                        effective_profile["sample_rate_hz"],
                    )
                eff_sf_by_role["V0"] = soundfont_path
                mix_inputs = [("chords", mixed_wav)]

            mix_path = song_dir / "mix.flac"
            mix_kwargs: dict[str, Any] = {}
            if reverb is not None:
                mix_kwargs["reverb"] = reverb
            # v6.1: song_detune is already applied pitch-only in FluidSynth (zero time-stretch)
            if production_fx:
                mix_kwargs["production_fx"] = True
                mix_kwargs["eq_tilt_db"] = song_eq_tilt
                mix_kwargs["v0_cab_presence_db"] = song_v0_cab
            if power_chord_distortion:
                mix_kwargs["power_chord_distortion"] = True
                mix_kwargs["amp_profile"] = song_amp
            if codec_aug and song_codec != "clean":
                mix_kwargs["codec_profile"] = song_codec
            if noise_floor and song_nf_db is not None:
                mix_kwargs["noise_floor_db"] = song_nf_db
                mix_kwargs["noise_floor_type"] = song_nf_type
                mix_kwargs["noise_seed"] = song_nf_seed
            if temporary_dir is not None and (reverb is not None or production_fx or power_chord_distortion or noise_floor):
                mix_kwargs["temp_dir"] = temporary_dir
            _mix_flac(ffmpeg, mix_inputs, mix_path, song_profile, **mix_kwargs)
            mix_record = _file_record(mix_path)

        result_payload: dict[str, Any] = {
            "render_seed": derive_seed(seed, "audio-render", ordinal),
            "selected_roles": list(selected_roles),
            "stems": stem_records,
            "soundfont": soundfont_asset_manifest(soundfont_path),
            "soundfonts_by_role": {
                role: soundfont_asset_manifest(sf)
                for role, sf in sorted(eff_sf_by_role.items())
            },
            "format": effective_profile["format"],
            "sample_rate_hz": effective_profile["sample_rate_hz"],
            "bit_depth": effective_profile["bit_depth"],
            "channels": effective_profile["channels"],
            "tail_policy": effective_profile["tail_policy"],
            "role_gains_db": {
                role: song_gains[role]
                for role in selected_roles
            },
            "gain_jitter_applied_db": {
                role: jitter[role]
                for role in selected_roles
            },
            "detune_cents_applied": song_detune,
            "reverb_applied": reverb,
            "production_fx_applied": production_fx,
            "eq_tilt_db_applied": song_eq_tilt,
            "power_chord_distortion_applied": power_chord_distortion,
            "amp_profile_applied": song_amp,
            "codec_aug_applied": song_codec,
            "noise_floor_db_applied": song_nf_db,
            "noise_floor_type": song_nf_type,
        }
        if mix_record is not None:
            result_payload["mix"] = mix_record
        return str(ordinal), result_payload
    finally:
        shutil.rmtree(temporary_dir, ignore_errors=False)


def _render_song_audio_worker(args: tuple) -> tuple[str, dict[str, Any]]:
    return _render_song_audio(*args)


def render_audio_bundle(
    manifest: Mapping[str, Any],
    midi_records: Mapping[str, Any],
    output_dir: str | Path,
    *,
    soundfont: str | Path | None = None,
    soundfonts: list[str | Path] | None = None,
    soundfont_dir: str | Path | None = None,
    seed: int,
    fluidsynth_bin: str = "fluidsynth",
    ffmpeg_bin: str = "ffmpeg",
    profile: Mapping[str, Any] = REFERENCE_RENDER_PROFILE,
    render_mix: bool = True,
    gain_jitter_db: float = 0.0,
    reverb: str | None = None,
    detune_cents: float = 0.0,
    production_fx: bool = False,
    power_chord_distortion: bool = False,
    noise_floor: bool = False,
    codec_aug: bool = False,
    per_stem_soundfonts: bool = False,
) -> dict[str, Any]:
    """Render role stems and full mixes from a MIDI manifest."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("audio rendering seed must be an integer")
    effective_profile = _validate_profile(profile)

    available_soundfonts = resolve_soundfonts(
        soundfonts=soundfonts,
        soundfont_dir=soundfont_dir,
        soundfont=soundfont,
    )
    if not available_soundfonts:
        raise ValueError("at least one SoundFont is required for audio rendering")

    fluidsynth = _resolve_executable(fluidsynth_bin, "FluidSynth")
    ffmpeg = _resolve_executable(ffmpeg_bin, "ffmpeg")
    fluidsynth_version = _tool_version(fluidsynth, "--version")
    ffmpeg_version = _tool_version(ffmpeg, "-version")

    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("audio rendering requires non-empty manifest records")
    normalized = _normalize_midi_records(midi_records)
    role_records = {
        track: value
        for track, value in normalized.items()
        if track in TRACK_TO_ROLE
    }
    mixed_records = normalized.get("mixed")
    if not role_records and not isinstance(mixed_records, Mapping):
        raise ValueError("audio rendering requires role or mixed MIDI records")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    audio_records: dict[str, Any] = {}

    song_args = []
    for raw_record in records:
        if not isinstance(raw_record, Mapping):
            raise ValueError("manifest records must contain objects")
        ordinal = raw_record.get("ordinal")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int):
            raise ValueError("manifest record ordinal must be an integer")
        selected_roles = _selected_roles(raw_record, manifest)
        song_sf = sample_soundfont_for_ordinal(available_soundfonts, seed, ordinal)
        sf_by_role = {
            role: (
                sample_soundfont_for_role(available_soundfonts, seed, ordinal, role)
                if per_stem_soundfonts
                else song_sf
            )
            for role in ("V0", "V1", "V2", "V9")
        }
        song_pcd = bool(
            power_chord_distortion
            and raw_record.get("power_chord_distortion", False)
        )
        song_args.append((
            ordinal,
            selected_roles,
            role_records,
            mixed_records,
            root,
            fluidsynth,
            ffmpeg,
            song_sf,
            effective_profile,
            seed,
            render_mix,
            gain_jitter_db,
            reverb,
            detune_cents,
            production_fx,
            song_pcd,
            noise_floor,
            codec_aug,
            sf_by_role,
        ))

    total = len(records)
    log_interval = max(10, total // 20) if total > 20 else max(1, total)
    completed = 0
    workers = min(14, total, os.cpu_count() or 1)
    native_timing_ms = None

    from pcg_backend import native_backend_manifest, pcg_native, use_native
    if (
        use_native()
        and subprocess.run is _ORIG_SUBPROCESS_RUN
        and fluidsynth_bin == "fluidsynth"
        and ffmpeg_bin == "ffmpeg"
        and all(sf.is_file() and sf.stat().st_size >= 1024 for sf in available_soundfonts)
    ):
        native_jobs = []
        per_song_meta = {}
        reverb_norm = "" if not reverb or reverb.lower() in ("none", "off", "false") else reverb.lower()
        for raw_record in records:
            ordinal = raw_record["ordinal"]
            selected_roles = _selected_roles(raw_record, manifest)
            song_sf = sample_soundfont_for_ordinal(available_soundfonts, seed, ordinal)
            sf_by_role = {
                role: (
                    sample_soundfont_for_role(available_soundfonts, seed, ordinal, role)
                    if per_stem_soundfonts
                    else song_sf
                )
                for role in ("V0", "V1", "V2", "V9")
            }
            song_pcd = bool(
                power_chord_distortion
                and raw_record.get("power_chord_distortion", False)
            )
            song_dir = root / f"song_{ordinal}"
            song_dir.mkdir(parents=True, exist_ok=True)
            stems_in = []
            used_sf_by_role: dict[str, Path] = {}
            if role_records:
                for track, track_records in sorted(role_records.items()):
                    midi_path = _midi_record(track_records, ordinal, track)
                    role = TRACK_TO_ROLE[track]
                    role_sf = sf_by_role.get(role, song_sf)
                    used_sf_by_role[role] = role_sf
                    stems_in.append({
                        "track": track,
                        "role": role,
                        "soundfont_path": str(role_sf),
                        "midi_path": str(midi_path),
                        "out_flac_path": str(song_dir / f"{track}.flac"),
                    })
            else:
                mixed_path = _midi_record(mixed_records, ordinal, "mixed")
                used_sf_by_role["V0"] = song_sf
                stems_in.append({
                    "track": "chords",
                    "role": "V0",
                    "soundfont_path": str(song_sf),
                    "midi_path": str(mixed_path),
                    "out_flac_path": None,
                })
            song_gains = dict(effective_profile["role_gains_db"])
            jitter = sample_gain_jitter_for_ordinal(seed, ordinal, gain_jitter_db)
            for role, delta in jitter.items():
                if role in song_gains:
                    song_gains[role] = float(song_gains[role]) + delta
            song_detune = sample_detune_for_ordinal(seed, ordinal, detune_cents) if detune_cents > 0.0 else 0.0
            song_eq_tilt = sample_eq_tilt_for_ordinal(seed, ordinal) if production_fx else 0.0
            song_v0_cab = sample_v0_cab_presence_for_ordinal(seed, ordinal) if production_fx else 0.0
            if noise_floor:
                song_nf_db, song_nf_type = sample_noise_floor_for_ordinal(seed, ordinal)
                song_nf_seed = derive_seed(seed, "noise-floor", ordinal)
            else:
                song_nf_db, song_nf_type, song_nf_seed = None, None, 0
            song_amp = sample_amp_profile_for_ordinal(seed, ordinal) if song_pcd else None
            song_codec = sample_codec_profile_for_ordinal(seed, ordinal) if codec_aug else "clean"
            native_jobs.append({
                "ordinal": ordinal,
                "soundfont_path": str(song_sf),
                "detune_cents": float(song_detune),
                "selected_roles": list(selected_roles),
                "render_mix": bool(render_mix),
                "out_mix_flac_path": str(song_dir / "mix.flac") if render_mix else None,
                "stems": stems_in,
                "mix_config": {
                    "sample_rate_hz": int(effective_profile["sample_rate_hz"]),
                    "bit_depth": int(effective_profile["bit_depth"]),
                    "channels": int(effective_profile["channels"]),
                    "loudness_target_lufs": float(effective_profile["loudness_target_lufs"]),
                    "true_peak_ceiling_dbtp": float(effective_profile["true_peak_ceiling_dbtp"]),
                    "role_gains_db": {str(k): float(v) for k, v in song_gains.items()},
                    "reverb": reverb_norm,
                    "detune_cents": 0.0, # v6.1: applied pitch-only in FluidSynth (zero time-stretch)
                    "production_fx": bool(production_fx),
                    "eq_tilt_db": float(song_eq_tilt),
                    "v0_cab_presence_db": float(song_v0_cab),
                    "power_chord_distortion": bool(song_pcd),
                    "amp_profile": str(song_amp or ""),
                    "codec_profile": "vintage_lofi" if song_codec == "vintage_lofi" else "",
                    "noise_floor_db": float(song_nf_db) if song_nf_db is not None else -120.0,
                    "noise_floor_type": str(song_nf_type or ""),
                    "noise_seed": int(song_nf_seed),
                },
            })
            per_song_meta[ordinal] = (selected_roles, song_sf, used_sf_by_role, song_gains, jitter, song_detune, song_eq_tilt, song_pcd, song_amp, song_codec, song_nf_db, song_nf_type)

        batch_outs = pcg_native.render_audio_batch(native_jobs, max(1, workers))
        rt_tasks = [
            (bo, per_song_meta[bo["ordinal"]][9])
            for bo in batch_outs
            if bo["mix_flac"] is not None and per_song_meta[bo["ordinal"]][9].startswith(("mp3_", "aac_"))
        ]
        if rt_tasks:
            def _do_rt(item):
                bo_item, cprof = item
                p = Path(bo_item["mix_flac"]["path"])
                _apply_lossy_codec_roundtrip(ffmpeg, p, cprof, effective_profile)
                bo_item["mix_flac"]["sha256"] = _sha256_file(p)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as tex:
                list(tex.map(_do_rt, rt_tasks))
        total_synth_ms = 0.0
        total_stem_flac_ms = 0.0
        total_mix_dsp_ms = 0.0
        total_mix_flac_ms = 0.0
        sf_manifest_cache = {sf: soundfont_asset_manifest(sf) for sf in available_soundfonts}
        for bo in batch_outs:
            ordinal = bo["ordinal"]
            total_synth_ms += float(bo.get("synth_ms", 0.0))
            total_stem_flac_ms += float(bo.get("stem_flac_ms", 0.0))
            total_mix_dsp_ms += float(bo.get("mix_dsp_ms", 0.0))
            total_mix_flac_ms += float(bo.get("mix_flac_ms", 0.0))
            selected_roles, song_sf, used_sf_by_role, song_gains, jitter, song_detune, song_eq_tilt, song_pcd, song_amp, song_codec, song_nf_db, song_nf_type = per_song_meta[ordinal]
            payload = {
                "render_seed": derive_seed(seed, "audio-render", ordinal),
                "selected_roles": list(selected_roles),
                "stems": bo["stem_flacs"],
                "soundfont": sf_manifest_cache.get(song_sf) or soundfont_asset_manifest(song_sf),
                "soundfonts_by_role": {
                    role: sf_manifest_cache.get(sf) or soundfont_asset_manifest(sf)
                    for role, sf in sorted(used_sf_by_role.items())
                },
                "format": effective_profile["format"],
                "sample_rate_hz": effective_profile["sample_rate_hz"],
                "bit_depth": effective_profile["bit_depth"],
                "channels": effective_profile["channels"],
                "tail_policy": effective_profile["tail_policy"],
                "role_gains_db": {role: song_gains[role] for role in selected_roles},
                "gain_jitter_applied_db": {role: jitter[role] for role in selected_roles},
                "detune_cents_applied": song_detune,
                "reverb_applied": reverb,
                "production_fx_applied": production_fx,
                "eq_tilt_db_applied": song_eq_tilt,
                "power_chord_distortion_applied": song_pcd,
                "amp_profile_applied": song_amp,
                "codec_aug_applied": song_codec,
                "noise_floor_db_applied": song_nf_db,
                "noise_floor_type": song_nf_type,
            }
            if bo["mix_flac"] is not None:
                payload["mix"] = bo["mix_flac"]
            audio_records[str(ordinal)] = payload
        native_timing_ms = {
            "synth_ms": total_synth_ms,
            "stem_flac_ms": total_stem_flac_ms,
            "mix_dsp_ms": total_mix_dsp_ms,
            "mix_flac_ms": total_mix_flac_ms,
        }
    elif workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for ordinal_key, record in executor.map(
                _render_song_audio_worker, song_args
            ):
                audio_records[ordinal_key] = record
                completed += 1
                if completed % log_interval == 0 or completed == total:
                    print(
                        f"  [audio:render] {completed}/{total} songs synthesized ({completed/total*100:.1f}%)",
                        flush=True,
                    )
    else:
        for args in song_args:
            ordinal_key, record = _render_song_audio(*args)
            audio_records[ordinal_key] = record
            completed += 1
            if completed % log_interval == 0 or completed == total:
                print(
                    f"  [audio:render] {completed}/{total} songs synthesized ({completed/total*100:.1f}%)",
                    flush=True,
                )

    assets = [soundfont_asset_manifest(sf) for sf in available_soundfonts]
    mixer_graph = "role_gain -> amix"
    if reverb and reverb.lower() not in ("none", "off", "false"):
        mixer_graph += " -> afir"
    if abs(detune_cents) > 0.001:
        mixer_graph += " -> fluidsynth_tuning"
    if production_fx:
        mixer_graph += " -> eq_tilt -> tape_sat -> compand"
    if power_chord_distortion:
        mixer_graph += " -> power_chord_distortion"
    mixer_graph += " -> loudnorm"

    result = {
        "renderer": {
            "engine": "FluidSynth",
            "executable": fluidsynth,
            "version": fluidsynth_version,
        },
        "mixer": {
            "engine": "ffmpeg",
            "executable": ffmpeg,
            "version": ffmpeg_version,
            "graph": mixer_graph,
        },
        "asset": assets[0] if len(assets) == 1 else assets,
        "available_soundfonts": [str(sf) for sf in available_soundfonts],
        "profile": effective_profile,
        "profile_id": effective_profile["profile_id"],
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "output_dir": str(root),
        "gain_jitter_db": gain_jitter_db,
        "reverb": reverb,
        "detune_cents": detune_cents,
        "production_fx": production_fx,
        "power_chord_distortion": power_chord_distortion,
        "records": audio_records,
    }
    if native_timing_ms is not None:
        result["native_timing_ms"] = native_timing_ms
    return result


def _mix_song_from_stems(
    ordinal: int,
    selected_roles: tuple[str, ...],
    stem_paths: Mapping[str, Path],
    song_dir: Path,
    ffmpeg: str,
    effective_profile: Mapping[str, Any],
    seed: int,
    gain_jitter_db: float = 0.0,
    reverb: str | None = None,
    detune_cents: float = 0.0,
    production_fx: bool = False,
    power_chord_distortion: bool = False,
    noise_floor: bool = False,
    codec_aug: bool = False,
    stems_detuned: bool = False,
) -> tuple[str, dict[str, Any]]:
    song_dir.mkdir(parents=True, exist_ok=True)
    selected_tracks = [
        ROLE_TO_TRACK[role]
        for role in selected_roles
    ]
    missing = [
        track for track in selected_tracks
        if track not in stem_paths or not Path(stem_paths[track]).is_file()
    ]
    if missing:
        raise ValueError(
            f"selected roles have no stem audio for song {ordinal}: {missing}"
        )
    mix_inputs = [
        (track, Path(stem_paths[track]))
        for track in selected_tracks
    ]
    song_profile = dict(effective_profile)
    song_gains = dict(effective_profile["role_gains_db"])
    jitter = sample_gain_jitter_for_ordinal(seed, ordinal, gain_jitter_db)
    for role, delta in jitter.items():
        if role in song_gains:
            song_gains[role] = float(song_gains[role]) + delta
    song_profile["role_gains_db"] = song_gains
    song_detune = sample_detune_for_ordinal(seed, ordinal, detune_cents) if detune_cents > 0.0 else 0.0
    song_eq_tilt = sample_eq_tilt_for_ordinal(seed, ordinal) if production_fx else 0.0
    song_v0_cab = sample_v0_cab_presence_for_ordinal(seed, ordinal) if production_fx else 0.0
    if noise_floor:
        song_nf_db, song_nf_type = sample_noise_floor_for_ordinal(seed, ordinal)
        song_nf_seed = derive_seed(seed, "noise-floor", ordinal)
    else:
        song_nf_db, song_nf_type, song_nf_seed = None, None, 0
    song_amp = sample_amp_profile_for_ordinal(seed, ordinal) if power_chord_distortion else None
    song_codec = sample_codec_profile_for_ordinal(seed, ordinal) if codec_aug else "clean"

    mix_path = song_dir / "mix.flac"
    mix_kwargs: dict[str, Any] = {}
    if reverb is not None:
        mix_kwargs["reverb"] = reverb
    if not stems_detuned and abs(song_detune) > 0.001:
        mix_kwargs["detune_cents"] = song_detune
    if production_fx:
        mix_kwargs["production_fx"] = True
        mix_kwargs["eq_tilt_db"] = song_eq_tilt
        mix_kwargs["v0_cab_presence_db"] = song_v0_cab
    if power_chord_distortion:
        mix_kwargs["power_chord_distortion"] = True
        mix_kwargs["amp_profile"] = song_amp
    if codec_aug and song_codec != "clean":
        mix_kwargs["codec_profile"] = song_codec
    if noise_floor and song_nf_db is not None:
        mix_kwargs["noise_floor_db"] = song_nf_db
        mix_kwargs["noise_floor_type"] = song_nf_type
        mix_kwargs["noise_seed"] = song_nf_seed
    _mix_flac(ffmpeg, mix_inputs, mix_path, song_profile, **mix_kwargs)
    stem_records = {
        track: _file_record(Path(stem_paths[track]))
        for track in selected_tracks
    }
    return str(ordinal), {
        "render_seed": derive_seed(seed, "audio-render", ordinal),
        "selected_roles": list(selected_roles),
        "stems": stem_records,
        "mix": _file_record(mix_path),
        "format": effective_profile["format"],
        "sample_rate_hz": effective_profile["sample_rate_hz"],
        "bit_depth": effective_profile["bit_depth"],
        "channels": effective_profile["channels"],
        "tail_policy": effective_profile["tail_policy"],
        "role_gains_db": {
            role: song_gains[role]
            for role in selected_roles
        },
        "gain_jitter_applied_db": {
            role: jitter[role]
            for role in selected_roles
        },
        "detune_cents_applied": song_detune,
        "reverb_applied": reverb,
        "production_fx_applied": production_fx,
        "eq_tilt_db_applied": song_eq_tilt,
        "power_chord_distortion_applied": power_chord_distortion,
        "noise_floor_db_applied": song_nf_db,
        "noise_floor_type": song_nf_type,
    }


def _mix_song_from_stems_worker(args: tuple) -> tuple[str, dict[str, Any]]:
    return _mix_song_from_stems(*args)


def mix_audio_bundle_from_stems(
    manifest: Mapping[str, Any],
    stems_records: Mapping[str, Mapping[str, Any]],
    output_dir: str | Path,
    *,
    seed: int,
    ffmpeg_bin: str = "ffmpeg",
    profile: Mapping[str, Any] = REFERENCE_RENDER_PROFILE,
    renderer_info: Mapping[str, Any] | None = None,
    asset_info: Mapping[str, Any] | None = None,
    gain_jitter_db: float = 0.0,
    reverb: str | None = None,
    detune_cents: float = 0.0,
    production_fx: bool = False,
    power_chord_distortion: bool = False,
    noise_floor: bool = False,
    codec_aug: bool = False,
    per_stem_soundfonts: bool = False,
    stems_detuned: bool = False,
) -> dict[str, Any]:
    """Mix pre-rendered role stems into full condition mixes."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("audio rendering seed must be an integer")
    effective_profile = _validate_profile(profile)
    ffmpeg = _resolve_executable(ffmpeg_bin, "ffmpeg")
    ffmpeg_version = _tool_version(ffmpeg, "-version")

    records = manifest.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("audio mixing requires non-empty manifest records")

    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    audio_records: dict[str, Any] = {}

    song_args = []
    for raw_record in records:
        if not isinstance(raw_record, Mapping):
            raise ValueError("manifest records must contain objects")
        ordinal = raw_record.get("ordinal")
        if isinstance(ordinal, bool) or not isinstance(ordinal, int):
            raise ValueError("manifest record ordinal must be an integer")
        selected_roles = _selected_roles(raw_record, manifest)
        ord_str = str(ordinal)

        stem_paths_for_ordinal: dict[str, Path] = {}
        for track in ROLE_TO_TRACK.values():
            val = None
            if ord_str in stems_records and isinstance(stems_records[ord_str], Mapping):
                val = stems_records[ord_str].get(track)
            elif track in stems_records and isinstance(stems_records[track], Mapping):
                val = stems_records[track].get(ord_str)
            if val is not None:
                if isinstance(val, Mapping) and "path" in val:
                    stem_paths_for_ordinal[track] = Path(val["path"])
                elif isinstance(val, (str, Path)):
                    stem_paths_for_ordinal[track] = Path(val)

        song_dir = root / f"song_{ordinal}"
        song_pcd = bool(
            power_chord_distortion
            and raw_record.get("power_chord_distortion", False)
        )
        song_args.append((
            ordinal,
            selected_roles,
            stem_paths_for_ordinal,
            song_dir,
            ffmpeg,
            effective_profile,
            seed,
            gain_jitter_db,
            reverb,
            detune_cents,
            production_fx,
            song_pcd,
            noise_floor,
            codec_aug,
            stems_detuned,
        ))

    total = len(records)
    log_interval = max(10, total // 20) if total > 20 else max(1, total)
    completed = 0
    workers = min(14, total, os.cpu_count() or 1)
    native_timing_ms = None

    from pcg_backend import pcg_native, use_native
    can_use_native_mix = (
        use_native()
        and hasattr(pcg_native, "mix_stems_batch")
        and subprocess.run is _ORIG_SUBPROCESS_RUN
        and Path(ffmpeg_bin).name == "ffmpeg"
    )
    if can_use_native_mix:
        reverb_norm = "" if not reverb or reverb.lower() in ("none", "off", "false") else reverb.lower()
        native_jobs = []
        per_song_meta = {}
        for (
            ordinal,
            selected_roles,
            stem_paths_for_ordinal,
            song_dir,
            _ffmpeg_exe,
            _eff_prof,
            _seed,
            _gain_jitter_db,
            _reverb,
            _detune_cents,
            _production_fx,
            song_pcd,
            _noise_floor,
            _codec_aug,
            _stems_detuned,
        ) in song_args:
            selected_tracks = [ROLE_TO_TRACK[role] for role in selected_roles]
            missing = [
                track for track in selected_tracks
                if track not in stem_paths_for_ordinal or not Path(stem_paths_for_ordinal[track]).is_file()
            ]
            if missing:
                raise ValueError(
                    f"selected roles have no stem audio for song {ordinal}: {missing}"
                )
            track_paths = []
            for track in selected_tracks:
                p = Path(stem_paths_for_ordinal[track])
                if not str(p).lower().endswith((".wav", ".flac")) or p.stat().st_size < 44:
                    can_use_native_mix = False
                    break
                track_paths.append((track, str(p)))
            if not can_use_native_mix:
                break
            song_dir.mkdir(parents=True, exist_ok=True)
            song_gains = dict(effective_profile["role_gains_db"])
            jitter = sample_gain_jitter_for_ordinal(seed, ordinal, gain_jitter_db)
            for role, delta in jitter.items():
                if role in song_gains:
                    song_gains[role] = float(song_gains[role]) + delta
            song_detune = sample_detune_for_ordinal(seed, ordinal, detune_cents) if detune_cents > 0.0 else 0.0
            song_eq_tilt = sample_eq_tilt_for_ordinal(seed, ordinal) if production_fx else 0.0
            song_v0_cab = sample_v0_cab_presence_for_ordinal(seed, ordinal) if production_fx else 0.0
            if noise_floor:
                song_nf_db, song_nf_type = sample_noise_floor_for_ordinal(seed, ordinal)
                song_nf_seed = derive_seed(seed, "noise-floor", ordinal)
            else:
                song_nf_db, song_nf_type, song_nf_seed = None, None, 0
            song_amp = sample_amp_profile_for_ordinal(seed, ordinal) if song_pcd else None
            song_codec = sample_codec_profile_for_ordinal(seed, ordinal) if codec_aug else "clean"
            native_jobs.append({
                "ordinal": ordinal,
                "track_paths": track_paths,
                "out_mix_flac_path": str(song_dir / "mix.flac"),
                "mix_config": {
                    "sample_rate_hz": int(effective_profile["sample_rate_hz"]),
                    "bit_depth": int(effective_profile["bit_depth"]),
                    "channels": int(effective_profile["channels"]),
                    "loudness_target_lufs": float(effective_profile["loudness_target_lufs"]),
                    "true_peak_ceiling_dbtp": float(effective_profile["true_peak_ceiling_dbtp"]),
                    "role_gains_db": {str(k): float(v) for k, v in song_gains.items()},
                    "reverb": reverb_norm,
                    "detune_cents": 0.0 if stems_detuned else float(song_detune),
                    "production_fx": bool(production_fx),
                    "eq_tilt_db": float(song_eq_tilt),
                    "v0_cab_presence_db": float(song_v0_cab),
                    "power_chord_distortion": bool(song_pcd),
                    "amp_profile": str(song_amp or ""),
                    "codec_profile": "vintage_lofi" if song_codec == "vintage_lofi" else "",
                    "noise_floor_db": float(song_nf_db) if song_nf_db is not None else -120.0,
                    "noise_floor_type": str(song_nf_type or ""),
                    "noise_seed": int(song_nf_seed),
                },
            })
            per_song_meta[ordinal] = (selected_roles, song_gains, jitter, song_detune, song_eq_tilt, song_pcd, song_amp, song_codec, song_nf_db, song_nf_type)

    if can_use_native_mix:
        batch_outs = pcg_native.mix_stems_batch(native_jobs, max(1, workers))
        rt_tasks = [
            (bo, per_song_meta[bo["ordinal"]][7])
            for bo in batch_outs
            if per_song_meta[bo["ordinal"]][7].startswith(("mp3_", "aac_"))
        ]
        if rt_tasks:
            def _do_mix_rt(item):
                bo_item, cprof = item
                p = Path(bo_item["mix_flac"]["path"])
                _apply_lossy_codec_roundtrip(ffmpeg, p, cprof, effective_profile)
                bo_item["mix_flac"]["sha256"] = _sha256_file(p)
            with ThreadPoolExecutor(max_workers=max(1, workers)) as tex:
                list(tex.map(_do_mix_rt, rt_tasks))
        total_decode_ms = 0.0
        total_dsp_ms = 0.0
        total_flac_ms = 0.0
        for bo in batch_outs:
            ordinal = bo["ordinal"]
            total_decode_ms += float(bo.get("decode_ms", 0.0))
            total_dsp_ms += float(bo.get("dsp_ms", 0.0))
            total_flac_ms += float(bo.get("flac_ms", 0.0))
            selected_roles, song_gains, jitter, song_detune, song_eq_tilt, song_pcd, song_amp, song_codec, song_nf_db, song_nf_type = per_song_meta[ordinal]
            audio_records[str(ordinal)] = {
                "render_seed": derive_seed(seed, "audio-render", ordinal),
                "selected_roles": list(selected_roles),
                "stems": bo["stem_records"],
                "mix": bo["mix_flac"],
                "format": effective_profile["format"],
                "sample_rate_hz": effective_profile["sample_rate_hz"],
                "bit_depth": effective_profile["bit_depth"],
                "channels": effective_profile["channels"],
                "tail_policy": effective_profile["tail_policy"],
                "role_gains_db": {
                    role: song_gains[role]
                    for role in selected_roles
                },
                "gain_jitter_applied_db": {
                    role: jitter[role]
                    for role in selected_roles
                },
                "detune_cents_applied": song_detune,
                "reverb_applied": reverb,
                "production_fx_applied": production_fx,
                "eq_tilt_db_applied": song_eq_tilt,
                "power_chord_distortion_applied": song_pcd,
                "amp_profile_applied": song_amp,
                "codec_aug_applied": song_codec,
                "noise_floor_db_applied": song_nf_db,
                "noise_floor_type": song_nf_type,
            }
        native_timing_ms = {
            "decode_ms": total_decode_ms,
            "mix_dsp_ms": total_dsp_ms,
            "mix_flac_ms": total_flac_ms,
        }
    elif workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for ordinal_key, record in executor.map(
                _mix_song_from_stems_worker, song_args
            ):
                audio_records[ordinal_key] = record
                completed += 1
                if completed % log_interval == 0 or completed == total:
                    print(
                        f"  [audio:mix] {completed}/{total} songs mixed ({completed/total*100:.1f}%)",
                        flush=True,
                    )
    else:
        for args in song_args:
            ordinal_key, record = _mix_song_from_stems(*args)
            audio_records[ordinal_key] = record
            completed += 1
            if completed % log_interval == 0 or completed == total:
                print(
                    f"  [audio:mix] {completed}/{total} songs mixed ({completed/total*100:.1f}%)",
                    flush=True,
                )

    mixer_graph = "role_gain -> amix"
    if reverb and reverb.lower() not in ("none", "off", "false"):
        mixer_graph += " -> afir"
    if not stems_detuned and abs(detune_cents) > 0.001:
        mixer_graph += " -> asetrate/aresample"
    elif stems_detuned and abs(detune_cents) > 0.001:
        mixer_graph += " -> fluidsynth_tuning"
    if production_fx:
        mixer_graph += " -> eq_tilt -> tape_sat -> compand"
    if power_chord_distortion:
        mixer_graph += " -> power_chord_distortion"
    mixer_graph += " -> loudnorm"

    result = {
        "mixer": {
            "engine": "ffmpeg",
            "executable": ffmpeg,
            "version": ffmpeg_version,
            "graph": mixer_graph,
        },
        "profile": effective_profile,
        "profile_id": effective_profile["profile_id"],
        "seed_derivation_version": SEED_DERIVATION_VERSION,
        "output_dir": str(root),
        "gain_jitter_db": gain_jitter_db,
        "reverb": reverb,
        "detune_cents": detune_cents,
        "production_fx": production_fx,
        "power_chord_distortion": power_chord_distortion,
        "records": audio_records,
    }
    if renderer_info is not None:
        if isinstance(renderer_info, Mapping):
            result["renderer"] = dict(renderer_info)
        elif isinstance(renderer_info, list):
            result["renderer"] = [dict(r) if isinstance(r, Mapping) else r for r in renderer_info]
        else:
            result["renderer"] = renderer_info
    else:
        result["renderer"] = {
            "engine": "FluidSynth",
            "reused_stems": True,
        }
    if asset_info is not None:
        if isinstance(asset_info, Mapping):
            result["asset"] = dict(asset_info)
        elif isinstance(asset_info, list):
            result["asset"] = [dict(a) if isinstance(a, Mapping) else a for a in asset_info]
        else:
            result["asset"] = asset_info
    if native_timing_ms is not None:
        result["native_timing_ms"] = native_timing_ms
    return result


def _load_midi_records(
    manifest: Mapping[str, Any],
    midi_dir: Path,
) -> dict[str, Any]:
    sound_design = manifest.get("sound_design", {})
    midi = sound_design.get("midi", {}) if isinstance(sound_design, Mapping) else {}
    if isinstance(midi, Mapping):
        roles = midi.get("roles")
        if isinstance(roles, Mapping):
            result: dict[str, Any] = {
                str(key): value for key, value in roles.items()
            }
            if isinstance(midi.get("records"), Mapping):
                result["mixed"] = midi["records"]
            return result
        records = midi.get("records")
        if isinstance(records, Mapping):
            return {"mixed": records}

    records = manifest.get("records")
    if not isinstance(records, list):
        raise ValueError("manifest has no records")
    mixed: dict[str, dict[str, str]] = {}
    for record in records:
        if not isinstance(record, Mapping) or not isinstance(record.get("ordinal"), int):
            raise ValueError("manifest records must contain integer ordinals")
        ordinal = record["ordinal"]
        path = midi_dir / f"START_SONG_{ordinal}.mid"
        mixed[str(ordinal)] = {"path": str(path.resolve())}
    return {"mixed": mixed}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render MIDI stems and mixes with FluidSynth and ffmpeg."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--midi-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--soundfont", default=None)
    parser.add_argument("--soundfonts", nargs="*", default=None)
    parser.add_argument("--soundfont-dir", default=None)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--fluidsynth", default="fluidsynth")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--gain-jitter-db", type=float, default=0.0)
    parser.add_argument("--reverb", default=None, help="Convolution reverb type ('studio', 'room', 'hall', 'plate')")
    parser.add_argument("--detune-cents", type=float, default=0.0)
    parser.add_argument(
        "--no-mix",
        action="store_true",
        help="Skip rendering full mix.flac (stems only).",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "native", "python"),
        default=None,
        help="Execution backend (auto, native, python).",
    )
    args = parser.parse_args()
    from pcg_backend import backend_override
    with backend_override(args.backend):
        _run_main(args)


def _run_main(args: argparse.Namespace) -> None:

    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    seed = manifest.get("seed") if args.seed is None else args.seed
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("audio rendering requires an integer seed")
    midi_records = _load_midi_records(manifest, Path(args.midi_dir))
    audio = render_audio_bundle(
        manifest,
        midi_records,
        args.output_dir,
        soundfont=args.soundfont,
        soundfonts=args.soundfonts,
        soundfont_dir=args.soundfont_dir,
        seed=seed,
        fluidsynth_bin=args.fluidsynth,
        ffmpeg_bin=args.ffmpeg,
        render_mix=not args.no_mix,
        gain_jitter_db=args.gain_jitter_db,
        reverb=args.reverb,
        detune_cents=args.detune_cents,
    )
    manifest["sound_design"] = dict(manifest.get("sound_design", {}))
    manifest["sound_design"]["audio_rendered"] = True
    manifest["sound_design"]["stage"] = "audio"
    manifest["sound_design"]["audio"] = audio
    for record in manifest["records"]:
        ordinal = str(record["ordinal"])
        record["audio_rendered"] = True
        record["audio"] = audio["records"][ordinal]
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
