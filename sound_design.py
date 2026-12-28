"""Versioned sound-design contracts shared by corpus rendering stages."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
SEED_DERIVATION_VERSION = "fnv1a64-v1"
CONDITION_ROLES = {
    "cb": ("V0", "V1"),
    "cbp": ("V0", "V1", "V9"),
    "cbm": ("V0", "V1", "V2"),
    "cbmp": ("V0", "V1", "V2", "V9"),
    "naturalistic": ("V0", "V1", "V2", "V9"),
}
REFERENCE_RENDER_PROFILE = {
    "profile_id": "reference-transparent-v1",
    "reproducibility_class": "canonical",
    "format": "flac",
    "sample_rate_hz": 22050,
    "bit_depth": 16,
    "channels": 1,
    "start_padding_frames": 0,
    "tail_policy": "preserve_release",
    "loudness_target_lufs": -18.0,
    "true_peak_ceiling_dbtp": -1.0,
    "role_gains_db": {"V0": 0.0, "V1": -0.5, "V2": -0.5, "V9": -1.0},
}
ASSET_REGISTRY = {
    "general-midi-fallback-v1": {
        "asset_id": "general-midi-fallback-v1",
        "release": "general-midi-programs",
        "license": "renderer-dependent; non-audio symbolic fallback",
        "renderer": "General MIDI",
        "reproducibility_class": "canonical",
    },
}

# Spec 21 §5.1.B: SoundFont Attribution & License Registry
SOUNDFONT_ATTRIBUTIONS: dict[str, dict[str, str]] = {
    "MuseScore_General_Full.sf2": {
        "name": "MuseScore General HQ (v0.2.1)",
        "author": "S. Christian Collins, Frank Wen, Michael Cowgill, Amir Oosman & contributors",
        "license": "MIT (with CC0 drumline and Public Domain piano samples)",
        "source_url": "https://musescore.org/en/handbook/3/soundfonts-and-sfz-files",
        "attribution": "MuseScore_General_HQ by S. Christian Collins; based on Fluid (R3) GM by Frank Wen (MIT/CC0/PD).",
    },
    "GeneralUser_GS.sf2": {
        "name": "GeneralUser GS (v2.0.3)",
        "author": "S. Christian Collins",
        "license": "GeneralUser GS License v2.0 (free for private and commercial music creation)",
        "source_url": "https://schristiancollins.com/generaluser.php",
        "attribution": "GeneralUser GS by S. Christian Collins (1997-2025), GeneralUser GS License v2.0.",
    },
    "TimGM6mb.sf2": {
        "name": "TimGM6mb",
        "author": "Tim Brechbill",
        "license": "GPL-2.0",
        "source_url": "https://packages.debian.org/timgm6mb-soundfont",
        "attribution": "TimGM6mb SoundFont by Tim Brechbill (GPL-2.0).",
    },
    "FatBoy-v0.786.sf2": {
        "name": "Fat Boy (v0.786)",
        "author": "Chris Wadge & contributors",
        "license": "Free for any use (no resale of the SoundFont itself)",
        "source_url": "https://fatboy.site/",
        "attribution": "Fat Boy SoundFont v0.786 by Chris Wadge & contributors (2018).",
    },
    "Musyng_Kite.sf2": {
        "name": "Musyng Kite",
        "author": "Musyng Kite contributors (via Musical Artifacts)",
        "license": "Free / Redistributable with attribution",
        "source_url": "https://musical-artifacts.com/artifacts/1229",
        "attribution": "Musyng Kite GM SoundFont (Musical Artifacts).",
    },
    "FluidR3_GM.sf2": {
        "name": "Fluid R3 GM",
        "author": "Frank Wen (2000-2002, 2008); Toby Smithe (2008)",
        "license": "MIT",
        "source_url": "https://packages.debian.org/fluid-soundfont-gm",
        "attribution": "Fluid (R3) General MIDI SoundFont by Frank Wen (MIT).",
    },
}

# Spec 19 §4.3 / Spec 21 §4.2: Multi-amp power chord guitar distortion profiles
POWER_CHORD_DISTORTION_FILTER = (
    "lowshelf=f=100:g=-3.0,"  # cut sub-mud before clipping
    "aeval='(3/2)*val(0)*(1-(val(0)*val(0))/3)':c=same,"  # cubic soft-clipping overdrive
    "highshelf=f=5000:g=-2.5,"  # gentle cabinet roll-off preserving upper clarity
    "lowshelf=f=250:g=1.0"     # controlled body resonance
)
POWER_CHORD_AMP_FILTERS: dict[str, str] = {
    "clean_crunch": (
        "lowshelf=f=100:g=-2.0,"
        "aeval='1.2*val(0)*(1-(val(0)*val(0))/4)':c=same,"
        "highshelf=f=5500:g=-1.5"
    ),
    "classic_rock": POWER_CHORD_DISTORTION_FILTER,
    "high_gain_metal": (
        "lowshelf=f=110:g=-3.5,"
        "aeval='tanh(3.2*val(0))':c=same,"
        "equalizer=f=800:t=q:w=1.0:g=-3.0,"
        "lowpass=f=4200"
    ),
    "acoustic_dry": "",
}


def soundfont_asset_manifest(
    soundfont: str | Path,
    *,
    asset_id: str | None = None,
    release: str | None = None,
    license_name: str | None = None,
) -> dict[str, str]:
    """Describe a concrete SoundFont with registry attribution when known."""
    path = Path(soundfont).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SoundFont is missing: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    attr = SOUNDFONT_ATTRIBUTIONS.get(path.name, {})
    manifest = {
        "asset_id": asset_id or f"soundfont-{digest[:16]}",
        "release": release or attr.get("name") or path.name,
        "license": license_name or attr.get("license") or "user-supplied; verify before redistribution",
        "renderer": "FluidSynth",
        "path": str(path),
        "sha256": digest,
        "reproducibility_class": "canonical",
    }
    if attr:
        manifest["author"] = attr["author"]
        manifest["attribution"] = attr["attribution"]
        manifest["source_url"] = attr["source_url"]
    return manifest


def derive_seed(root_seed: int, domain: str, ordinal: int) -> int:
    """Derive a stable Java-compatible non-negative seed."""
    if isinstance(root_seed, bool) or not isinstance(root_seed, int):
        raise ValueError("root_seed must be an integer")
    payload = f"{root_seed}:{domain}:{ordinal}".encode("utf-8")
    value = 0xcbf29ce484222325
    for byte in payload:
        value ^= byte
        value = (value * 0x100000001b3) & ((1 << 64) - 1)
    return value & ((1 << 63) - 1)


def config_sha256(config: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def parameter_manifest(
    *,
    config: dict[str, Any],
    source_manifests: list[dict[str, str]],
) -> dict[str, Any]:
    """Build the closed-world portion of a render manifest."""
    return {
        "schema_version": SCHEMA_VERSION,
        "completeness": "closed_world",
        "effective_config_sha256": config_sha256(config),
        "unresolved_parameters": [],
        "defaulted_parameters": [],
        "source_manifests": source_manifests,
        "parameter_sources": {
            key: "cli" for key in sorted(config)
        },
    }


def resolve_soundfonts(
    soundfont: str | Path | None = None,
    soundfonts: list[str | Path] | None = None,
    soundfont_dir: str | Path | None = None,
) -> list[Path]:
    """Resolve available General MIDI SoundFonts with clean fallback."""
    # Normalize empty/whitespace strings to None
    if soundfont is not None:
        soundfont_str = str(soundfont).strip()
        soundfont = soundfont_str if soundfont_str else None

    if soundfont_dir is not None:
        soundfont_dir_str = str(soundfont_dir).strip()
        soundfont_dir = soundfont_dir_str if soundfont_dir_str else None

    if soundfonts is not None:
        soundfonts = [sf for sf in soundfonts if str(sf).strip()]
        if not soundfonts:
            soundfonts = None

    candidates: list[Path] = []
    if soundfonts:
        for sf in soundfonts:
            p = Path(sf).expanduser().resolve()
            if p.is_file() and p not in candidates:
                candidates.append(p)
    elif soundfont_dir:
        pdir = Path(soundfont_dir).expanduser().resolve()
        if pdir.is_dir():
            for entry in sorted(pdir.glob("*.sf2")):
                ep = entry.resolve()
                if ep.is_file() and ep not in candidates:
                    candidates.append(ep)
    elif soundfont is not None:
        p = Path(soundfont).expanduser().resolve()
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            for entry in sorted(p.glob("*.sf2")):
                ep = entry.resolve()
                if ep.is_file() and ep not in candidates:
                    candidates.append(ep)

    if not candidates:
        if soundfont is not None:
            p = Path(soundfont).expanduser().resolve()
            raise FileNotFoundError(f"SoundFont is missing: {p}")
        if soundfont_dir is not None:
            pdir = Path(soundfont_dir).expanduser().resolve()
            raise FileNotFoundError(f"SoundFont directory contains no .sf2 files: {pdir}")
        # Default project and system search
        for default_path in (
            Path(__file__).resolve().parent / "soundfonts",
            "/usr/share/sounds/sf2/FluidR3_GM.sf2",
            "/usr/share/sounds/sf2/default-GM.sf2",
            Path.home() / ".gervill/soundbank-emg.sf2",
        ):
            p = Path(default_path).resolve()
            if p.is_dir():
                for entry in sorted(p.glob("*.sf2")):
                    ep = entry.resolve()
                    if ep.is_file() and ep not in candidates:
                        candidates.append(ep)
            elif p.is_file() and p not in candidates:
                candidates.append(p)

    return candidates


def sample_soundfont_for_ordinal(
    available_soundfonts: list[Path],
    root_seed: int,
    ordinal: int,
) -> Path:
    """Deterministically rotate SoundFonts across songs."""
    if not available_soundfonts:
        raise ValueError("available_soundfonts must not be empty")
    if len(available_soundfonts) == 1:
        return available_soundfonts[0]
    seed = derive_seed(root_seed, "soundfont-selection", ordinal)
    return available_soundfonts[seed % len(available_soundfonts)]


def sample_soundfont_for_role(
    available_soundfonts: list[Path],
    root_seed: int,
    ordinal: int,
    role: str,
) -> Path:
    """Deterministically sample an independent SoundFont per role (Spec 22 §5.1)."""
    if not available_soundfonts:
        raise ValueError("available_soundfonts must not be empty")
    if len(available_soundfonts) == 1:
        return available_soundfonts[0]
    seed = derive_seed(root_seed, f"soundfont-selection-{role}", ordinal)
    return available_soundfonts[seed % len(available_soundfonts)]


def sample_v0_cab_presence_for_ordinal(
    root_seed: int,
    ordinal: int,
    max_db: float = 1.5,
) -> float:
    """Deterministically sample subtle V0 amp/cab coloration (+/-1.5 dB @ 3 kHz, Spec 22 §5.3)."""
    if max_db <= 0.0:
        return 0.0
    seed = derive_seed(root_seed, "v0-cab-presence", ordinal)
    import random
    rng = random.Random(seed)
    return rng.uniform(-max_db, max_db)


def sample_gain_jitter_for_ordinal(
    root_seed: int,
    ordinal: int,
    gain_jitter_db: float = 3.0,
) -> dict[str, float]:
    """Deterministically jitter role gains per song in dB."""
    if gain_jitter_db <= 0.0:
        return {"V0": 0.0, "V1": 0.0, "V2": 0.0, "V9": 0.0}
    seed = derive_seed(root_seed, "role-gain-jitter", ordinal)
    import random
    rng = random.Random(seed)
    s = gain_jitter_db / 3.0
    return {
        "V0": rng.uniform(-3.0 * s, 3.0 * s),
        "V1": rng.uniform(-5.0 * s, 1.5 * s),
        "V2": rng.uniform(-3.0 * s, 4.0 * s),
        "V9": rng.uniform(-4.0 * s, 4.0 * s),
    }


def sample_noise_floor_for_ordinal(
    root_seed: int,
    ordinal: int,
    min_db: float = -76.0,
    max_db: float = -66.0,
) -> tuple[float, str]:
    """Deterministically sample per-song room/tape noise floor level (dBFS) and profile (Spec 21/22)."""
    seed = derive_seed(root_seed, "noise-floor", ordinal)
    import random
    rng = random.Random(seed)
    level_db = rng.uniform(min_db, max_db)
    noise_type = "pink" if rng.random() < 0.60 else "tape"
    return level_db, noise_type


def sample_amp_profile_for_ordinal(
    root_seed: int,
    ordinal: int,
) -> str:
    """Deterministically sample guitar amp/cabinet profile for power-chord songs (Spec 22 §5.4)."""
    seed = derive_seed(root_seed, "amp-profile", ordinal)
    import random
    rng = random.Random(seed)
    roll = rng.random()
    if roll < 0.20:
        return "clean_crunch"
    if roll < 0.55:
        return "classic_rock"
    if roll < 0.90:
        return "high_gain_metal"
    return "acoustic_dry"


def sample_codec_profile_for_ordinal(
    root_seed: int,
    ordinal: int,
) -> str:
    """Deterministically sample lossy codec / vintage bandwidth profile (Spec 21 §5.1.A)."""
    seed = derive_seed(root_seed, "codec-profile", ordinal)
    import random
    rng = random.Random(seed)
    roll = rng.random()
    if roll < 0.65:
        return "clean"
    if roll < 0.80:
        return rng.choice(("mp3_96", "mp3_128", "mp3_160"))
    if roll < 0.90:
        return rng.choice(("aac_96", "aac_128"))
    return "vintage_lofi"


def sample_detune_for_ordinal(
    root_seed: int,
    ordinal: int,
    detune_cents: float = 35.0,
) -> float:
    """Deterministically sample micro-tuning pitch drift in cents."""
    if detune_cents <= 0.0:
        return 0.0
    seed = derive_seed(root_seed, "detune-cents", ordinal)
    import random
    rng = random.Random(seed)
    return rng.uniform(-detune_cents, detune_cents)


def sample_eq_tilt_for_ordinal(
    root_seed: int,
    ordinal: int,
    min_tilt_db: float = 1.5,
    max_tilt_db: float = 3.0,
) -> float:
    """Deterministically sample high/low shelf EQ tilt around 1.5 kHz in dB (Spec 17 §4.3)."""
    seed = derive_seed(root_seed, "eq-tilt-jitter", ordinal)
    import random
    rng = random.Random(seed)
    magnitude = rng.uniform(min_tilt_db, max_tilt_db)
    sign = rng.choice([-1.0, 1.0])
    return sign * magnitude


