#!/usr/bin/env python3
"""Deterministic GM SoundFont fetcher, linker & SHA-256 verifier (Spec 23 §5).

Avoids redistributing .sf2 binaries in Git/Zenodo archives while enabling one-command
reproducible setup and license attribution verification against sound_design.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sound_design import SOUNDFONT_ATTRIBUTIONS

# Direct download / system-link recipes for the active GM SoundFont ensemble
SOUNDFONT_SOURCES: dict[str, dict[str, str | None]] = {
    "MuseScore_General_Full.sf2": {
        "system_path": "/usr/share/sounds/sf2/MuseScore_General_Full.sf2",
        "download_url": None,
        "manual_hint": "sudo apt install -y musescore-general-soundfont-lossless",
    },
    "GeneralUser_GS.sf2": {
        "system_path": None,
        "download_url": "https://raw.githubusercontent.com/mrbumpy409/GeneralUser-GS/main/GeneralUser-GS.sf2",
        "manual_hint": "https://schristiancollins.com/generaluser.php",
    },
    "TimGM6mb.sf2": {
        "system_path": "/usr/share/sounds/sf2/TimGM6mb.sf2",
        "download_url": "https://raw.githubusercontent.com/arbruijn/TimGM6mb/master/TimGM6mb.sf2",
        "manual_hint": "sudo apt install -y timgm6mb-soundfont",
    },
    "FatBoy-v0.786.sf2": {
        "system_path": None,
        "download_url": None,
        "manual_hint": "Download from https://fatboy.site/ and place FatBoy-v0.786.sf2 in ./soundfonts/",
    },
    "Musyng_Kite.sf2": {
        "system_path": None,
        "download_url": None,
        "manual_hint": "Download Musyng_Kite.sfpack from https://musical-artifacts.com/artifacts/1229, unpack to Musyng_Kite.sf2, and place in ./soundfonts/",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_soundfonts(
    soundfont_dir: Path,
    *,
    check_only: bool = False,
    write_manifest: Path | None = None,
) -> tuple[bool, list[dict[str, str]]]:
    soundfont_dir = soundfont_dir.expanduser().resolve()
    if not check_only:
        soundfont_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, str]] = []
    all_present = True

    for filename, src in SOUNDFONT_SOURCES.items():
        dest = soundfont_dir / filename
        if not dest.is_file() and not check_only:
            sys_path = Path(src["system_path"]) if src["system_path"] else None
            if sys_path is not None and sys_path.is_file():
                dest.symlink_to(sys_path)
                print(f"[link]     {filename} -> {sys_path}")
            elif src["download_url"]:
                print(f"[download] {filename} <- {src['download_url']}")
                urllib.request.urlretrieve(src["download_url"], dest)
            else:
                print(f"[manual]   {filename}: {src['manual_hint']}")

        attr = SOUNDFONT_ATTRIBUTIONS.get(filename, {})
        if dest.is_file():
            digest = sha256_file(dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            rec = {
                "filename": filename,
                "status": "present",
                "path": str(dest.resolve()),
                "size_mb": f"{size_mb:.2f}",
                "sha256": digest,
                "license": attr.get("license", "unknown"),
                "attribution": attr.get("attribution", ""),
            }
            print(f"[OK]       {filename:<28} {size_mb:6.2f} MB  sha256={digest[:16]}...  ({rec['license']})")
        else:
            all_present = False
            rec = {
                "filename": filename,
                "status": "missing",
                "manual_hint": str(src["manual_hint"] or ""),
                "license": attr.get("license", "unknown"),
            }
            print(f"[MISSING]  {filename:<28} -> {rec['manual_hint']}")
        records.append(rec)

    if write_manifest is not None:
        write_manifest.parent.mkdir(parents=True, exist_ok=True)
        write_manifest.write_text(json.dumps({"soundfonts": records}, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote SoundFont manifest -> {write_manifest}")

    return all_present, records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--soundfont-dir", default=str(REPO_ROOT / "soundfonts"), help="Target SoundFont directory.")
    parser.add_argument("--check-only", action="store_true", help="Verify installed SoundFonts & SHA-256 without downloading.")
    parser.add_argument("--write-manifest", default=None, help="Optional JSON path to write SHA-256 + attribution manifest.")
    args = parser.parse_args()

    ok, _ = ensure_soundfonts(
        Path(args.soundfont_dir),
        check_only=args.check_only,
        write_manifest=Path(args.write_manifest) if args.write_manifest else None,
    )
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
