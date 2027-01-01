#!/usr/bin/env python3
"""Spec 23 Gate G0: Symbolic Corpus vs. 1,217 Real ACR Benchmark Overlap Auditor.

Audits candidate symbolic corpora (e.g. ireal-pro, weimar-jazz, chordonomicon,
pop909) against the full 1,217-song real ACR benchmark to detect and log:
  - Tier 1: Exact normalized (artist, title) overlaps (order-invariant artist tokens)
  - Tier 2: Fuzzy (artist, title) overlaps (e.g. spelling/subtitle variants)
  - Tier 3: Exact normalized title-only matches with different artist/composer strings
            (critical for catching composer-credited covers such as Lennon-McCartney
            in iReal Pro vs. The Beatles in Isophonics).

Emits a structured JSON audit & certificate (--out) plus a readable console summary
and an optional newline-delimited exclude list (--exclude-out) of JAMS stem IDs.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_REFS_DIR = (
    REPO_ROOT.parent
    / "ChordFormer-Artificial-Dataset-Benchmarking"
    / "chord_data_1217"
    / "references_v2"
)

_PAREN_RE = re.compile(r"\s*[\(\[\{][^)\]\}]*[\)\]\}]")
_FEAT_RE = re.compile(r"\b(?:feat\.?|ft\.?|featuring|with)\b.*$", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_LEAD_THE_RE = re.compile(r"^(?:the|a|an)\s+")
_TRAIL_ART_TITLE_RE = re.compile(r",\s*(?:the|a|an)\s*$", re.IGNORECASE)
_TRAIL_THE_RE = re.compile(r",?\s*\bthe$")
_LEADING_TRACK_NUM_RE = re.compile(r"^\d+[\s._-]+")
_RWC_RE = re.compile(r"^N\d{3}-M\d{2}-T\d{2}$", re.IGNORECASE)

# Very short/generic titles that frequently collide across unrelated songs in Tier 3
_GENERIC_TITLES = frozenset({
    "intro", "outro", "interlude", "untitled", "blues", "ballad", "waltz",
    "home", "time", "stay", "free", "love", "alone", "smile", "angel",
    "believe", "forever", "always", "never", "tonight", "today", "crazy",
    "hold on", "changes", "goodbye", "memories", "dreams", "without you",
    "someone", "everything", "nothing", "happy", "sorry", "you", "me", "one",
})


def strip_accents(text: str) -> str:
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def normalize_title(raw: str) -> str:
    s = strip_accents(raw or "").strip()
    s = s.replace("&", " and ")
    # Remove parentheticals like (Digitally Remastered 99), (Live), [Mono]
    s = _PAREN_RE.sub("", s)
    s = _FEAT_RE.sub("", s)
    # Strip trailing ", The" / ", A" / ", An" (common in iReal Pro titles)
    s = _TRAIL_ART_TITLE_RE.sub("", s).strip()
    # Strip leading track numbers if derived from filename (e.g. "09_-_Hold_Me_Tight")
    s = s.replace("_", " ")
    s = _LEADING_TRACK_NUM_RE.sub("", s).strip()
    s = s.lower()
    s = s.replace("'", "").replace("\u2019", "")
    s = _NON_ALNUM_RE.sub(" ", s)
    s = " ".join(s.split())
    s = _LEAD_THE_RE.sub("", s).strip()
    return s


def normalize_artist(raw: str) -> str:
    s = strip_accents(raw or "").strip()
    # Handle "Last, First" -> "First Last"
    if "," in s and s.count(",") == 1:
        left, right = [p.strip() for p in s.split(",", 1)]
        if left and right:
            s = f"{right} {left}"
    s = s.replace("&", " and ")
    s = _PAREN_RE.sub("", s)
    s = _FEAT_RE.sub("", s)
    s = s.lower()
    s = s.replace("'", "").replace("\u2019", "")
    s = _NON_ALNUM_RE.sub(" ", s)
    s = " ".join(s.split())
    s = _LEAD_THE_RE.sub("", s)
    s = _TRAIL_THE_RE.sub("", s)
    return " ".join(s.split())


def artist_tokens(norm_artist: str) -> frozenset[str]:
    stop = {"and", "the", "of", "band", "orchestra", "quartet", "quintet", "trio", "ensemble", "feat"}
    toks = {t for t in norm_artist.split() if len(t) > 1 and t not in stop}
    return frozenset(toks) if toks else frozenset(norm_artist.split())


def artists_match(a_norm: str, b_norm: str) -> tuple[bool, float]:
    if not a_norm or not b_norm:
        return False, 0.0
    if a_norm == b_norm:
        return True, 1.0
    ta, tb = artist_tokens(a_norm), artist_tokens(b_norm)
    if ta and tb:
        if ta == tb:
            return True, 1.0
        inter = len(ta & tb)
        union = len(ta | tb)
        jaccard = inter / union
        # Subset match when at least 2 tokens or single distinctive surname >= 5 chars matches
        if ta <= tb or tb <= ta:
            if inter >= 2 or (inter == 1 and max(len(t) for t in (ta & tb)) >= 5):
                return True, max(0.90, jaccard)
        if jaccard >= 0.50:
            return True, jaccard
    ratio = SequenceMatcher(None, a_norm, b_norm).ratio()
    return ratio >= 0.84, ratio


@dataclass(frozen=True)
class TrackRecord:
    track_id: str
    corpus: str
    artist: str
    title: str
    norm_artist: str
    norm_title: str
    source_path: str = ""
    genre: str = ""


def _load_billboard_meta(data_dir: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    csv_path = data_dir / "billboard" / "meta.csv"
    if not csv_path.is_file():
        return out
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            bid = (row.get("billboard_id") or "").strip()
            if bid.isdigit():
                out[str(int(bid))] = (
                    (row.get("track_performer") or "").strip(),
                    (row.get("track_title") or "").strip(),
                )
    return out


def load_benchmark_1217(
    refs_dir: Path,
    *,
    data_dir: Path,
    include_legacy_pop_meta: bool = False,
) -> tuple[list[TrackRecord], dict[str, int]]:
    if not refs_dir.is_dir():
        raise FileNotFoundError(f"1,217 benchmark references_v2 dir not found: {refs_dir}")

    bb_map = _load_billboard_meta(data_dir)
    records: list[TrackRecord] = []
    stats = {
        "total_jams": 0,
        "resolved_from_jams": 0,
        "resolved_from_billboard_meta": 0,
        "unresolved_rwc_pop": 0,
        "unresolved_other": 0,
        "legacy_meta_added": 0,
    }

    for jp in sorted(refs_dir.glob("*.jams")):
        stats["total_jams"] += 1
        d = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
        fm = d.get("file_metadata") or {}
        sb = d.get("sandbox") or {}
        artist = str(fm.get("artist") or "").strip()
        title = str(fm.get("title") or "").strip()
        orig = str(sb.get("original_filename") or "").strip()
        corpus = "1217"
        for ann in d.get("annotations") or []:
            if ann.get("namespace") in ("chord", "chord_harte"):
                c = (ann.get("annotation_metadata") or {}).get("corpus")
                if c:
                    corpus = str(c)
                    break

        if not title and orig.isdigit() and str(int(orig)) in bb_map:
            artist, title = bb_map[str(int(orig))]
            stats["resolved_from_billboard_meta"] += 1
        elif title:
            stats["resolved_from_jams"] += 1
        elif _RWC_RE.match(orig):
            stats["unresolved_rwc_pop"] += 1
            title = orig
        else:
            stats["unresolved_other"] += 1
            title = orig

        records.append(TrackRecord(
            track_id=jp.stem,
            corpus=corpus,
            artist=artist,
            title=title,
            norm_artist=normalize_artist(artist),
            norm_title=normalize_title(title),
            source_path=str(jp),
        ))

    if include_legacy_pop_meta:
        for sub, a_col, t_col in (
            ("billboard", "track_performer", "track_title"),
            ("isophonics", "file_performer", "file_title"),
        ):
            mp = data_dir / sub / "meta.csv"
            if mp.is_file():
                with mp.open("r", encoding="utf-8", errors="replace") as f:
                    for row in csv.DictReader(f):
                        art = (row.get(a_col) or "").strip()
                        tit = (row.get(t_col) or "").strip()
                        if tit:
                            records.append(TrackRecord(
                                track_id=str(row.get("id") or f"{sub}_meta"),
                                corpus=f"legacy_{sub}",
                                artist=art,
                                title=tit,
                                norm_artist=normalize_artist(art),
                                norm_title=normalize_title(tit),
                                source_path=str(mp),
                            ))
                            stats["legacy_meta_added"] += 1

    return records, stats


def load_source_corpus(
    corpus_name: str,
    *,
    data_dir: Path,
    norm_dir: Path,
) -> list[TrackRecord]:
    meta_by_id: dict[str, dict[str, str]] = {}
    meta_csv = data_dir / corpus_name / "meta.csv"
    if meta_csv.is_file():
        with meta_csv.open("r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                rid = (row.get("id") or "").strip()
                if rid:
                    meta_by_id[rid] = row

    jams_dir = norm_dir / corpus_name / "jams"
    jams_files = sorted(jams_dir.glob("*.jams")) if jams_dir.is_dir() else []

    records: list[TrackRecord] = []
    if jams_files:
        for jp in jams_files:
            stem = jp.stem
            row = meta_by_id.get(stem, {})
            artist = (
                row.get("artists")
                or row.get("artist")
                or row.get("performers")
                or row.get("track_performer")
                or row.get("file_performer")
                or ""
            ).strip()
            title = (
                row.get("title")
                or row.get("track_title")
                or row.get("file_title")
                or ""
            ).strip()
            genre = (row.get("genre") or "").strip()
            if not artist or not title:
                try:
                    d = json.loads(jp.read_text(encoding="utf-8", errors="replace"))
                    fm = d.get("file_metadata") or {}
                    artist = artist or str(fm.get("artist") or "").strip()
                    title = title or str(fm.get("title") or "").strip()
                except Exception:
                    pass
            records.append(TrackRecord(
                track_id=stem,
                corpus=corpus_name,
                artist=artist,
                title=title,
                norm_artist=normalize_artist(artist),
                norm_title=normalize_title(title),
                source_path=str(jp),
                genre=genre,
            ))
    elif meta_by_id:
        for rid, row in sorted(meta_by_id.items()):
            artist = (
                row.get("artists")
                or row.get("artist")
                or row.get("performers")
                or row.get("track_performer")
                or row.get("file_performer")
                or ""
            ).strip()
            title = (
                row.get("title")
                or row.get("track_title")
                or row.get("file_title")
                or ""
            ).strip()
            genre = (row.get("genre") or "").strip()
            records.append(TrackRecord(
                track_id=rid,
                corpus=corpus_name,
                artist=artist,
                title=title,
                norm_artist=normalize_artist(artist),
                norm_title=normalize_title(title),
                source_path=str(meta_csv),
                genre=genre,
            ))
    else:
        raise FileNotFoundError(
            f"Corpus {corpus_name!r} not found in {jams_dir} or {meta_csv}"
        )

    return records


def audit_corpus_against_benchmark(
    source_records: list[TrackRecord],
    bench_records: list[TrackRecord],
    *,
    fuzzy_title_threshold: float = 0.86,
) -> dict[str, Any]:
    bench_by_title: dict[str, list[TrackRecord]] = {}
    bench_with_title: list[TrackRecord] = []
    for br in bench_records:
        if not br.norm_title or _RWC_RE.match(br.title):
            continue
        bench_by_title.setdefault(br.norm_title, []).append(br)
        bench_with_title.append(br)

    tier1_exact: list[dict[str, Any]] = []
    tier2_fuzzy: list[dict[str, Any]] = []
    tier3_title_only: list[dict[str, Any]] = []

    for sr in source_records:
        if not sr.norm_title:
            continue

        # Tier 1 & Tier 3: exact normalized title match
        exact_title_hits = bench_by_title.get(sr.norm_title, [])
        matched_tier1 = False
        for br in exact_title_hits:
            art_ok, art_score = artists_match(sr.norm_artist, br.norm_artist)
            if art_ok:
                tier1_exact.append({
                    "tier": "tier1_exact_artist_title",
                    "source_id": sr.track_id,
                    "source_corpus": sr.corpus,
                    "source_genre": sr.genre,
                    "source_artist": sr.artist,
                    "source_title": sr.title,
                    "bench_id": br.track_id,
                    "bench_corpus": br.corpus,
                    "bench_artist": br.artist,
                    "bench_title": br.title,
                    "artist_score": round(art_score, 3),
                    "title_score": 1.0,
                })
                matched_tier1 = True
                break
        if matched_tier1:
            continue

        if exact_title_hits:
            # Record exact normalized title match with differing artist/composer (e.g. Lennon-McCartney vs The Beatles)
            br = exact_title_hits[0]
            tier3_title_only.append({
                "tier": "tier3_exact_title_diff_artist",
                "is_generic_title": sr.norm_title in _GENERIC_TITLES or len(sr.norm_title) <= 4,
                "source_id": sr.track_id,
                "source_corpus": sr.corpus,
                "source_genre": sr.genre,
                "source_artist": sr.artist,
                "source_title": sr.title,
                "bench_id": br.track_id,
                "bench_corpus": br.corpus,
                "bench_artist": br.artist,
                "bench_title": br.title,
                "norm_title": sr.norm_title,
            })
            continue

        # Tier 2: fuzzy title + matching artist (only check when length is close)
        if not sr.norm_artist or len(sr.norm_title) < 4:
            continue
        best_hit: tuple[float, float, TrackRecord] | None = None
        sr_len = len(sr.norm_title)
        for br in bench_with_title:
            if not br.norm_artist:
                continue
            if abs(len(br.norm_title) - sr_len) > max(4, int(0.25 * max(sr_len, len(br.norm_title)))):
                continue
            art_ok, art_score = artists_match(sr.norm_artist, br.norm_artist)
            if not art_ok:
                continue
            t_score = SequenceMatcher(None, sr.norm_title, br.norm_title).ratio()
            if t_score >= fuzzy_title_threshold:
                if best_hit is None or t_score > best_hit[0]:
                    best_hit = (t_score, art_score, br)
        if best_hit is not None:
            t_score, art_score, br = best_hit
            tier2_fuzzy.append({
                "tier": "tier2_fuzzy_artist_title",
                "source_id": sr.track_id,
                "source_corpus": sr.corpus,
                "source_genre": sr.genre,
                "source_artist": sr.artist,
                "source_title": sr.title,
                "bench_id": br.track_id,
                "bench_corpus": br.corpus,
                "bench_artist": br.artist,
                "bench_title": br.title,
                "artist_score": round(art_score, 3),
                "title_score": round(t_score, 3),
            })

    non_generic_t3 = [r for r in tier3_title_only if not r["is_generic_title"]]
    generic_t3 = [r for r in tier3_title_only if r["is_generic_title"]]

    return {
        "source_tracks_audited": len(source_records),
        "tier1_exact_count": len(tier1_exact),
        "tier2_fuzzy_count": len(tier2_fuzzy),
        "tier3_title_only_non_generic_count": len(non_generic_t3),
        "tier3_title_only_generic_count": len(generic_t3),
        "tier1_exact": tier1_exact,
        "tier2_fuzzy": tier2_fuzzy,
        "tier3_title_only_non_generic": non_generic_t3,
        "tier3_title_only_generic": generic_t3,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--corpora",
        default="ireal-pro",
        help="Comma-separated list of source corpus directory names under data/ and data_normalized/ (default: ireal-pro).",
    )
    parser.add_argument(
        "--refs-dir",
        default=str(DEFAULT_REFS_DIR),
        help="Path to ChordFormer 1,217 benchmark references_v2 JAMS directory.",
    )
    parser.add_argument(
        "--data-dir",
        default=str(REPO_ROOT / "data"),
        help="Path to local data/ directory with meta.csv files.",
    )
    parser.add_argument(
        "--norm-dir",
        default=str(REPO_ROOT / "data_normalized"),
        help="Path to local data_normalized/ directory with JAMS files.",
    )
    parser.add_argument(
        "--include-legacy-pop-meta",
        action="store_true",
        help="Also include full data/billboard/meta.csv and data/isophonics/meta.csv in the blocklist.",
    )
    parser.add_argument(
        "--fuzzy-threshold",
        type=float,
        default=0.86,
        help="Minimum title SequenceMatcher ratio for Tier 2 fuzzy match (default: 0.86).",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional path to write full JSON overlap audit report & certificate.",
    )
    parser.add_argument(
        "--exclude-out",
        default=None,
        help="Optional path to write newline-separated JAMS stem IDs to exclude (Tier 1 + Tier 2 + non-generic Tier 3 if --strict-title-exclude).",
    )
    parser.add_argument(
        "--strict-title-exclude",
        action="store_true",
        help="Include non-generic Tier 3 (exact title, different artist/composer) hits in --exclude-out.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    norm_dir = Path(args.norm_dir).expanduser().resolve()
    refs_dir = Path(args.refs_dir).expanduser().resolve()

    bench_records, bench_stats = load_benchmark_1217(
        refs_dir,
        data_dir=data_dir,
        include_legacy_pop_meta=args.include_legacy_pop_meta,
    )

    corpora = [c.strip() for c in args.corpora.split(",") if c.strip()]
    per_corpus: dict[str, Any] = {}
    all_confirmed_ids: list[str] = []
    all_strict_ids: list[str] = []

    print(
        f"Loaded 1,217 benchmark: {bench_stats['total_jams']} JAMS "
        f"({bench_stats['resolved_from_jams']} JAMS meta + "
        f"{bench_stats['resolved_from_billboard_meta']} Billboard meta + "
        f"{bench_stats['unresolved_rwc_pop']} RWC-Pop N### IDs, "
        f"{bench_stats['unresolved_other']} other)"
    )

    for corpus_name in corpora:
        src = load_source_corpus(corpus_name, data_dir=data_dir, norm_dir=norm_dir)
        res = audit_corpus_against_benchmark(
            src,
            bench_records,
            fuzzy_title_threshold=args.fuzzy_threshold,
        )
        per_corpus[corpus_name] = res
        c_ids = [r["source_id"] for r in res["tier1_exact"]] + [r["source_id"] for r in res["tier2_fuzzy"]]
        t3_ids = [r["source_id"] for r in res["tier3_title_only_non_generic"]]
        all_confirmed_ids.extend(c_ids)
        all_strict_ids.extend(c_ids + t3_ids)

        print(f"\n=== Corpus: {corpus_name} ({res['source_tracks_audited']} tracks) ===")
        print(f"  Tier 1 (exact artist+title)             : {res['tier1_exact_count']}")
        print(f"  Tier 2 (fuzzy artist+title >= {args.fuzzy_threshold:.2f})     : {res['tier2_fuzzy_count']}")
        print(f"  Tier 3 (exact title, diff artist/comp.) : {res['tier3_title_only_non_generic_count']} non-generic (+ {res['tier3_title_only_generic_count']} generic)")

        if res["tier1_exact"]:
            print("  --- Tier 1 Exact Matches ---")
            for m in res["tier1_exact"]:
                print(
                    f"    [{m['source_id']}] {m['source_artist']} — {m['source_title']} ({m['source_genre']}) "
                    f"<=> [{m['bench_id']} / {m['bench_corpus']}] {m['bench_artist']} — {m['bench_title']}"
                )
        if res["tier2_fuzzy"]:
            print("  --- Tier 2 Fuzzy Matches ---")
            for m in res["tier2_fuzzy"]:
                print(
                    f"    [{m['source_id']}] {m['source_artist']} — {m['source_title']} ({m['source_genre']}) "
                    f"<=> [{m['bench_id']} / {m['bench_corpus']}] {m['bench_artist']} — {m['bench_title']} "
                    f"(art={m['artist_score']}, tit={m['title_score']})"
                )
        if res["tier3_title_only_non_generic"]:
            print("  --- Tier 3 Exact-Title / Different-Artist Review (e.g. composer credits & covers) ---")
            for m in res["tier3_title_only_non_generic"]:
                print(
                    f"    [{m['source_id']}] {m['source_artist']} — {m['source_title']} ({m['source_genre']}) "
                    f"<=> [{m['bench_id']} / {m['bench_corpus']}] {m['bench_artist']} — {m['bench_title']}"
                )

    report = {
        "benchmark_stats": bench_stats,
        "corpora_audited": corpora,
        "confirmed_overlap_count": len(all_confirmed_ids),
        "strict_overlap_count": len(all_strict_ids),
        "certified_clean": len(all_confirmed_ids) == 0,
        "confirmed_overlap_ids": sorted(set(all_confirmed_ids)),
        "strict_overlap_ids": sorted(set(all_strict_ids)),
        "per_corpus": per_corpus,
    }

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON audit report -> {out_path}")

    if args.exclude_out:
        ex_path = Path(args.exclude_out).expanduser().resolve()
        ex_path.parent.mkdir(parents=True, exist_ok=True)
        ids = report["strict_overlap_ids"] if args.strict_title_exclude else report["confirmed_overlap_ids"]
        ex_path.write_text("\n".join(ids) + ("\n" if ids else ""), encoding="utf-8")
        print(f"Wrote {len(ids)} excluded track IDs -> {ex_path}")


if __name__ == "__main__":
    main()
