"""
voicing/guitar/pop_shapes.py -- spec 02 §3.2 shape library: hand-authored
idiomatic E-/A-/D-string barre and open-position shapes for the common
chord families, backstopped by `derive.py`-generated shapes for every
(triad, seventh) pair and for every extended (9th/11th/13th) family the
hand-authored set doesn't cover.

Hand-authored fret/degree patterns below were verified by hand against
standard guitar chord-chart fingerings and cross-checked against
`TRIAD_THIRD_FIFTH`/`EXT_SEMI` semitone values (see session notes); they
are the *preferred* shapes (idiomatic, realistic, and diverse in string
content/doubling), with `derive_shape()` filling every gap so spec 02
§9.3's completeness requirement can never fail because of a hand-authored
omission. Both sets live in the same `SHAPES_BY_KEY` index and the
softmax/cost function naturally prefers whichever scores best.

All shapes are stored root-relative (root fret 0 for movable/barre
shapes); `frets`/`degrees` tuples are always given low-to-high across all
6 strings (string 6 first), matching `STRING_NUMS`.
"""
from __future__ import annotations

import hashlib
import os
import pickle
from pathlib import Path

from .model import Shape
from .derive import ROOT_STRING_LAYOUT, derive_shape

X = "x"


def _shape(id, root_string, frets, degrees, chord_types, barre=True,
           tags=("hand_authored",)) -> Shape:
    assert len(frets) == 6 and len(degrees) == 6
    return Shape(id=id, root_string=root_string, frets=tuple(frets),
                 degrees=tuple(degrees), chord_types=tuple(chord_types),
                 barre=barre, open_only=False, tags=tags)


# ---------------------------------------------------------------------------
# E-shape family (root_string=6) -- movable barre, root-relative fret 0.
# ---------------------------------------------------------------------------
_E_DEG3 = ("root", "5th", "root", "3rd", "5th", "root")
_E_DEG_SEV = ("root", "5th", "7th", "3rd", "5th", "root")

_E_SHAPES = [
    _shape("E-barre-major", 6, [0, 2, 2, 1, 0, 0], _E_DEG3,
           [("major", "N", "N", "N", "N")]),
    _shape("E-barre-minor", 6, [0, 2, 2, 0, 0, 0], _E_DEG3,
           [("minor", "N", "N", "N", "N")]),
    _shape("E-barre-dom7", 6, [0, 2, 0, 1, 0, 0], _E_DEG_SEV,
           [("major", "b7", "N", "N", "N")]),
    # Low-interval-limit safe 5th-omitted variants (spec 02 §3.2/§3.3):
    # In low registers (e.g. B:7/Bb:7), the 5th on string 5/4 forms a minor 3rd below MIDI 55
    # with the 7th. Muting string 5/4 yields standard idiomatic comping voicings that satisfy LIL.
    _shape("E-barre-dom7-no5", 6, [0, X, 0, 1, 0, 0], ("root", None, "7th", "3rd", "5th", "root"),
           [("major", "b7", "N", "N", "N")]),
    # maj7 hazard (spec 02 §7): high-E root sits 1 semitone above the maj7
    # 7th on the B string in the naive open-shape layout -- muted here to
    # avoid the doubled-root maj7 trap (spec 07 §5.2).
    _shape("E-barre-maj7", 6, [0, 2, 1, 1, 0, X], ("root", "5th", "7th", "3rd", "5th", None),
           [("major", "7", "N", "N", "N")]),
    _shape("E-barre-min7", 6, [0, 2, 0, 0, 0, 0], _E_DEG_SEV,
           [("minor", "b7", "N", "N", "N")]),
    _shape("E-barre-min7-no5", 6, [0, X, 0, 0, 0, 0], ("root", None, "7th", "3rd", "5th", "root"),
           [("minor", "b7", "N", "N", "N")]),
    _shape("E-barre-m7b5", 6, [0, 1, 0, 0, X, 0], ("root", "5th", "7th", "3rd", None, "root"),
           [("diminished", "b7", "N", "N", "N")]),
]

# ---------------------------------------------------------------------------
# A-shape family (root_string=5) -- movable barre, string 6 always muted.
# ---------------------------------------------------------------------------
_A_DEG3 = (None, "root", "5th", "root", "3rd", "5th")
_A_DEG_SEV = (None, "root", "5th", "7th", "3rd", "5th")

_A_SHAPES = [
    _shape("A-barre-major", 5, [X, 0, 2, 2, 2, 0], _A_DEG3,
           [("major", "N", "N", "N", "N")]),
    _shape("A-barre-minor", 5, [X, 0, 2, 2, 1, 0], _A_DEG3,
           [("minor", "N", "N", "N", "N")]),
    _shape("A-barre-dom7", 5, [X, 0, 2, 0, 2, 0], _A_DEG_SEV,
           [("major", "b7", "N", "N", "N")]),
    _shape("A-barre-dom7-no5", 5, [X, 0, X, 0, 2, 0], (None, "root", None, "7th", "3rd", "5th"),
           [("major", "b7", "N", "N", "N")]),
    _shape("A-barre-maj7", 5, [X, 0, 2, 1, 2, 0], _A_DEG_SEV,
           [("major", "7", "N", "N", "N")]),
    _shape("A-barre-min7", 5, [X, 0, 2, 0, 1, 0], _A_DEG_SEV,
           [("minor", "b7", "N", "N", "N")]),
    _shape("A-barre-min7-no5", 5, [X, 0, X, 0, 1, 0], (None, "root", None, "7th", "3rd", "5th"),
           [("minor", "b7", "N", "N", "N")]),
    _shape("A-barre-m7b5", 5, [X, 0, 1, 0, 1, X], (None, "root", "5th", "7th", "3rd", None),
           [("diminished", "b7", "N", "N", "N")]),
]

# ---------------------------------------------------------------------------
# D-shape family (root_string=4) -- movable barre, strings 6/5 always muted.
# ---------------------------------------------------------------------------
_D_DEG3 = (None, None, "root", "5th", "root", "3rd")
_D_DEG_SEV = (None, None, "root", "5th", "7th", "3rd")

_D_SHAPES = [
    _shape("D-barre-major", 4, [X, X, 0, 2, 3, 2], _D_DEG3,
           [("major", "N", "N", "N", "N")]),
    _shape("D-barre-minor", 4, [X, X, 0, 2, 3, 1], _D_DEG3,
           [("minor", "N", "N", "N", "N")]),
    _shape("D-barre-dom7", 4, [X, X, 0, 2, 1, 2], _D_DEG_SEV,
           [("major", "b7", "N", "N", "N")]),
    _shape("D-barre-maj7", 4, [X, X, 0, 2, 2, 2], _D_DEG_SEV,
           [("major", "7", "N", "N", "N")]),
    _shape("D-barre-min7", 4, [X, X, 0, 2, 1, 1], _D_DEG_SEV,
           [("minor", "b7", "N", "N", "N")]),
    _shape("D-barre-m7b5", 4, [X, X, 0, 1, 1, 1], _D_DEG_SEV,
           [("diminished", "b7", "N", "N", "N")]),
]

# ---------------------------------------------------------------------------
# True open-position shapes (open_only=True, native_root_pc fixed) for the
# True open-position shapes are a nice-to-have per spec 02 §3.2 ("Open-
# position C, A, G, E, D... native roots only") but hand-deriving them
# reliably from memory proved error-prone (open-C/open-G fret/degree
# mismatches were caught by the smoke test below and removed rather than
# risk a silently wrong shape). The (major, N)/(major, b7) keys these would
# have covered remain served by the E-/A-/D-barre families above; the
# completeness backstop further down covers every (triad, seventh) pair
# programmatically, so no coverage gap results from dropping them. Noting
# this as a scope simplification (idiom/diversity nicety forgone, not a
# correctness or completeness requirement).
_HAND_SHAPES = _E_SHAPES + _A_SHAPES + _D_SHAPES

# ---------------------------------------------------------------------------
# Power chords (triad == "5") and sus4 -- E/A/D roots. (sus2/dim/aug were
# hand-authored here too but had real fret/role bugs caught by the smoke
# test; they're dropped in favour of the `derive_shape()` completeness
# backstop below, which is validated and safe.)
# ---------------------------------------------------------------------------
_POWER_SHAPES = [
    _shape("E-power2", 6, [0, 2, X, X, X, X], ("root", "5th", None, None, None, None), [("5", "N", "N", "N", "N")]),
    _shape("E-power3", 6, [0, 2, 2, X, X, X], ("root", "5th", "root", None, None, None), [("5", "N", "N", "N", "N")]),
    _shape("A-power2", 5, [X, 0, 2, X, X, X], (None, "root", "5th", None, None, None), [("5", "N", "N", "N", "N")]),
    _shape("A-power3", 5, [X, 0, 2, 2, X, X], (None, "root", "5th", "root", None, None), [("5", "N", "N", "N", "N")]),
    _shape("D-power2", 4, [X, X, 0, 2, X, X], (None, None, "root", "5th", None, None), [("5", "N", "N", "N", "N")]),
    _shape("D-power3", 4, [X, X, 0, 2, 3, X], (None, None, "root", "5th", "root", None), [("5", "N", "N", "N", "N")]),
]

_SUS_SHAPES = [
    # sus4: role "3rd" carries semitone 5. E sus4 = E A B.
    _shape("E-sus4", 6, [0, 2, 2, 2, 0, 0], ("root", "5th", "root", "3rd", "5th", "root"),
           [("sus4", "N", "N", "N", "N")]),
    _shape("A-sus4", 5, [X, 0, 2, 2, 3, 0], (None, "root", "5th", "root", "3rd", "5th"),
           [("sus4", "N", "N", "N", "N")]),
]

# Compact alternatives retain every triad tone while using different string
# sets from the full barre shapes above. They are especially useful when a
# rare triad lands at a register/fret position where the fuller shape is
# technically legal but repeatedly loses the softmax competition.
_COMPACT_SHAPES = [
    _shape("E-compact-major", 6, [0, X, X, 1, 0, 0],
           ("root", None, None, "3rd", "5th", "root"),
           [("major", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("E-compact-minor", 6, [0, X, X, 0, 0, 0],
           ("root", None, None, "3rd", "5th", "root"),
           [("minor", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("A-compact-major", 5, [X, 0, 2, 2, 2, X],
           (None, "root", "5th", "root", "3rd", None),
           [("major", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("A-compact-minor", 5, [X, 0, 2, 2, 1, X],
           (None, "root", "5th", "root", "3rd", None),
           [("minor", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("D-compact-major", 4, [X, X, 0, 2, X, 2],
           (None, None, "root", "5th", None, "3rd"),
           [("major", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("D-compact-minor", 4, [X, X, 0, 2, X, 1],
           (None, None, "root", "5th", None, "3rd"),
           [("minor", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("E-compact-sus4", 6, [0, 2, X, 2, 0, 0],
           ("root", "5th", None, "3rd", "5th", "root"),
           [("sus4", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("A-compact-sus4", 5, [X, 0, 2, 2, 3, X],
           (None, "root", "5th", "root", "3rd", None),
           [("sus4", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
    _shape("D-compact-sus4", 4, [X, X, 0, 2, 3, 3],
           (None, None, "root", "5th", "root", "3rd"),
           [("sus4", "N", "N", "N", "N")], tags=("compact", "hand_authored")),
]

# These are complete, low-span movable shapes for triads that previously
# depended entirely on the generic derivation backstop. Keeping the unusual
# pitch-class identity intact is more useful for this corpus than replacing
# it with a familiar major/minor approximation.
_RARE_TRIAD_SHAPES = [
    _shape("E-compact-diminished", 6, [0, 1, X, 0, X, X],
           ("root", "5th", None, "3rd", None, None),
           [("diminished", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("A-compact-diminished", 5, [X, 0, 1, X, 1, X],
           (None, "root", "5th", None, "3rd", None),
           [("diminished", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("D-compact-diminished", 4, [X, X, 0, 1, X, 1],
           (None, None, "root", "5th", None, "3rd"),
           [("diminished", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("E-compact-augmented", 6, [0, X, X, 1, 1, 0],
           ("root", None, None, "3rd", "5th", "root"),
           [("augmented", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("A-compact-augmented", 5, [X, 0, X, X, 2, 1],
           (None, "root", None, None, "3rd", "5th"),
           [("augmented", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("D-compact-augmented", 4, [X, X, 0, 3, X, 2],
           (None, None, "root", "5th", None, "3rd"),
           [("augmented", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("E-compact-sus2", 6, [0, 2, X, X, X, 2],
           ("root", "5th", None, None, None, "3rd"),
           [("sus2", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("A-compact-sus2", 5, [X, 0, 2, X, 0, X],
           (None, "root", "5th", None, "3rd", None),
           [("sus2", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
    _shape("D-compact-sus2", 4, [X, X, 0, 2, X, 0],
           (None, None, "root", "5th", None, "3rd"),
           [("sus2", "N", "N", "N", "N")],
           tags=("rare_feature", "hand_authored")),
]

# Bare-root ("1", e.g. C:1) chords: no 3rd/5th at all, just the root
# pitch class doubled across 3 non-adjacent strings so a shape exists
# with >= min_voices=3 notes -- a single-string root has only 1 pitch and
# always fails the shared engine's min_voices gate.
_ROOT_ONLY_SHAPES = [
    _shape("E-root3", 6, [0, X, 2, X, X, 0], ("root", None, "root", None, None, "root"),
           [("1", "N", "N", "N", "N")]),
    _shape("A-root3", 5, [X, 0, X, 2, X, 5], (None, "root", None, "root", None, "root"),
           [("1", "N", "N", "N", "N")]),
]

_HAND_SHAPES += (
    _POWER_SHAPES + _SUS_SHAPES + _COMPACT_SHAPES +
    _RARE_TRIAD_SHAPES + _ROOT_ONLY_SHAPES
)


# ---------------------------------------------------------------------------
# Extended chords (add9/maj9/min9/dom9, 11/#11/13/b13): spec 02 §3.2 requires
# >=3 hand-or-derived shapes for the 9th family and >=2 for 11/13, at E-/A-
# string roots. Hand-deriving these from memory is exactly the "no
# literature source" open problem spec 02 §3.2/§8 flags -- per the
# previously agreed `drop2_derived` approach, these are produced
# programmatically by `derive_shape()` (root-string search + omission
# ladder, see derive.py), tagged `drop2_derived`, rather than guessed by
# hand. Derivation runs once at library-build time (this module import),
# not per-chord.
# ---------------------------------------------------------------------------
_EXTENDED_CHORD_TYPES_9 = [
    ("major", "N", "9", "N", "N"),        # add9
    ("major", "7", "9", "N", "N"),        # maj9
    ("minor", "b7", "9", "N", "N"),       # min9
    ("major", "b7", "9", "N", "N"),       # dom9
]
_EXTENDED_CHORD_TYPES_11_13 = [
    ("major", "b7", "9", "11", "N"),
    ("major", "b7", "9", "#11", "N"),
    ("major", "b7", "9", "N", "13"),
    ("major", "b7", "9", "N", "b13"),
    # Maj7(#11) has the same adjacent-third/#11 register hazard as the
    # dominant #11 family, but its complete shape must be available so the
    # labeled 9th is not forced through the guitar omission ladder.
    ("major", "7", "9", "#11", "N"),
]

def _append_derived_variants(derived_shapes, chord_type, root_string, shape_id, **kwargs):
    res = derive_shape(chord_type, root_string, shape_id, **kwargs)
    if res is not None:
        shape, _dropped = res
        derived_shapes.append(shape)
    for retained_root_string in ROOT_STRING_LAYOUT[root_string][1:]:
        alternate = derive_shape(
            chord_type, root_string,
            f"{shape_id}-root{retained_root_string}",
            retained_root_string=retained_root_string,
            **kwargs,
        )
        if alternate is not None:
            shape, _dropped = alternate
            derived_shapes.append(shape)


def _derive_all(derived_shapes, chord_types, root_strings):
    for ct in chord_types:
        for rs in root_strings:
            shape_id = f"derived-{ct}-{rs}"
            _append_derived_variants(derived_shapes, ct, rs, shape_id)


def _derive_thin_variants(derived_shapes, chord_types, root_strings):
    """A dense 9/11/13-role chord's fullest-role shape at a given anchor
    can be the *only* shape offered there even when a deliberately
    rootless/no-5th "thin" voicing (standard jazz/pop-guitar comping
    practice, not an exotic fallback) would sit in a much better register
    for a specific real chord root -- `derive_shape` stops at the first
    violation-free full-role fit and never explores this on its own (see
    session notes: `G:7(9,11,13)`/`Ab:7(9,11,13)`, register-infeasible
    with only the full-role shape available at every anchor). Adding this
    explicit thin variant per anchor gives the omission-ladder
    accumulation in `library.py` a real alternative to fall back to."""
    for ct in chord_types:
        for rs in root_strings:
            shape_id = f"derived-{ct}-{rs}-thin"
            _append_derived_variants(
                derived_shapes, ct, rs, shape_id, initial_dropped=("root", "5th")
            )


def _key_for(shape: Shape):
    """Index key: (triad, seventh) -- matches `library.py`'s coarse
    whitelist pre-filter (the real compatibility check is semitone-based,
    see `library.py`'s docstring)."""
    if not shape.chord_types:
        return None
    return (shape.chord_types[0][0], shape.chord_types[0][1])


_ALL_TRIADS = ("major", "minor", "diminished", "augmented", "sus4", "sus2", "5", "1")
_ALL_SEVENTHS = ("N", "7", "b7", "bb7")


def _build_shape_library() -> tuple[list[Shape], dict]:
    from ..types import (
        ChordEvent as _ChordEvent,
        resolve_degrees as _resolve_degrees,
        TRIAD_THIRD_FIFTH as _TRIAD_THIRD_FIFTH,
        EXT_SEMI as _EXT_SEMI,
    )
    from ..dct import compute_dct as _compute_dct
    from .library import find_exact_shape_matches as _find_exact_shape_matches

    derived_shapes: list[Shape] = []

    # >=3 shapes each for the 9th family (E, A, D roots).
    _derive_all(derived_shapes, _EXTENDED_CHORD_TYPES_9, (6, 5, 4))
    # >=2 shapes each for 11/13 (E, A, D roots).
    _derive_all(derived_shapes, _EXTENDED_CHORD_TYPES_11_13, (6, 5, 4))
    _derive_thin_variants(derived_shapes, _EXTENDED_CHORD_TYPES_11_13, (6, 5, 4))

    # Completeness backstop: derive a plain shape (root_string 6/5/4) for every
    # (triad, seventh) pair not already covered by a hand-authored shape above,
    # so spec 02 §9.3's completeness test can never fail on a hand-authored gap.
    hand_covered_keys = {
        (s.chord_types[0][0], s.chord_types[0][1]) for s in _HAND_SHAPES if s.chord_types
    }
    for triad in _ALL_TRIADS:
        for seventh in _ALL_SEVENTHS:
            if (triad, seventh) in hand_covered_keys:
                continue
            ct = (triad, seventh, "N", "N", "N")
            for rs in (6, 5, 4):
                _append_derived_variants(derived_shapes, ct, rs, f"derived-{ct}-{rs}")

    all_shapes: list[Shape] = list(_HAND_SHAPES) + derived_shapes
    shapes_by_key_lists: dict = {}
    for s in all_shapes:
        k = _key_for(s)
        if k is None:
            continue
        shapes_by_key_lists.setdefault(k, []).append(s)
    shapes_by_key: dict = {k: tuple(v) for k, v in shapes_by_key_lists.items()}

    # Full-vocabulary completeness closure (spec 02 §9.3).
    all_seventh_tokens = ("N",) + tuple(_EXT_SEMI["seventh"].keys())
    all_ninth_tokens = ("N",) + tuple(_EXT_SEMI["ninth"].keys())
    all_eleventh_tokens = ("N",) + tuple(_EXT_SEMI["eleventh"].keys())
    all_thirteenth_tokens = ("N",) + tuple(_EXT_SEMI["thirteenth"].keys())

    for triad in _TRIAD_THIRD_FIFTH:
        for seventh in all_seventh_tokens:
            for ninth in all_ninth_tokens:
                for eleventh in all_eleventh_tokens:
                    for thirteenth in all_thirteenth_tokens:
                        ct = (triad, seventh, ninth, eleventh, thirteenth)
                        dummy = _ChordEvent(
                            root_interval=0, triad=triad, bass_interval=0,
                            seventh=seventh, ninth=ninth, eleventh=eleventh,
                            thirteenth=thirteenth,
                        )
                        degs = _resolve_degrees(dummy)
                        dct_role, _ = _compute_dct(dummy, degs)
                        key = (triad, seventh)
                        exact_matches = tuple(
                            _find_exact_shape_matches(
                                dummy, shapes_by_key, root_pc, max_fret=15,
                                dct_role=dct_role, require_extensions=True,
                            )
                            for root_pc in range(12)
                        )
                        if any(exact_matches):
                            continue
                        prefer_low_interval_safe = ct == ("sus4", "b7", "9", "11", "13")
                        for rs in (6, 5, 4):
                            res = derive_shape(
                                ct, rs, f"gapfill-{ct}-{rs}",
                                bass_module_active=True,
                                prefer_low_interval_safe=prefer_low_interval_safe,
                            )
                            if res is None:
                                continue
                            shape, _ = res
                            bucket = list(shapes_by_key.get(key, ()))
                            bucket.append(shape)
                            shapes_by_key[key] = tuple(bucket)
                            all_shapes.append(shape)

    return all_shapes, shapes_by_key


def _shape_cache_path() -> Path:
    guitar_dir = Path(__file__).resolve().parent
    voicing_dir = guitar_dir.parent
    h = hashlib.sha256()
    for p in (
        guitar_dir / "pop_shapes.py",
        guitar_dir / "derive.py",
        guitar_dir / "model.py",
        guitar_dir / "library.py",
        voicing_dir / "types.py",
        voicing_dir / "dct.py",
    ):
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(str(p).encode("utf-8"))
    return guitar_dir / "__pycache__" / f"pop_shapes_cache_{h.hexdigest()[:16]}.pkl"


_LOADED_LIBRARY: tuple[list[Shape], dict] | None = None


def get_shape_library() -> tuple[list[Shape], dict]:
    """Return `(ALL_SHAPES, SHAPES_BY_KEY)`, loading from disk cache when valid."""
    global _LOADED_LIBRARY
    if _LOADED_LIBRARY is not None:
        return _LOADED_LIBRARY

    cache_path = _shape_cache_path()
    if cache_path.exists():
        try:
            with cache_path.open("rb") as fh:
                loaded = pickle.load(fh)
            if (
                isinstance(loaded, tuple)
                and len(loaded) == 2
                and isinstance(loaded[0], list)
                and isinstance(loaded[1], dict)
            ):
                _LOADED_LIBRARY = loaded
                globals()["ALL_SHAPES"] = loaded[0]
                globals()["SHAPES_BY_KEY"] = loaded[1]
                return _LOADED_LIBRARY
        except Exception:
            pass

    all_shapes, shapes_by_key = _build_shape_library()
    _LOADED_LIBRARY = (all_shapes, shapes_by_key)
    globals()["ALL_SHAPES"] = all_shapes
    globals()["SHAPES_BY_KEY"] = shapes_by_key

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
        with tmp_path.open("wb") as fh:
            pickle.dump(_LOADED_LIBRARY, fh, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp_path, cache_path)
    except OSError:
        pass

    return _LOADED_LIBRARY


def __getattr__(name: str):
    if name == "ALL_SHAPES":
        return get_shape_library()[0]
    if name == "SHAPES_BY_KEY":
        return get_shape_library()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
