"""Build a bass track from generated chord progression events and support sub-measure inversion slicing."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping

from chord_gen import DURATION_BEATS, PC_TO_NOTE, reconstruct_harte
from chord_module import midi_to_jfugue
from instruments import BASS_INSTRUMENTS, Instrument, sample_bass_instrument
from voicing.types import ChordEvent, Song

INTERVAL_TO_DEGREE = {
    0: "1", 1: "b2", 2: "2", 3: "b3", 4: "3", 5: "4",
    6: "#4", 7: "5", 8: "b6", 9: "6", 10: "b7", 11: "7"
}


def _triad_intervals(triad: str | None) -> tuple[int, int]:
    """Return chord-quality-aware (third_offset, fifth_offset) in semitones (Spec 20 §2.2.A)."""
    if triad in ("minor", "min", "diminished", "dim", "hdim7"):
        third_offset = 3
    elif triad == "sus4":
        third_offset = 5
    elif triad == "sus2":
        third_offset = 2
    else:
        third_offset = 4

    if triad in ("diminished", "dim", "hdim7"):
        fifth_offset = 6
    elif triad == "augmented":
        fifth_offset = 8
    else:
        fifth_offset = 7
    return third_offset, fifth_offset


def _place_bass_interval(midi: int, offset: int) -> int:
    """Place a bass interval relative to midi clamped within [28, 55] (E1-G3)."""
    cand = midi + offset
    if cand <= 55:
        return max(28, cand)
    if cand - 12 >= 28:
        return cand - 12
    return max(28, min(55, cand))


def resolve_bass_pitch(bass_pc: int, tonic_pc: int, rng: random.Random) -> int:
    """Generate authentic bass pitch within standard 4-string bass range (E1 to G3, Spec 18 §3.1)."""
    # Base octave in Octave 1: C1 (24) to B1 (35)
    base_midi = 24 + ((bass_pc + tonic_pc) % 12)

    # 4-string electric/upright bass bottom limit is E1 (MIDI 28)
    if base_midi < 28:
        base_midi += 12  # Transpose low C, C#, D, D# up to Octave 2

    # 20% probability of an octave jump to high walking/slap register (Octave 2-3)
    # Allows notes up to G3 (MIDI 55)
    if rng.random() < 0.20 and base_midi + 12 <= 55:
        return base_midi + 12
    return base_midi


def slice_chord_events(
    events: list[dict | ChordEvent] | Mapping[str, Any],
    genre: str = "pop_rock",
    tonic_pc: int = 0,
    bpm: int = 120,
    seed: int | None = None,
) -> list[dict]:
    """Slice chord events into sub-measure inversion slices aligned with bass movement (Spec 17 §2)."""
    if isinstance(events, Mapping):
        genre = events.get("genre", genre)
        tonic_pc = events.get("tonic_pc", tonic_pc)
        bpm = events.get("bpm", bpm)
        events = events.get("chords", [])
    seconds_per_beat = 60.0 / bpm if bpm > 0 else 0.5
    rng = random.Random(seed)
    sliced_events: list[dict] = []
    current_time = 0.0

    for index, event in enumerate(events):
        is_no_chord = (
            event.is_no_chord if isinstance(event, ChordEvent)
            else event.get("is_no_chord", event.get("harte") == "N")
        )
        duration_token = (
            event.duration_token if isinstance(event, ChordEvent)
            else event.get("duration_token", "w")
        )
        duration_beats = float(DURATION_BEATS.get(duration_token, 4.0))
        duration_seconds = duration_beats * seconds_per_beat
        time_start = (
            event.get("time_start", current_time)
            if isinstance(event, dict)
            else current_time
        )

        if is_no_chord:
            sliced_events.append({
                "is_no_chord": True,
                "root_interval": None,
                "triad": None,
                "bass_interval": None,
                "seventh": "N",
                "ninth": "N",
                "eleventh": "N",
                "thirteenth": "N",
                "root": None,
                "bass": None,
                "harte": "N",
                "duration_token": duration_token,
                "duration_beats": duration_beats,
                "duration_seconds": duration_seconds,
                "time_start": time_start,
                "time_end": time_start + duration_seconds,
            })
            current_time = time_start + duration_seconds
            continue

        root_interval = (
            event.root_interval if isinstance(event, ChordEvent)
            else event["root_interval"]
        )
        triad = (
            event.triad if isinstance(event, ChordEvent)
            else event["triad"]
        )
        seventh = (
            getattr(event, "seventh", "N") if isinstance(event, ChordEvent)
            else event.get("seventh", "N")
        )
        ninth = (
            getattr(event, "ninth", "N") if isinstance(event, ChordEvent)
            else event.get("ninth", "N")
        )
        eleventh = (
            getattr(event, "eleventh", "N") if isinstance(event, ChordEvent)
            else event.get("eleventh", "N")
        )
        thirteenth = (
            getattr(event, "thirteenth", "N") if isinstance(event, ChordEvent)
            else event.get("thirteenth", "N")
        )
        base_harte = (
            event.harte if isinstance(event, ChordEvent)
            else event.get("harte")
        )
        root_pc = (root_interval + tonic_pc) % 12
        root_name = PC_TO_NOTE[root_pc]
        base_harte_no_slash = (
            base_harte.split("/")[0]
            if base_harte
            else reconstruct_harte(
                root_name, triad, root_name, seventh, ninth, eleventh, thirteenth
            )
        )

        has_next = index + 1 < len(events)
        next_event = events[index + 1] if has_next else None
        next_is_no_chord = (
            (
                next_event.is_no_chord if isinstance(next_event, ChordEvent)
                else next_event.get("is_no_chord", next_event.get("harte") == "N")
            )
            if next_event is not None
            else True
        )

        event_section = (
            getattr(event, "section", None)
            if isinstance(event, ChordEvent)
            else event.get("section")
        )

        def make_slice(t_start: float, d_tok: str, d_beats: float, b_int: int, b_name: str, h_label: str) -> dict:
            d_sec = d_beats * seconds_per_beat
            item = {
                "is_no_chord": False,
                "root_interval": root_interval,
                "triad": triad,
                "bass_interval": b_int,
                "seventh": seventh,
                "ninth": ninth,
                "eleventh": eleventh,
                "thirteenth": thirteenth,
                "root": root_name,
                "bass": b_name,
                "harte": h_label,
                "duration_token": d_tok,
                "duration_beats": d_beats,
                "duration_seconds": d_sec,
                "time_start": t_start,
                "time_end": t_start + d_sec,
            }
            if event_section is not None:
                item["section"] = event_section
            return item

        base_bass_interval = (
            event.bass_interval if isinstance(event, ChordEvent)
            else event.get("bass_interval", 0)
        )
        if base_bass_interval != 0:
            inv_bass_pc = (root_pc + base_bass_interval) % 12
            inv_bass_name = PC_TO_NOTE[inv_bass_pc]
            inv_deg = INTERVAL_TO_DEGREE.get(base_bass_interval, inv_bass_name)
            inv_harte = base_harte if (base_harte and "/" in base_harte) else f"{base_harte_no_slash}/{inv_deg}"
            sliced_events.append(
                make_slice(time_start, duration_token, duration_beats, base_bass_interval, inv_bass_name, inv_harte)
            )
            current_time = time_start + duration_seconds
            continue

        if triad in ("1", "5") or duration_token not in ("w", "h.", "h"):
            sliced_events.append(
                make_slice(time_start, duration_token, duration_beats, 0, root_name, base_harte_no_slash)
            )
            current_time = time_start + duration_seconds
            continue

        if has_next and not next_is_no_chord:
            next_root = (
                next_event.root_interval if isinstance(next_event, ChordEvent)
                else next_event["root_interval"]
            )
            next_bass = (
                getattr(next_event, "bass_interval", 0) if isinstance(next_event, ChordEvent)
                else next_event.get("bass_interval", 0)
            )
            next_bass_pc = (next_root + next_bass + tonic_pc) % 12
        else:
            next_bass_pc = root_pc

        third_interval, fifth_interval = _triad_intervals(triad)
        fifth_pc = (root_pc + fifth_interval) % 12
        fifth_name = PC_TO_NOTE[fifth_pc]
        fifth_deg = INTERVAL_TO_DEGREE.get(fifth_interval, "5")
        fifth_harte = f"{base_harte_no_slash}/{fifth_deg}"

        third_degree = INTERVAL_TO_DEGREE.get(third_interval, "3")
        third_pc = (root_pc + third_interval) % 12
        third_name = PC_TO_NOTE[third_pc]
        third_harte = f"{base_harte_no_slash}/{third_degree}"

        approach_dir = rng.choice([-1, 1])
        approach_pc = (next_bass_pc + approach_dir) % 12
        approach_name = PC_TO_NOTE[approach_pc]
        approach_interval = (approach_pc - root_pc) % 12
        approach_deg = INTERVAL_TO_DEGREE.get(approach_interval, approach_name)
        approach_harte = (
            f"{base_harte_no_slash}/{approach_deg}"
            if approach_deg != "1"
            else base_harte_no_slash
        )

        pattern_roll = rng.random()
        if duration_token == "w":
            if genre == "pop_rock":
                # Keep root-position label on whole-note pop/rock grooves (including root-5th
                # audio alternation) to align with Billboard/Isophonics annotation conventions
                # and avoid exotic chromatic approach slash labels.
                sliced_events.append(
                    make_slice(time_start, "w", 4.0, 0, root_name, base_harte_no_slash)
                )
            else:  # jazz
                if pattern_roll < 0.89:
                    # 89% keep root-position label while BassModule plays walking/groove audio
                    # (Spec 20 §2.2.E: tightens +7 5th-in-bass share and total inversion rate to ~8.0-9.5%)
                    sliced_events.append(
                        make_slice(time_start, "w", 4.0, 0, root_name, base_harte_no_slash)
                    )
                elif pattern_roll < 0.93:
                    # 4% clean diatonic root-5th split (h + h)
                    sliced_events.extend([
                        make_slice(time_start, "h", 2.0, 0, root_name, base_harte_no_slash),
                        make_slice(time_start + 2.0 * seconds_per_beat, "h", 2.0, fifth_interval, fifth_name, fifth_harte),
                    ])
                else:
                    # 7% clean diatonic root-3rd split (h + h)
                    sliced_events.extend([
                        make_slice(time_start, "h", 2.0, 0, root_name, base_harte_no_slash),
                        make_slice(time_start + 2.0 * seconds_per_beat, "h", 2.0, third_interval, third_name, third_harte),
                    ])
        else:
            # Keep h., h, and shorter durations at root position to avoid chromatic approach
            # slash inflation (+1/+6/+8/+9/+11) and chord-change speedup.
            sliced_events.append(
                make_slice(time_start, duration_token, duration_beats, 0, root_name, base_harte_no_slash)
            )

        current_time = time_start + duration_seconds

    return sliced_events


def slice_progression(progression: dict | Song, seed: int | None = None) -> dict:
    """Slice a full progression dictionary into time-aligned sub-measure inversion slices."""
    song = progression if isinstance(progression, Song) else Song.from_dict(progression)
    genre = getattr(song, "genre", "pop_rock")
    tonic_pc = getattr(song, "tonic_pc", 0)
    bpm = (
        progression.get("bpm", 120)
        if isinstance(progression, dict)
        else getattr(song, "bpm", 120)
    )
    events = (
        progression.chords if isinstance(progression, Song)
        else progression["chords"]
    )
    sliced = slice_chord_events(
        events,
        genre=genre,
        tonic_pc=tonic_pc,
        bpm=bpm,
        seed=seed,
    )
    payload = {
        "genre": genre,
        "tonic_pc": tonic_pc,
        "bpm": bpm,
        "num_chords": len(sliced),
        "duration_total_seconds": sum(e["duration_seconds"] for e in sliced),
        "chords": sliced,
    }
    if isinstance(progression, dict):
        if "cohort" in progression:
            payload["cohort"] = progression["cohort"]
        progression.update(payload)
    return payload


@dataclass
class BassModule:
    instrument: int | None = None
    seed: int | None = None
    pad_collapse_probability: float = 0.25
    velocity_humanization: bool = True
    last_instrument: Instrument | None = None
    collapsed_to_pad: bool = False

    def slice_progression(self, progression: dict | Song) -> dict:
        return slice_progression(progression, seed=self.seed)

    @staticmethod
    def _sample_downbeat_vel(rng: random.Random) -> int:
        return max(82, min(118, int(round(rng.gauss(100.0, 6.0)))))

    @staticmethod
    def _sample_root_vel(rng: random.Random) -> int:
        return max(70, min(108, int(round(rng.gauss(88.0, 7.0)))))

    @staticmethod
    def _sample_weak_vel(rng: random.Random) -> int:
        return max(62, min(96, int(round(rng.gauss(78.0, 7.0)))))

    def _note_token(self, midi: int, duration: str, vel: int) -> str:
        if self.velocity_humanization:
            return f"{midi_to_jfugue(midi)}{duration}a{vel}"
        return f"{midi_to_jfugue(midi)}{duration}"

    def _articulated_quarter(
        self,
        midi: int,
        vel: int,
        is_downbeat: bool,
        articulation: str,
        rng: random.Random,
    ) -> str:
        if not is_downbeat and articulation == "staccato":
            if rng.random() < 0.50:
                return f"{self._note_token(midi, 'i.', vel)} Rs"
            return f"{self._note_token(midi, 'i', vel)} Ri"
        return self._note_token(midi, "q", vel)

    def render_rests(self, progression: dict | Song) -> str:
        """Render a silent synchronized rest track for bass-absent arrangements (Spec 20 §3.2)."""
        rng = random.Random(self.seed)
        if self.instrument is None:
            self.last_instrument = sample_bass_instrument(rng)
            program = self.last_instrument.program
        else:
            program = self.instrument
        self.collapsed_to_pad = False
        events = progression.chords if isinstance(progression, Song) else progression["chords"]
        tokens = [
            f"R{event.get('duration_token', 'w') if isinstance(event, dict) else event.duration_token}"
            for event in events
        ]
        return f"V1 I{program} " + " ".join(tokens)

    def render(
        self,
        progression: dict | Song,
        pad_instrument: Instrument | None = None,
        pad_mode: bool = False,
        chord_midis: list[list[int]] | None = None,
    ) -> str:
        song = progression if isinstance(progression, Song) else Song.from_dict(progression)
        if not 0.0 <= self.pad_collapse_probability <= 1.0:
            raise ValueError("pad_collapse_probability must be between 0 and 1")
        rng = random.Random(self.seed)
        collapse_draw = (
            rng.random() if pad_instrument is not None else None
        )
        self.collapsed_to_pad = (
            pad_mode
            and pad_instrument is not None
            and collapse_draw is not None
            and collapse_draw < self.pad_collapse_probability
        )
        if self.collapsed_to_pad:
            self.last_instrument = pad_instrument
            program = pad_instrument.program
        elif self.instrument is None:
            self.last_instrument = sample_bass_instrument(rng)
            program = self.last_instrument.program
        else:
            program = self.instrument
        events = progression.chords if isinstance(progression, Song) else progression["chords"]
        genre = getattr(song, "genre", "pop_rock")

        # Per-song articulation style for pop_rock rhythmic pulses (Spec 20 §3.1)
        art_roll = rng.random()
        if art_roll < 0.50:
            song_articulation = "legato"
        elif art_roll < 0.85:
            song_articulation = "staccato"
        else:
            song_articulation = "sustained"

        # Check if the progression was already sub-measure sliced
        has_submeasure_slices = any(
            (
                e.bass_interval != 0 if isinstance(e, ChordEvent)
                else e.get("bass_interval", 0) != 0
            )
            for e in events
        )

        tokens = []
        for index, event in enumerate(events):
            is_no_chord = (
                event.is_no_chord if isinstance(event, ChordEvent)
                else event.get("is_no_chord", event.get("harte") == "N")
            )
            duration = event.get("duration_token", "w") if isinstance(event, dict) else event.duration_token
            if is_no_chord:
                tokens.append(f"R{duration}")
                continue
            root_interval = event["root_interval"] if isinstance(event, dict) else event.root_interval
            bass_interval = event.get("bass_interval", 0) if isinstance(event, dict) else event.bass_interval
            bass_pc = (root_interval + bass_interval) % 12
            midi = resolve_bass_pitch(bass_pc, song.tonic_pc, rng)
            chord_pitches = chord_midis[index] if chord_midis and index < len(chord_midis) else ()
            if any(pitch == midi for pitch in chord_pitches) and midi - 12 >= 28:
                midi -= 12

            downbeat_vel = self._sample_downbeat_vel(rng)

            # True labeled inversions (bass_interval != 0): hold strictly on labeled bass_pc (Spec 20 §2.2.E).
            if bass_interval != 0:
                tokens.append(self._note_token(midi, duration, downbeat_vel))
                continue
            # Explicit sub-measure slices shorter than whole note render directly.
            if duration != "w" and has_submeasure_slices:
                tokens.append(self._note_token(midi, duration, downbeat_vel))
                continue

            triad = event.get("triad") if isinstance(event, dict) else getattr(event, "triad", None)
            if triad == "1":
                # Unison / lone root: strictly hold root pedal, never add 3rd/5th/approach.
                tokens.append(self._note_token(midi, duration, downbeat_vel))
                continue
            if triad == "5":
                # Power chord: root pedal or brief beat-4 5th pickup, never 3rds or chromatic approach.
                if duration == "w" and not self.collapsed_to_pad and rng.random() < 0.25:
                    fifth_midi = _place_bass_interval(midi, 7)
                    weak_vel = self._sample_weak_vel(rng)
                    tokens.append(
                        f"{self._note_token(midi, 'h.', downbeat_vel)} "
                        f"{self._note_token(fifth_midi, 'q', weak_vel)}"
                    )
                else:
                    tokens.append(self._note_token(midi, duration, downbeat_vel))
                continue

            if self.collapsed_to_pad:
                tokens.append(self._note_token(midi, duration, downbeat_vel))
                continue

            has_next = index + 1 < len(events)
            next_event = events[index + 1] if has_next else None
            next_is_no_chord = (
                (
                    next_event.is_no_chord if isinstance(next_event, ChordEvent)
                    else next_event.get("is_no_chord", next_event.get("harte") == "N")
                )
                if next_event is not None
                else True
            )

            third_offset, fifth_offset = _triad_intervals(triad)
            third_midi = _place_bass_interval(midi, third_offset)
            fifth_midi = _place_bass_interval(midi, fifth_offset)
            root_oct = midi + 12 if midi + 12 <= 55 else midi
            passing_midi = _place_bass_interval(midi, 2)

            if has_next and not next_is_no_chord and next_event is not None:
                next_root = next_event["root_interval"] if isinstance(next_event, dict) else next_event.root_interval
                next_bass = next_event.get("bass_interval", 0) if isinstance(next_event, dict) else next_event.bass_interval
                next_bass_pc = (next_root + next_bass + song.tonic_pc) % 12
                next_base = 24 + next_bass_pc
                if next_base < 28:
                    next_base += 12
                if abs((next_base + 12) - midi) < abs(next_base - midi) and next_base + 12 <= 55:
                    next_midi = next_base + 12
                else:
                    next_midi = next_base
                app_choices = [p for p in (next_midi - 1, next_midi + 1) if 28 <= p <= 55]
                approach_midi = rng.choice(app_choices) if app_choices else next_midi
            else:
                approach_midi = fifth_midi

            pattern_roll = rng.random()
            if duration == "w":
                if genre == "pop_rock":
                    if song_articulation == "sustained" and pattern_roll < 0.60:
                        if rng.random() < 0.50:
                            tokens.append(self._note_token(midi, "w", downbeat_vel))
                        else:
                            r_vel = self._sample_root_vel(rng)
                            tokens.append(
                                f"{self._note_token(midi, 'h', downbeat_vel)} "
                                f"{self._note_token(midi, 'h', r_vel)}"
                            )
                    elif pattern_roll < 0.35:
                        # 35% Rhythmic Root Quarter/Eighth Pulse (100% pitch-consistent)
                        if rng.random() < 0.55:
                            b1 = self._articulated_quarter(midi, downbeat_vel, True, song_articulation, rng)
                            b2 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            b3 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            b4 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            tokens.append(f"{b1} {b2} {b3} {b4}")
                        else:
                            b1 = self._note_token(midi, "q.", downbeat_vel)
                            b2 = self._note_token(midi, "i", self._sample_root_vel(rng))
                            b3 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            b4 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            tokens.append(f"{b1} {b2} {b3} {b4}")
                    elif pattern_roll < 0.60:
                        # 25% Root-Octave Bounce (100% pitch-class consistent)
                        if rng.random() < 0.55:
                            b1 = self._note_token(midi, "q", downbeat_vel)
                            b2 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            b3 = self._articulated_quarter(root_oct, self._sample_root_vel(rng), False, song_articulation, rng)
                            b4 = self._articulated_quarter(midi, self._sample_root_vel(rng), False, song_articulation, rng)
                            tokens.append(f"{b1} {b2} {b3} {b4}")
                        else:
                            b1 = self._note_token(midi, "q.", downbeat_vel)
                            b2 = self._note_token(root_oct, "i", self._sample_root_vel(rng))
                            b3 = self._note_token(midi, "h", self._sample_root_vel(rng))
                            tokens.append(f"{b1} {b2} {b3}")
                    elif pattern_roll < 0.85:
                        # 25% Sustained / Two-Beat Root Pedal
                        if rng.random() < 0.50:
                            tokens.append(self._note_token(midi, "w", downbeat_vel))
                        else:
                            tokens.append(
                                f"{self._note_token(midi, 'h', downbeat_vel)} "
                                f"{self._note_token(midi, 'h', self._sample_root_vel(rng))}"
                            )
                    elif pattern_roll < 0.95:
                        # 10% Brief Weak-Beat 5th Pickup (Beat 4 only)
                        tokens.append(
                            f"{self._note_token(midi, 'h.', downbeat_vel)} "
                            f"{self._note_token(fifth_midi, 'q', self._sample_weak_vel(rng))}"
                        )
                    else:
                        # 5% Brief Weak-Beat Approach Pickup (Beat 4 only)
                        tokens.append(
                            f"{self._note_token(midi, 'h.', downbeat_vel)} "
                            f"{self._note_token(approach_midi, 'q', self._sample_weak_vel(rng))}"
                        )
                else:  # jazz
                    if pattern_roll < 0.20:
                        # 20% Root Pedal (whole note)
                        tokens.append(self._note_token(midi, "w", downbeat_vel))
                    elif pattern_roll < 0.40:
                        # 20% Two-Feel Root Pedal (h + h)
                        tokens.append(
                            f"{self._note_token(midi, 'h', downbeat_vel)} "
                            f"{self._note_token(midi, 'h', self._sample_root_vel(rng))}"
                        )
                    elif pattern_roll < 0.85:
                        # 45% Triad-Aware 4-Beat Walking Line
                        tokens.append(
                            f"{self._note_token(midi, 'q', downbeat_vel)} "
                            f"{self._note_token(third_midi, 'q', self._sample_weak_vel(rng))} "
                            f"{self._note_token(fifth_midi, 'q', self._sample_weak_vel(rng))} "
                            f"{self._note_token(approach_midi, 'q', self._sample_weak_vel(rng))}"
                        )
                    else:
                        # 15% Scalar Passing Line
                        tokens.append(
                            f"{self._note_token(midi, 'q', downbeat_vel)} "
                            f"{self._note_token(passing_midi, 'q', self._sample_weak_vel(rng))} "
                            f"{self._note_token(third_midi, 'q', self._sample_weak_vel(rng))} "
                            f"{self._note_token(approach_midi, 'q', self._sample_weak_vel(rng))}"
                        )
            elif duration == "h." and has_next and not next_is_no_chord:
                threshold = 0.15 if genre == "pop_rock" else 0.30
                if pattern_roll < threshold:
                    tokens.append(
                        f"{self._note_token(midi, 'h', downbeat_vel)} "
                        f"{self._note_token(approach_midi, 'q', self._sample_weak_vel(rng))}"
                    )
                else:
                    tokens.append(self._note_token(midi, "h.", downbeat_vel))
            elif duration == "h" and has_next and not next_is_no_chord:
                threshold = 0.10 if genre == "pop_rock" else 0.25
                if pattern_roll < threshold:
                    tokens.append(
                        f"{self._note_token(midi, 'q', downbeat_vel)} "
                        f"{self._note_token(approach_midi, 'q', self._sample_weak_vel(rng))}"
                    )
                else:
                    tokens.append(self._note_token(midi, "h", downbeat_vel))
            else:
                tokens.append(self._note_token(midi, duration, downbeat_vel))
        return f"V1 I{program} " + " ".join(tokens)

