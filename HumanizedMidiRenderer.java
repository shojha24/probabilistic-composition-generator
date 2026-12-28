import org.jfugue.pattern.Pattern;
import org.jfugue.player.Player;

import javax.sound.midi.*;
import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

/**
 * HumanizedMidiRenderer.java
 * ===========================
 * Reads JFugue Staccato strings, renders each song to a MIDI Sequence,
 * applies "Sim2Real" humanization, and writes .mid files.
 *
 * Humanization fixes
 * ──────────────────────────────────
 * 1. Chord-group timing.
 * Note-Ons within chordGroupingWindow ticks of each other on the same
 * channel share one timing offset, preventing chord-tone scatter.
 *
 * 2. Queue-based offset tracking (FIX A).
 * Each (channel, pitch) key maps to a Queue<Long> so that repeated
 * pitches are paired chronologically with their own Note-Offs.
 *
 * 3. Exact duration preservation (FIX A continued).
 * Note-Off inherits its paired Note-On's delta.
 *
 * 4. MIN_NOTE_DURATION_TICKS floor.
 * Guards against tick-0 clamping collapsing very short notes.
 *
 * 5. Dynamic chord-grouping window (FIX C).
 * Scales correctly at any sequence resolution (PPQ / 48).
 *
 * 6. Sort after duration enforcement (FIX B).
 * Restores MIDI-spec requirement of ascending ticks.
 *
 * 7. Velocity humanization with per-channel sigma.
 *
 * 8. Per-channel timing bias.
 *
 * 9. Tempo-aware timing sigma (FIX D).
 * Jitter is derived at runtime from the MIDI tempo meta-event, keeping
 * the perceptual variation constant regardless of BPM.
 *
 * 10. Retrigger gap and Overlap resolution (FIX E).
 * Detects identical consecutive notes and forces a short retrigger gap.
 * Safely resolves instances where Gaussian jitter causes a previous 
 * Note-Off to cross over a subsequent Note-On for the same pitch.
 *
 * 11. Arpeggio source-boundary markers.
 * Explicit ARPEVENT markers preserve scheduled chord boundaries while
 * timing humanization is applied.
 */
public class HumanizedMidiRenderer {

    // ── Configuration ────────────────────────────────────────────────────────

    private static String INPUT_FILE = "gen/generated_scores.txt";
    private static String OUTPUT_DIR = "gen/midi_output";        
    private static long ROOT_SEED = 0L;

    private static final double TARGET_JITTER_MS = 15.0;
    private static final double VELOCITY_JITTER_SIGMA = 8.0;

    private static final Map<Integer, Double> CHANNEL_BIAS_MS = new HashMap<>();
    static {
        CHANNEL_BIAS_MS.put(0,  0.0);    // Pad        -- on the beat
        CHANNEL_BIAS_MS.put(1,  8.0);    // Bass       -- slightly behind (pocket feel)
        CHANNEL_BIAS_MS.put(2, -4.0);    // Melody -- slightly ahead (airy)
        CHANNEL_BIAS_MS.put(3, -6.0);    // Arp        -- rushing slightly
        CHANNEL_BIAS_MS.put(9,  2.0);    // Drums      -- fractionally late (groove)
    }

    // ── Entry point ──────────────────────────────────────────────────────────

    public static void main(String[] args) {
        // Add this check right at the start of main()
        if (args.length >= 2) {
            INPUT_FILE = args[0];
            OUTPUT_DIR = args[1];
        }
        if (args.length >= 3) {
            ROOT_SEED = Long.parseLong(args[2]);
        }

        new File(OUTPUT_DIR).mkdirs();

        try (BufferedReader br = new BufferedReader(new FileReader(INPUT_FILE))) {
            String line;
            StringBuilder songBuffer = new StringBuilder();
            String currentSongName   = "";
            boolean recording        = false;

            System.out.println("--- Starting Batch Renderer ---");

            while ((line = br.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) continue;

                if (line.startsWith("START_SONG_")) {
                    currentSongName = line;
                    songBuffer.setLength(0);
                    recording = true;

                } else if (line.startsWith("END_SONG")) {
                    if (recording && songBuffer.length() > 0) {
                        processSong(songBuffer.toString().trim(), currentSongName);
                        recording = false;
                    }

                } else if (recording) {
                    if (songBuffer.length() > 0) songBuffer.append(' ');
                    songBuffer.append(line);
                }
            }
            System.out.println("--- Rendering Complete ---");

        } catch (IOException e) {
            System.err.println("I/O error reading " + INPUT_FILE + ": " + e.getMessage());
            e.printStackTrace();
        }
    }

    // ── Song pipeline ─────────────────────────────────────────────────────────

    private static void processSong(String jfugueString, String name) {
        try {
            Pattern  pattern  = new Pattern(jfugueString);
            Sequence sequence = new Player().getSequence(pattern);

            humanizeSequence(sequence, new Random(deriveSongSeed(name)));

            File outFile = new File(OUTPUT_DIR, name + ".mid");
            MidiSystem.write(sequence, 1, outFile);
            System.out.println("  Rendered: " + name);

        } catch (Exception e) {
            System.err.println("  ERROR rendering " + name + ": " + e.getMessage());
            e.printStackTrace();
        }
    }

    private static long deriveSongSeed(String name) {
        String ordinal = name.startsWith("START_SONG_")
            ? name.substring("START_SONG_".length())
            : name;
        String input = ROOT_SEED + ":humanization:" + ordinal;
        long hash = 0xcbf29ce484222325L;
        for (byte value : input.getBytes(StandardCharsets.UTF_8)) {
            hash ^= (value & 0xff);
            hash *= 0x100000001b3L;
        }
        return hash & Long.MAX_VALUE;
    }

    // ── Tempo helper ──────────────────────────────────────────────────────────

    private static int readTempoMicros(Sequence sequence) {
        for (Track track : sequence.getTracks()) {
            for (int i = 0; i < track.size(); i++) {
                MidiMessage msg = track.get(i).getMessage();
                if (msg instanceof MetaMessage) {
                    MetaMessage meta = (MetaMessage) msg;
                    if (meta.getType() == 0x51) {
                        byte[] data = meta.getData();
                        return ((data[0] & 0xFF) << 16)
                             | ((data[1] & 0xFF) << 8)
                             |  (data[2] & 0xFF);
                    }
                }
            }
        }
        return 500_000; // default: 120 BPM
    }

    // ── MIDI Event Helpers ────────────────────────────────────────────────────

    private static boolean isNoteOn(MidiEvent e) {
        if (!(e.getMessage() instanceof ShortMessage)) return false;
        ShortMessage sm = (ShortMessage) e.getMessage();
        return sm.getCommand() == ShortMessage.NOTE_ON && sm.getData2() > 0;
    }

    private static boolean isNoteOff(MidiEvent e) {
        if (!(e.getMessage() instanceof ShortMessage)) return false;
        ShortMessage sm = (ShortMessage) e.getMessage();
        return sm.getCommand() == ShortMessage.NOTE_OFF 
            || (sm.getCommand() == ShortMessage.NOTE_ON && sm.getData2() == 0);
    }

    private static final String ARPEGGIO_BOUNDARY_MARKER = "ARPEVENT";

    private static boolean isArpeggioBoundaryMarker(MidiEvent event) {
        if (!(event.getMessage() instanceof MetaMessage)) return false;
        MetaMessage meta = (MetaMessage) event.getMessage();
        return meta.getType() == 0x06
            && new String(meta.getData(), StandardCharsets.UTF_8)
                .startsWith(ARPEGGIO_BOUNDARY_MARKER);
    }

    private static List<Long> readArpeggioBoundaries(List<MidiEvent> events) {
        Set<Long> boundaries = new TreeSet<>();
        for (MidiEvent event : events) {
            if (isArpeggioBoundaryMarker(event)) {
                boundaries.add(event.getTick());
            }
        }
        return new ArrayList<>(boundaries);
    }

    private static long nextSourceBoundary(
        List<Long> boundaries,
        long sourceOnset
    ) {
        for (long boundary : boundaries) {
            if (boundary > sourceOnset) return boundary;
        }
        return Long.MAX_VALUE;
    }

    private static void enforceSourceBoundary(
        MidiEvent on,
        MidiEvent off,
        long boundary,
        long minNoteDurationTicks
    ) {
        if (boundary == Long.MAX_VALUE) return;

        long latestOnset = Math.max(0, boundary - minNoteDurationTicks);
        if (on.getTick() >= boundary) on.setTick(latestOnset);
        if (off.getTick() > boundary) off.setTick(boundary);

        long minimumOff = on.getTick() + minNoteDurationTicks;
        if (off.getTick() < minimumOff) {
            if (minimumOff > boundary) {
                on.setTick(latestOnset);
                minimumOff = on.getTick() + minNoteDurationTicks;
            }
            off.setTick(Math.min(boundary, minimumOff));
        }
    }

    private static int compareEvents(MidiEvent e1, MidiEvent e2) {
        int cmp = Long.compare(e1.getTick(), e2.getTick());
        if (cmp != 0) return cmp;
        if (isNoteOff(e1) && isNoteOn(e2)) return -1;
        if (isNoteOn(e1) && isNoteOff(e2)) return 1;
        return 0;
    }

    // ── Humanization ──────────────────────────────────────────────────────────

    private static void humanizeSequence(Sequence sequence, Random rng) {

        int    tempoMicros = readTempoMicros(sequence);
        int    ppq         = sequence.getResolution();
        double msPerTick   = tempoMicros / (ppq * 1000.0);
        double tickSigma   = TARGET_JITTER_MS / msPerTick;

        final long chordGroupingWindow  = Math.max(1, ppq / 48);
        final long minNoteDurationTicks = Math.max(1, ppq / 8);

        for (Track track : sequence.getTracks()) {

            // ── 1. Collect and logically sort ─────────────────────────────
            List<MidiEvent> events = new ArrayList<>();
            for (int i = 0; i < track.size(); i++) events.add(track.get(i));
            
            events.sort(HumanizedMidiRenderer::compareEvents);
            List<Long> sourceBoundaries = readArpeggioBoundaries(events);

            Map<Integer, Integer> channelProgram = new HashMap<>();
            for (MidiEvent event : events) {
                if (event.getMessage() instanceof ShortMessage) {
                    ShortMessage sm = (ShortMessage) event.getMessage();
                    if (sm.getCommand() == ShortMessage.PROGRAM_CHANGE) {
                        channelProgram.put(sm.getChannel(), sm.getData1());
                    }
                }
            }

            // ── 2. Assign timing offsets and group chords ─────────────────
            Map<Integer, Queue<Long>> noteOnOffsets = new HashMap<>();
            Map<MidiEvent, Long> sourceBoundaryByOn = new IdentityHashMap<>();

            // Group Note-Ons into chords per channel
            Map<Integer, List<List<MidiEvent>>> channelChords = new LinkedHashMap<>();
            for (MidiEvent event : events) {
                if (!isNoteOn(event)) continue;
                ShortMessage sm = (ShortMessage) event.getMessage();
                int ch = sm.getChannel();
                long tick = event.getTick();
                if (ch != 2) {
                    sourceBoundaryByOn.put(
                        event, nextSourceBoundary(sourceBoundaries, tick)
                    );
                }
                List<List<MidiEvent>> chords = channelChords.computeIfAbsent(ch, k -> new ArrayList<>());
                if (chords.isEmpty()) {
                    List<MidiEvent> first = new ArrayList<>();
                    first.add(event);
                    chords.add(first);
                } else {
                    List<MidiEvent> lastChord = chords.get(chords.size() - 1);
                    long firstTick = lastChord.get(0).getTick();
                    if ((tick - firstTick) <= chordGroupingWindow) {
                        lastChord.add(event);
                    } else {
                        List<MidiEvent> nextChord = new ArrayList<>();
                        nextChord.add(event);
                        chords.add(nextChord);
                    }
                }
            }

            List<MidiEvent> pedalEvents = new ArrayList<>();
            final long strumDelayTicks = Math.max(1, Math.round(7.0 / msPerTick)); // 7ms stagger

            for (Map.Entry<Integer, List<List<MidiEvent>>> entry : channelChords.entrySet()) {
                int ch = entry.getKey();
                List<List<MidiEvent>> chords = entry.getValue();
                Integer prog = channelProgram.get(ch);
                boolean isGuitar = (prog != null && prog >= 24 && prog <= 31);
                boolean isPiano = (prog != null && prog >= 0 && prog <= 7) || (prog == null && ch == 0);

                double biasMs = CHANNEL_BIAS_MS.getOrDefault(ch, 0.0);
                double biasTicks = biasMs / msPerTick;

                List<Long> baseDeltas = new ArrayList<>();
                for (int chordIdx = 0; chordIdx < chords.size(); chordIdx++) {
                    List<MidiEvent> chord = chords.get(chordIdx);
                    long baseDelta = Math.round(rng.nextGaussian() * tickSigma + biasTicks);
                    baseDeltas.add(baseDelta);

                    if (isGuitar && chord.size() > 1) {
                        boolean downstroke = (chordIdx % 2 == 0);
                        if (downstroke) {
                            chord.sort(Comparator.comparingInt(e -> ((ShortMessage) e.getMessage()).getData1()));
                        } else {
                            chord.sort((e1, e2) -> Integer.compare(
                                ((ShortMessage) e2.getMessage()).getData1(),
                                ((ShortMessage) e1.getMessage()).getData1()
                            ));
                        }
                        for (int k = 0; k < chord.size(); k++) {
                            MidiEvent ev = chord.get(k);
                            int pitch = ((ShortMessage) ev.getMessage()).getData1();
                            int key = (ch << 7) | pitch;
                            long noteDelta = baseDelta + k * strumDelayTicks;
                            noteOnOffsets.computeIfAbsent(key, kn -> new LinkedList<>()).add(noteDelta);
                        }
                    } else {
                        for (MidiEvent ev : chord) {
                            int pitch = ((ShortMessage) ev.getMessage()).getData1();
                            int key = (ch << 7) | pitch;
                            noteOnOffsets.computeIfAbsent(key, kn -> new LinkedList<>()).add(baseDelta);
                        }
                    }
                }

                if (isPiano && !chords.isEmpty()) {
                    for (int chordIdx = 0; chordIdx < chords.size(); chordIdx++) {
                        List<MidiEvent> chord = chords.get(chordIdx);
                        long baseDelta = baseDeltas.get(chordIdx);
                        long onsetTick = Math.max(0, chord.get(0).getTick() + baseDelta);
                        boolean isUnison = !chord.isEmpty();
                        if (isUnison) {
                            int pc0 = ((ShortMessage) chord.get(0).getMessage()).getData1() % 12;
                            for (MidiEvent ce : chord) {
                                if ((((ShortMessage) ce.getMessage()).getData1() % 12) != pc0) {
                                    isUnison = false;
                                    break;
                                }
                            }
                        }
                        try {
                            // Spec 22 §5.4: Strict bare unisons ('1') — lift CC64 immediately at unison boundary
                            if (isUnison) {
                                ShortMessage ccUp = new ShortMessage();
                                ccUp.setMessage(ShortMessage.CONTROL_CHANGE, ch, 64, 0);
                                pedalEvents.add(new MidiEvent(ccUp, onsetTick));
                                continue;
                            }
                            ShortMessage ccDown = new ShortMessage();
                            ccDown.setMessage(ShortMessage.CONTROL_CHANGE, ch, 64, 127);
                            pedalEvents.add(new MidiEvent(ccDown, onsetTick));

                            long releaseTick;
                            if (chordIdx < chords.size() - 1) {
                                long nextOnset = Math.max(0, chords.get(chordIdx + 1).get(0).getTick() + baseDeltas.get(chordIdx + 1));
                                releaseTick = Math.max(onsetTick + minNoteDurationTicks, nextOnset - Math.max(1, ppq / 48));
                            } else {
                                releaseTick = onsetTick + minNoteDurationTicks * 2;
                            }
                            ShortMessage ccUp = new ShortMessage();
                            ccUp.setMessage(ShortMessage.CONTROL_CHANGE, ch, 64, 0);
                            pedalEvents.add(new MidiEvent(ccUp, releaseTick));
                        } catch (InvalidMidiDataException ignored) {}
                    }
                }
            }

            events.addAll(pedalEvents);

            // ── 3 & 4. Apply offsets and velocity jitter ──────────────────
            // Pair overlapping notes in source order. A map of one active
            // note is insufficient when a pitch is retriggered before its
            // previous Note-Off.
            Map<Integer, Queue<MidiEvent>> activeNoteOns = new HashMap<>();
            Map<Integer, Queue<Long>> activeNoteOnDeltas = new HashMap<>();
            Map<Integer, List<MidiEvent[]>> notePairs = new HashMap<>();

            for (MidiEvent event : events) {
                if (!isNoteOn(event) && !isNoteOff(event)) continue;

                ShortMessage sm  = (ShortMessage) event.getMessage();
                int cmd = sm.getCommand();
                int ch  = sm.getChannel();
                int key = (ch << 7) | sm.getData1();

                long delta;
                if (isNoteOn(event)) {
                    Queue<Long> q = noteOnOffsets.get(key);
                    delta = (q != null && !q.isEmpty()) ? q.poll() : 0L;
                    activeNoteOnDeltas.computeIfAbsent(
                        key, k -> new LinkedList<>()
                    ).add(delta);
                    activeNoteOns.computeIfAbsent(
                        key, k -> new LinkedList<>()
                    ).add(event);
                } else {
                    Queue<Long> deltas = activeNoteOnDeltas.get(key);
                    delta = (
                        deltas != null && !deltas.isEmpty()
                    ) ? deltas.poll() : 0L;
                    Queue<MidiEvent> ons = activeNoteOns.get(key);
                    if (ons != null && !ons.isEmpty()) {
                        MidiEvent on = ons.poll();
                        notePairs.computeIfAbsent(
                            key, k -> new LinkedList<>()
                        ).add(new MidiEvent[] {on, event});
                    }
                }

                event.setTick(Math.max(0, event.getTick() + delta));

                if (isNoteOn(event)) {
                    double sigma = (ch == 9) ? VELOCITY_JITTER_SIGMA * 0.5 : VELOCITY_JITTER_SIGMA;
                    int newVel = (int) Math.round(sm.getData2() + rng.nextGaussian() * sigma);
                    newVel = Math.max(1, Math.min(127, newVel));
                    try {
                        sm.setMessage(cmd, ch, sm.getData1(), newVel);
                    } catch (InvalidMidiDataException ignored) {}
                }
            }

            // ── 5. Retrigger gap & Overlap resolution (FIX E) ─────────────
            final long retriggerGapTicks = Math.max(1, ppq / 48); // ~10 ticks
            for (List<MidiEvent[]> pairs : notePairs.values()) {
                for (MidiEvent[] pair : pairs) {
                    enforceSourceBoundary(
                        pair[0],
                        pair[1],
                        sourceBoundaryByOn.getOrDefault(
                            pair[0], Long.MAX_VALUE
                        ),
                        minNoteDurationTicks
                    );
                }
            }
            for (List<MidiEvent[]> pairs : notePairs.values()) {
                pairs.sort(Comparator.comparingLong(pair -> pair[0].getTick()));
                for (int i = 0; i < pairs.size(); i++) {
                    MidiEvent on = pairs.get(i)[0];
                    MidiEvent off = pairs.get(i)[1];
                    if (i > 0) {
                        MidiEvent previousOn = pairs.get(i - 1)[0];
                        MidiEvent previousOff = pairs.get(i - 1)[1];
                        long requiredOff = on.getTick() - retriggerGapTicks;
                        long previousBoundary = sourceBoundaryByOn.getOrDefault(
                            previousOn, Long.MAX_VALUE
                        );
                        if (previousBoundary != Long.MAX_VALUE) {
                            requiredOff = Math.min(
                                requiredOff, previousBoundary
                            );
                        }
                        if (previousOff.getTick() > requiredOff) {
                            long newOff = Math.max(
                                previousOn.getTick() + minNoteDurationTicks,
                                requiredOff
                            );
                            if (previousBoundary != Long.MAX_VALUE) {
                                newOff = Math.min(newOff, previousBoundary);
                            }
                            previousOff.setTick(newOff);
                            if (newOff > requiredOff) {
                                long shift = newOff + retriggerGapTicks
                                    - on.getTick();
                                on.setTick(on.getTick() + shift);
                                off.setTick(off.getTick() + shift);
                            }
                        }
                    }
                    long minOff = on.getTick() + minNoteDurationTicks;
                    if (off.getTick() < minOff) {
                        long boundary = sourceBoundaryByOn.getOrDefault(
                            on, Long.MAX_VALUE
                        );
                        off.setTick(
                            boundary == Long.MAX_VALUE
                                ? minOff
                                : Math.min(minOff, boundary)
                        );
                    }
                }
            }
            for (List<MidiEvent[]> pairs : notePairs.values()) {
                for (MidiEvent[] pair : pairs) {
                    enforceSourceBoundary(
                        pair[0],
                        pair[1],
                        sourceBoundaryByOn.getOrDefault(
                            pair[0], Long.MAX_VALUE
                        ),
                        minNoteDurationTicks
                    );
                }
            }

            // Spec 22 §5.2: Expressive V2 (Channel 2) MIDI — CC1 vibrato + 14-bit Pitch Bend attack scoop on sustained vocal/lead notes
            Integer v2ProgObj = channelProgram.get(2);
            int v2Prog = v2ProgObj != null ? v2ProgObj : -1;
            boolean isV2Lead = (v2Prog >= 52 && v2Prog <= 54)
                || (v2Prog >= 56 && v2Prog <= 71)
                || (v2Prog >= 80 && v2Prog <= 87);
            if (isV2Lead) {
                long halfNoteTicks = 2L * ppq;
                List<long[]> v2Notes = new ArrayList<>();
                for (Map.Entry<Integer, List<MidiEvent[]>> entry : notePairs.entrySet()) {
                    if ((entry.getKey() >> 7) != 2) continue;
                    for (MidiEvent[] pair : entry.getValue()) {
                        long onT = pair[0].getTick();
                        long offT = pair[1].getTick();
                        if (offT - onT >= halfNoteTicks) {
                            v2Notes.add(new long[]{onT, offT});
                        }
                    }
                }
                v2Notes.sort((a, b) -> {
                    int c = Long.compare(a[0], b[0]);
                    return c != 0 ? c : Long.compare(a[1], b[1]);
                });
                List<MidiEvent> exprEvents = new ArrayList<>();
                for (long[] span : v2Notes) {
                    long onT = span[0];
                    long offT = span[1];
                    long dur = offT - onT;
                    try {
                        int modVal = 35 + ((int) (Math.abs(rng.nextGaussian()) * 15.0)) % 31;
                        long vibOnT = onT + Math.min(dur / 4, ppq / 2);
                        ShortMessage modOn = new ShortMessage();
                        modOn.setMessage(ShortMessage.CONTROL_CHANGE, 2, 1, modVal);
                        exprEvents.add(new MidiEvent(modOn, vibOnT));

                        ShortMessage modOff = new ShortMessage();
                        modOff.setMessage(ShortMessage.CONTROL_CHANGE, 2, 1, 0);
                        exprEvents.add(new MidiEvent(modOff, offT));

                        double scoopCents = 40.0 + (Math.abs(rng.nextGaussian()) * 20.0) % 40.0;
                        double scoopMs = 40.0 + (Math.abs(rng.nextGaussian()) * 15.0) % 30.0;
                        long scoopTicks = Math.max(4L, Math.round(scoopMs / msPerTick));
                        scoopTicks = Math.min(scoopTicks, dur / 4);
                        int bendOffset = (int) Math.round((scoopCents / 200.0) * 8192.0);
                        int startBend = Math.max(0, 8192 - bendOffset);
                        int kSteps = 4;
                        for (int s = 0; s <= kSteps; s++) {
                            int val = (s == kSteps) ? 8192 : (startBend + ((8192 - startBend) * s) / kSteps);
                            ShortMessage pb = new ShortMessage();
                            pb.setMessage(ShortMessage.PITCH_BEND, 2, val & 0x7F, (val >> 7) & 0x7F);
                            exprEvents.add(new MidiEvent(pb, onT + (scoopTicks * s) / kSteps));
                        }
                    } catch (InvalidMidiDataException ignored) {}
                }
                events.addAll(exprEvents);
            }

            // ── 7. Re-sort by tick and rebuild track ──────────────────────
            events.sort(HumanizedMidiRenderer::compareEvents);
            for (int i = track.size() - 1; i >= 0; i--) track.remove(track.get(i));
            for (MidiEvent event : events) track.add(event);
        }
    }
}