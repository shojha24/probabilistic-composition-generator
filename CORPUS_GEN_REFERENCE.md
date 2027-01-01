# ACR Corpus Generation and Training Reference

Assuming distributions have already been calculated:

## Prerequisites & SoundFont Setup

```bash
# Audio rendering prerequisites (Ubuntu 24.04 / WSL2):
# Install FluidSynth, ffmpeg, Fluid SoundFont, and MuseScore General Full SoundFont:
sudo apt update
sudo apt install -y fluidsynth ffmpeg fluid-soundfont-gm musescore-general-soundfont-lossless

# Setup multi-SoundFont ensemble directory (Spec 16/17/21/23):
# NOTE: ./soundfonts/ (~1.4 GB total) is .gitignore'd so it is not pushed to GitHub.
# Run the automated fetcher/verifier to link MuseScore_General_Full.sf2, download GeneralUser_GS.sf2
# and TimGM6mb.sf2, and verify SHA-256 + license attributions for all 5 active GM SoundFonts:
#   1. MuseScore_General_Full.sf2 — S. Christian Collins, Frank Wen, Michael Cowgill et al. (MIT / CC0 / PD)
#   2. GeneralUser_GS.sf2 — S. Christian Collins (v2.0.3, 1997-2025; GeneralUser GS License v2.0)
#   3. TimGM6mb.sf2 — Tim Brechbill (GPL-2.0)
#   4. FatBoy-v0.786.sf2 — Chris Wadge & contributors (2018; free for any non-resale use)
#      -> Manual download: https://fatboy.site/ -> place FatBoy-v0.786.sf2 in ./soundfonts/
#   5. Musyng_Kite.sf2 — Musyng Kite contributors (Musical Artifacts #1229; free w/ attribution)
#      -> Manual download: https://musical-artifacts.com/artifacts/1229 -> unpack .sfpack -> place Musyng_Kite.sf2 in ./soundfonts/
python3 scripts/fetch_soundfonts.py --soundfont-dir ./soundfonts

# Verify tools and discovered SoundFonts (and check SHA-256 checksums):
fluidsynth --version
ffmpeg -version
python3 scripts/fetch_soundfonts.py --check-only --soundfont-dir ./soundfonts
python3 -c 'from sound_design import resolve_soundfonts; sfs = resolve_soundfonts(soundfont_dir="soundfonts"); print(f"Found {len(sfs)} soundfonts:", [sf.name for sf in sfs])'
```

### SoundFont Attributions & Licenses

Every SoundFont used in audio rendering is registered in `SOUNDFONT_ATTRIBUTIONS` ([sound_design.py](sound_design.py)) and automatically recorded in rendered audio manifests:

| SoundFont | Author(s) | License | Source |
| :--- | :--- | :--- | :--- |
| **`MuseScore_General_Full.sf2`** (HQ v0.2.1) | S. Christian Collins, Frank Wen, Michael Cowgill, Amir Oosman & contributors | MIT (with CC0 drumline & Public Domain piano samples) | [MuseScore SoundFonts](https://musescore.org/en/handbook/3/soundfonts-and-sfz-files) |
| **`FatBoy-v0.786.sf2`** | Chris Wadge & contributors (2018) | Free for any use (no resale of the SoundFont itself) | [fatboy.site](https://fatboy.site/) |
| **`GeneralUser_GS.sf2`** (v2.0.3) | S. Christian Collins (1997–2025) | GeneralUser GS License v2.0 (free for private & commercial music creation) | [schristiancollins.com](https://schristiancollins.com/generaluser.php) |
| **`TimGM6mb.sf2`** | Tim Brechbill | GPL-2.0 | [Debian `timgm6mb-soundfont`](https://packages.debian.org/timgm6mb-soundfont) |
| **`Musyng_Kite.sf2`** *(unpacked from `.sfpack`)* | Musyng Kite contributors | Free / redistributable with attribution | [Musical Artifacts #1229](https://musical-artifacts.com/artifacts/1229) |
| **`FluidR3_GM.sf2`** *(retired from active rotation; superseded by `MuseScore_General_Full.sf2`)* | Frank Wen (2000–2008); Toby Smithe (2008) | MIT | [Debian `fluid-soundfont-gm`](https://packages.debian.org/fluid-soundfont-gm) |

### Switching Back to the Python Backend (`PCG_BACKEND`)

By default (`PCG_BACKEND=auto`), all pipeline stages automatically use the compiled C++20 native extension (`pcg_native`) whenever it is available for the active Python interpreter. To revert to the legacy Python/Java/FFmpeg backend (e.g. for debugging or parity checks), set `PCG_BACKEND=python`:

```bash
# For an entire shell session:
export PCG_BACKEND=python

# Or per command:
PCG_BACKEND=python python3 target_corpus_gen.py ...
PCG_BACKEND=python python3 render.py ...
PCG_BACKEND=python python3 tools/project_condition_corpus.py ...

# To verify which backend is active (use PCG_BACKEND=native to fail loudly if pcg_native is missing):
python3 -c "import pcg_backend; print(pcg_backend.resolve_backend())"
```

---

## 5,000 Song Production Pipeline (Spec 18)

### Why 5,000 Songs vs. 10,000 Songs (Spec 18 §5.1)
Empirical analysis and sim-to-real transfer benchmarks confirm that **5,000 songs is the optimal corpus scale**:
- **300 Audio Hours / 60,000 Augmented Passes**: 5,000 songs with 12-pitch shift augmentation ($5,000 \times 12 = 60,000$) provides full harmonic coverage and CQT representation learning without representational rigidity on synthetic soundfont envelopes.
- **Statistical Coverage**: Exceeds >1,000 instances per rare chord class.
- **Pipeline Turnaround**: ~2 hours audio render / ~2.5 hours pretraining on modern GPUs.

### Step 1: Generate 5k Target Corpus with Sustained Inversions & Sub-Measure Slicing

- **5,000 songs total** (~500,000 chord events; 3,250 pop/rock, 1,750 jazz; 65/35 split).
- **`--bimodal-natural-ratio 0.5`**: 50% natural distribution (safeguarding real-world frame accuracy and common-chord priors), 50% targeted rare distribution. (Note: pure targeted generation with `--bimodal-natural-ratio 0.0` is also supported for stress-testing rare chord quotas without deficit).
- **`--triad-target-scale 3.0`**: Scales rare triad quotas (`sus2`, `sus4`, `diminished`, `augmented`) by 3.0x within the targeted cohort.
- **`--slice-inversions`** (enabled by default): Splits walking basslines, sustained inversions, and approach notes into sub-measure time-aligned Harte labels (e.g. `0.000 2.000 C:maj`, `C:maj/3`, `C:maj/7`).
  - **Distributional Alignment of Bass Movement (Spec 19 §4.1)**: For `pop_rock`, 4-beat whole-note chords playing root-5th groove patterns retain their root-position whole-measure annotation (e.g. `0.000 4.000 C:maj`). While the audio rhythmically alternates root and fifth, retaining the root-position label avoids the 10x–50x overrepresentation of `/5` slash labels in synthetic corpora, aligning non-root bass distributions with empirical benchmarks (0.5% in Billboard, 1.0% in Isophonics). Whole-note chords in jazz and genuine sustained inversions (`--sustained-inversion-rate`) continue to receive authentic sub-measure slash annotations.

```bash
python3 target_corpus_gen.py \
  --target-events 500000 \
  --total-songs 5000 \
  --pop-rock-ratio 0.85 \
  --bimodal-natural-ratio 0.60 \
  --triad-target-scale 1.0 \
  --temperature 1.60 \
  --sustained-inversion-rate 0.085 \
  --no-chord-rate 0.036 \
  --macro-structure-rate 0.85 \
  --slice-inversions \
  --debug \
  --seed 15001 \
  --dist-dir ./distributions \
  --out-dir ./gen/acr-target-5k
```

### Step 2: Canonical Multi-Role Rendering

- Renders V0 chords/arpeggios, V1 bass, V2 melody, V9 percussion.
- 30% arpeggios / 70% pads; melody and percussion included in canonical master.
- **Bass-Absent Arrangements (`--bass-percent 85`, Spec 20 §3.2)**:
  - 15% of songs are rendered without a dedicated `V1` bass track (`bass_module_active=False`), preferentially on acoustic piano/guitar arrangements.
  - Automatically enforces root retention (`voicing/rootless.py`), lowest-voice bass anchoring in `V0` (`min(V0.midi) % 12 == expected_bass_pc`), and beat-1 bass attacks in arpeggio mode.
- **Metrically Grounded Bass Fidelity & Articulation (Spec 20 §§2–3)**:
  - Chord-quality-aware walking bass intervals (`minor`/`dim`/`sus4`/`sus2`/`aug`), downbeat velocity accent with weak-beat attenuation, rhythmic root/octave pulses with legato/staccato gate-length diversity, and brief beat-4 pickups instead of 50/50 half-note 5th splits.
- **Extended Bass Tessitura & Patch Prioritization (Spec 18 §3)**:
  - Explores E1 (MIDI 28) to G3 (MIDI 55) with 20% octave jitter to high walking/slap registers.
  - Prioritizes GM 33 (*electric-bass-finger*), GM 34 (*electric-bass-pick*), GM 32 (*acoustic-bass*), and GM 35 (*fretless-bass*), while deprecating plain synth/slap rompler patches.
- **Percussion Velocity Humanization (Spec 18 §4)**:
  - Drum hits incorporate Gaussian velocity jitter: kick and snare ($100 \pm 8$), closed/pedal hi-hat ($80 \pm 12$).
- **Human Vocal Formants (Spec 17 §3)**: Melody engine catalog integrates GM programs 52 (*Choir Aahs*), 53 (*Voice Oohs*), and 54 (*Synth Voice*), prioritized for pop/rock verses, choruses, and ballads ($\ge 25\%$ vocal lead selection rate).
- **Third-Masking & Pentatonic Melody Framework (Spec 19 §4.2)**:
  - Eliminates major 3rd and minor 3rd pitch candidates during power (`5`), suspended (`sus4`, `sus2`), and unison (`1`) chords, preventing harmonic ambiguity and false major/minor triad classifications.
  - Constrains melody notes over power chords (`5`) strictly to the pentatonic/blues framework $\{0, 5, 7, 10\}$ relative to the root interval.
- Melody generation automatically applies legato phrase-level breathing, voice-leading memory, and stepwise motion.
- Only the `score` stage is needed here; condition projection handles MIDI & audio.

```bash
python3 render.py \
  --in-dir ./gen/acr-target-5k/pop-rock-labels \
  --in-dir ./gen/acr-target-5k/jazz-labels \
  --out ./gen/acr-canonical-5k-all-roles.txt \
  --seed 25001 \
  --mode mixed \
  --arpeggio-percent 30 \
  --pad-percent 70 \
  --bass-percent 85 \
  --percussion-percent 100 \
  --melody-condition naturalistic \
  --melody-percent 100 \
  --melody-profile mixed \
  --melody-decoder sequence_beam \
  --melody-phrase-bars 4 \
  --melody-breath-beats 2.0 \
  --melody-stepwise-bonus 2.00 \
  --melody-repeat-penalty -0.60 \
  --stage score
```

### Step 3: Project Conditions & Multi-SoundFont Audio Render with Low-End DSP & Production FX
/
- Reuses canonical V0/V1/V2/V9 blocks without symbolic regeneration.
- **Multi-SoundFont Song Rotation (v6.1 default `--no-per-stem-soundfonts`; optional `--per-stem-soundfonts`)**: Deterministically rotates GM SoundFonts per song ordinal (keeping cross-stem levels/tails consistent for v6.1), with optional per-role SoundFont mixing via `--per-stem-soundfonts`.
- **Zero-Time-Drift FluidSynth Micro-Tuning (`--detune-cents 15.0`, v6.1)**: Applies per-song micro-tuning pitch-only inside FluidSynth (`fluid_synth_activate_octave_tuning`) instead of `asetrate/aresample`, guaranteeing 0.0s chord-label drift across long songs.
- **Expressive `V2` Lead & Vocal-Band DSP (Spec 22 §5.2 / v6.1)**: Sustained `V2` vocal/lead notes emit gentle CC1 vibrato (pitch-bend scoops disabled in v6.1 to prevent CQT bin smearing); `V2` audio stems receive a vocal-formant contour (`220 Hz` HPF, `1200 Hz +1.5 dB` presence bell, `9000 Hz` LPF preserving upper extensions).
- **Low-End Mix Engineering & DSP (Spec 18 §2)**:
  - **Split-Band Dry Low-End Reverb Anchor**: Wet convolution path applies a high-pass filter at 150 Hz (`highpass=f=150`) before RIR convolution, keeping sub-150 Hz bass fundamentals completely dry, punchy, and phase-coherent.
  - **Bass Amp Drive & Cabinet Saturation**: FFmpeg filter on `V1` applies soft cubic saturation (`aeval='val(0)-0.05*val(0)^3'`), 120 Hz low-shelf warmth (`lowshelf=f=120:g=2.0`), and 3500 Hz low-pass filter (`lowpass=f=3500`) to remove harsh GM click noise.
  - **Stem Level Rebalancing**: `V0: 0.0 dB`, `V1: 1.0 dB` (down from +3.0 dB), `V2: -1.0 dB`, `V9: -1.5 dB` (up from -6.0 dB for realistic kick-bass masking).
  - **Stereo Spatialization**: `V1` and `V2` anchored dead-center; `V0` and `V9` receive subtle $\pm 20\%$ stereo panning in stereo profiles.
- **Studio Production FX (`--production-fx`, default True), Room/Tape Noise Floor (`--noise-floor`, default True) & Codec Augmentation (`--codec-aug`, default True, Spec 21/22)**:
  - **Mid-Band Body / Presence Glue & Sub-Trim (Spec 22 §3.1)**: `-3.0 dB` low-shelf at `140 Hz`, `+3.2 dB` peaking bell at `600 Hz` (`Q = 0.65`), and `+2.8 dB` high-shelf at `1800 Hz`, plus subtle `V0` cab presence variation (`±1.5 dB` @ `3 kHz`).
  - **Bracketed Bus Compression (`compand`, Spec 22 §3.1)**: `12 ms` attack / `130 ms` release (`-80/-80|-48/-46|-24/-17|-12/-12|0/-7.5`) preserving deep `N`-frame silence while gluing active chord frames to `std ≈ 0.146`.
  - **Per-Song Room/Tape Noise Floor (`--noise-floor`, Spec 22 §3.2)**: Deterministic post-loudnorm, pre-limiter `150 Hz` high-passed pink (60%) or `150–6500 Hz` band-limited tape (40%) ambient floor at `-64` to `-52 dBFS` RMS, paired with 70% silent / 20% sparse (`-28 vel`) / 10% full-break percussion during `N` segments to hit `N_mean ≈ -0.68` and `Δ_N ≈ 0.27`.
  - **Real Lossy Codec Round-Trip (`--codec-aug`)**: 65% lossless FLAC, 15% real FFmpeg `libmp3lame` (`96/128/160 kbps`), 10% real FFmpeg `aac` (`96/128 kbps`), and 10% `vintage_lofi` (`60–7500 Hz`).
  - **Multi-Amp Power Chord Rotation (Spec 22 §5.4)**: 4 deterministic guitar amp profiles (`classic_rock` 35%, `high_gain_metal` 35% with `tanh(3.2*x)` drive, `clean_crunch` 20%, `acoustic_dry` 10%).
  - **Analog Tape Saturation (`aeval`)**: Soft polynomial overdrive saturation (`val(0)-0.1*val(0)^3|val(1)-0.1*val(1)^3`) emulating vintage console tape harmonics.
  - **Spectral EQ Tilt Jitter**: Randomized high/low-shelf tilt ($\pm 1.5$ to $3.0\text{ dB}$ around 1.5 kHz) preventing Conformer over-indexing.
  - **True Peak Limiting & Loudness Normalization**: Mastered to $-18\text{ LUFS}$ with $-1.0\text{ dBTP}$ ceiling.
- **Power Chord Saturation & Tube Overdrive (Spec 19 §4.3)**:
  - Rhythm guitar tracks (`V0`) featuring power chords (`5`) automatically receive asymmetric tube overdrive modeling to bridge acoustic energy and avoid dry synthetic sterile textures:
    - 100 Hz low-shelf pre-emphasis cut (`lowshelf=f=100:g=-3.0`) preventing intermodulation mud.
    - Asymmetric soft cubic clipping saturation (`aeval='(3/2)*val(0)*(1-(val(0)*val(0))/3)':c=same`) emulating driven 12AX7 preamp triodes.
    - 4.5 kHz high-shelf cabinet resonance control (`highshelf=f=4500:g=-6.0`) simulating a 4x12 guitar cabinet speaker cone dropoff.
    - 250 Hz low-shelf body resonance boost (`lowshelf=f=250:g=2.5`) restoring guitar cabinet punch.
  - Enabled by default via `--power-chord-distortion` (can be disabled with `--no-power-chord-distortion`).
- **Guitar strum stagger**: 5–10 ms string stagger with down/up stroke alternation.
- **Piano damper pedal**: CC64 sustain pedal events across chord transitions.

```bash
# Mandatory Pre-Flight Realism Audit (Spec 22/23 Pillar 0):
# Run this 100-song smoke check BEFORE launching any 5,000-song render!
python3 tools/audit/audit_preflight.py --dist-dir ./distributions --overlap-cert ./distributions/overlap_certificate.json --out-dir ./gen/preflight-v7

SOUNDFONT_DIR="./soundfonts"
FALLBACK_SOUNDFONT="./soundfonts/MuseScore_General_Full.sf2"

# Clear stale cached stems before re-rendering a new corpus version into the same out-dir
rm -rf ./gen/acr-conditions-5k/_stems

python3 tools/project_condition_corpus.py \
  --canonical ./gen/acr-canonical-5k-all-roles.txt \
  --out-dir ./gen/acr-conditions-5k \
  --conditions naturalistic \
  --seed 25001 \
  --melody-percent 70 \
  --percussion-percent 70 \
  --stage audio \
  --soundfont-dir "${SOUNDFONT_DIR}" \
  --soundfont "${FALLBACK_SOUNDFONT}" \
  --gain-jitter-db 3.0 \
  --reverb \
  --detune-cents 15.0 \
  --production-fx \
  --power-chord-distortion \
  --noise-floor \
  --codec-aug \
  --no-per-stem-soundfonts
```

### Step 4: Build Synthetic Storage, Pretrain & Zero-Shot Evaluate ChordFormer

In `ChordFormer-Artificial-Dataset-Benchmarking`:

```bash
# Clear stale synthetic caches (required whenever synthetic audio changes)
rm -rf cache_data/CQTV2/synth_naturalistic \
       cache_data/FrameCount/source=cqt/synth_naturalistic \
       data/synth_naturalistic_lab

# Convert synthetic JSON annotations to Harte .lab files (4,250 Pop/Rock + 750 Jazz)
python convert_synth_labels.py --total_songs 5000 --pop_count 4250

# Extract CQTs and build synthetic HDF5 storage
python create_synth_storage.py --overwrite --num_songs 5000 --num_workers 16

# Stage 1: Synthetic pretraining (7 epochs, ~10,500 steps at batch_size=36)
# LR schedule: 1e-3 (4 epochs) -> 1e-4 (2 epochs) -> 1e-5 (1 epoch)
python pretrain_synthetic.py \
  --batch_size 36 \
  --num_workers 8 \
  --total_songs 5000 \
  --save_name chordformer_head16_synth_pretrain_v6 \
  --no_load_checkpoint

# Stage 1.5: Zero-shot 6-head CRF evaluation & confusion matrices (1,217 real songs)
mkdir -p evals cf_mats
python eval_heads.py \
  --model_pattern "chordformer_head16_synth_pretrain_v6.best" \
  --crf_penalty 2.0 \
  --tau 0.0 \
  --save_path evals/eval_heads_zeroshot_v6_report.txt \
  --cm_dir cf_mats/confusion_matrices_zeroshot_v6

# Stage 1.5: Zero-shot HMM decoding & MIREX / WCSR evaluation
python val_chordformer_head16.py "chordformer_head16_synth_pretrain_v6.best" full --n_jobs 12
python test_for_all_mirex.py "output/output_chordformer_head16_synth_pretrain_v6.best_hmm_full/jam/"
mv eval_results.txt evals/eval_mirex_zeroshot_v6_results.txt
mv eval_detailed_breakdown.txt evals/eval_mirex_zeroshot_v6_breakdown.txt
mv confusion_matrix.png cf_mats/confusion_matrix_zeroshot_v6.png
mv confusion_matrix.pdf cf_mats/confusion_matrix_zeroshot_v6.pdf
```

---

## Output Architecture

Condition outputs are written under:
```
gen/acr-conditions-5k/<condition>/scores.txt
gen/acr-conditions-5k/<condition>/scores.txt.manifest.json
gen/acr-conditions-5k/<condition>/midi/START_SONG_<ordinal>.mid
gen/acr-conditions-5k/<condition>/audio/song_<ordinal>/mix.flac
```

Shared canonical audio stems are rendered once under:
```
gen/acr-conditions-5k/_stems/audio/song_<ordinal>/<track>.flac
```

Condition audio mixes are generated by mixing the active role stems via FFmpeg:
```
[V1 stem]  --> [amp_sat + lowshelf + lowpass] ------------------------------+
[V0 stem]  --> [tube_sat (if power chords)] --> [panning +-20%] ------------+--> amix --> [split dry] -----------------------------------------+--> eq_tilt --> tape_sat --> compand --> loudnorm
[V2 stem]  --> [center] ---------------------------------------------------+             --> [highpass=150] --> afir(RIR) --> amix(dry+wet) -+
[V9 stem]  --> [panning -+20%] --------------------------------------------+
```
The condition manifests retain the full provenance: audio checksums, SoundFont checksums, renderer versions, selected role mask, mix profile, EQ tilt applied, power chord distortion applied, and production FX metadata.
