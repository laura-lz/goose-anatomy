# Apple Watch Hand/Force Sensing Harness

Research harness for three independent stock-hardware paths on Apple Watch SE (2nd generation): acoustic hand pose, high-rate IMU bio-acoustics, and active vibrometric force sensing. The immediate job is ground-truth synchronization and capability gating, not product UI or real-time inference.

## Components

- watchOS capture app: 100 Hz baseline, 200 Hz device motion, raw batched accelerometer probe, timestamped haptic sweeps, and full-duplex audio probes.
- iPhone receiver: receives and shares watch exports.
- Mac camera: continuous palm-facing MediaPipe capture at measured frame rate, with 20 non-wrist joints relative to the wrist.
- Python tools: clock alignment, session assembly, IMU analysis, capability reports, and audio/AEC analysis.

The original device-motion CSV contract remains unchanged:

```csv
trial,label,t,gravx,gravy,gravz,rrx,rry,rrz,uax,uay,uaz
```

The watch also exports `watch_sensor_events.csv` containing raw accelerometer, gyro, batched-accelerometer, and haptic-marker events, plus `watch_gesture_trial_manifest.jsonl` containing clock anchors, device metadata, trial purpose, batch statistics, and runtime errors.

## Next Session: Gate 1 and Cheap Probes

Install the newest **WatchGesturesNative Watch App** build directly to the physical Watch. Export now snapshots the current capture batch and resets the live CSV/manifest files, so export once after each block below. A queued transfer keeps its immutable snapshot while the next batch starts at trial 1 with a new session ID.

Run these blocks in order.

### 0. Myotonometry salvage gate

Run this once before acoustic Gate 1. It tests whether the earlier Taptic negative came from the wrong feature rather than insufficient sampling. Keep the scope to Phase A.

1. Install the newest Watch build. In Setup select Purpose **Myoton salvage**, Strap **Tight**, and Haptic **Click**.
2. Support the arm in a fixed posture and fully relax the hand. Mark the Watch and strap positions and do not re-don it during the block.
3. Record and wait until the measured raw-accelerometer rate appears near 798 Hz.
4. Press **Run 20 impulses**. Remain still for about 40 seconds until **Myoton impulses complete**, then Stop.
5. Repeat one trial for each Haptic option: Click, Start, Stop, Success, Failure, Retry, Notification, Direction up, and Direction down.
6. Export once after all nine trials.

Each trial records 20 impulses at two-second spacing. Markers use the same monotonic clock as the 800 Hz accelerometer, and the manifest records haptic type, impulse count, strap tension, Watch model, and watchOS build.

```sh
.venv/bin/python analysis/analyze_myotonometry.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --output captures/myotonometry_fits.csv \
  --spectrum-output captures/myotonometry_raw_spectra.csv
```

The analyzer reports unfiltered 5-45 Hz and 150-235 Hz spectrum diagnostics per axis, discards the first 30 ms, applies a zero-phase 5-45 Hz Butterworth filter, and fits `A exp(-alpha t) sin(2 pi f t + phi) + c` over 30-430 ms. It reports `f`, `alpha/f`, amplitude, and R2 for every impulse and the coherent 20-impulse average. Phase A passes only when coherent R2 is at least 0.7, at least half the individual impulses fit at R2 at least 0.7, and their frequency SD is at most 5 Hz. Only then design Phase B force trials. Regardless of the verdict, acoustic Gate 1 is next.

### 1. Acoustic capability

1. On the capture screen, open **Setup** (gear), then **Audio gate**.
2. Select **Capability** and press **Check capability**.
3. Grant microphone access. The result reports the actual input/output rates, granted mode, and whether `.measurement` appears in `availableModes`.
4. Export the result. If setting Measurement fails or the reported active mode is not Measurement, stop acoustic testing but continue with the aliasing and passive-event blocks. Treat `availableModes` as a separate diagnostic: this Watch has been observed accepting Measurement even while advertising only Default.

The desired rate sequence is 96 kHz, then 48 kHz. The installed watchOS SDK exposes `.measurement` and `availableModes` but explicitly marks `setPreferredSampleRate` unavailable, so the app cannot actually make either preference request. Metadata records both desired targets, the API limitation, and the route rate watchOS grants. At roughly 96 kHz, faithful EchoForce `20-29 kHz` and WatchHand `18-21 kHz` are available. At roughly 48 kHz, WatchHand remains available and the inward test shifts to `18-23 kHz`. An asymmetric 48 kHz input / 44.1 kHz output route narrows inward excitation further to `18-20.5 kHz`. Neither shifted case is a faithful reproduction of EchoForce's band or range resolution.

Analyze the exported capability metadata:

```sh
.venv/bin/python analysis/analyze_audio_probe.py \
  --metadata path/to/audio_gate_capability_METADATA.json
```

### 2. Accelerometer aliasing gate

1. In Setup select Purpose **Aliasing gate** and Strap **Medium**.
2. Record, wait for raw batches to begin, then press **Run alias tones**.
3. Remain still while the Watch plays 900, 1000, 1100, 1700, 1900, 2500, 2700, 3300, and 3500 Hz for two seconds each.
4. Wait for **Aliasing gate complete**, Stop, then Export.

```sh
.venv/bin/python analysis/analyze_alias_probe.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --output captures/alias_probe.csv
```

The analyzer uses the measured accelerometer rate for each trial and tests the exact folded frequency `abs((f + Fs/2) mod Fs - Fs/2)`. At the observed approximately 798 Hz rate, the revised tones land around 102, 202, 302, 104, 304, 106, 306, 108, and 308 Hz. This avoids the near-DC and near-Nyquist targets in the original pilot. It reports amplitude relative to the lowest drive frequency; a low-frequency control plus a drive at or above 2500 Hz both exceeding 10 dB local SNR count as a broadband pass candidate.

The revised alias sequence uses waveform amplitude `0.70`. The earlier pilot used `0.35`; the manifest records amplitude so the datasets remain distinguishable.

The measured result is one repeatable `900 -> approximately 102 Hz` alias, with the same-band 1700, 2500, and 3300 Hz drives roughly 12-17 dB lower and below the detection threshold. This closes only the end-to-end **Watch speaker -> chassis/strap -> accelerometer** active path. It cannot attribute the rolloff to the speaker, mechanical coupling, or accelerometer. An external broadband surface drive can separate those factors later, but it does not outrank Gate 1. Passive contact-coupled events do not use the Watch speaker and remain open.

### 3. Full acoustic gate: pose and force

Only continue if the capability result actually grants Measurement mode and the output route supports the selected band's Nyquist limit.

#### Finger-cadence discriminator

Before interpreting held-pose or camera-cluster results, run the cadence discriminator. It asks only whether finger-only movement creates repeatable, frequency-locked modulation in the airborne echo profile.

1. Open `analysis/cadence_metronome.html` on the Mac. It is visual-only; do not use an audible metronome because clicks can contaminate the ultrasonic recording.
2. Wear the Watch dorsally. Support the forearm flat on a table with the hand extending past the edge, and keep the wrist angle fixed.
3. In **Audio gate**, choose **Finger cadence**. Keep the fixed Reference band and `0.45` drive shown by the app.
4. Select **Still control** on both devices. Start the Watch run, immediately start the Mac cue, remain still for 45 seconds, then export.
5. Repeat separate exported runs for `0.7 Hz`, `1.0 Hz`, and `1.3 Hz`. One cycle means **open -> closed -> open**; follow the Mac's OPEN/CLOSE display rather than moving once per beat.
6. Keep wrist, crown, strap, media volume, posture, and room setup unchanged across all four runs.

Each cadence export contains raw input audio, the input-rate reference chirp, frame diagnostics, metadata, and a simultaneous standard device-motion CSV. The cadence gate retains the route-stable 10 ms chirp because 10 ms is an exact integer sample count at both 48 kHz input and 44.1 kHz output. WatchHand's 12.5 ms chirp requires a symmetric 48 kHz route; this cheap gate tests slow periodic modulation rather than reproducing its model input.

After sharing all four exports to one directory:

```sh
.venv/bin/python analysis/analyze_cadence_gate.py \
  --directory ~/Downloads \
  --output analysis/results/cadence_gate.csv \
  --plot analysis/results/cadence_gate.png
```

The analyzer discards the first and last three seconds, applies direct-path alignment and a short temporal median filter, and measures spectral SNR at each commanded frequency in reflection bins 14-56. It resamples the timestamped IMU trace to its nominal grid when polling misses updates. A cadence counts only when multiple bins exceed threshold and the response is at least 3 dB above the still control at the same frequency. It reports original and differential profiles separately, compares direct-path and near-case controls, and flags rotation/user-acceleration periodicity above the corresponding still baseline as a watch-motion confound. Two or more unconfounded commanded frequencies support building the full camera-supervised WatchHand-style pipeline; one requires replication.

For a detected but motion-confounded cadence, run the stricter mechanism check:

```sh
.venv/bin/python analysis/analyze_cadence_mechanism.py \
  --directory ~/Downloads \
  --output analysis/results/cadence_mechanism.csv \
  --plot analysis/results/cadence_mechanism.png
```

It replaces integer direct-path alignment with parabolic sub-bin alignment, measures any remaining direct-peak displacement at the cadence frequency, tests whether modulation merely follows the static profile gradient, and saves phase-folded range profiles. Survival rules out a residual common shift of the correlation profile, but simultaneous cadence-locked gyroscope motion still leaves orientation and finger motion confounded.

Verify the detector before using real files:

```sh
.venv/bin/python analysis/analyze_cadence_gate.py --synthetic
```

#### Bounded per-finger decision

Run this once after cadence modulation has been established. It decides whether the acoustic channel contains reproducible finger-specific range structure; it is not model-data collection.

1. Mark the strap position and wrist angle. Wear the Watch dorsally with the forearm braced flat and the hand beyond the table edge. Keep media volume at maximum.
2. Open `analysis/per_finger_metronome.html` on the Mac. In the Watch app open **Gate 1**, select **Per-finger test**, and select the same numbered block on both devices.
3. Start the Watch block, then immediately press Start on the silent Mac cue. Each block lasts 90 seconds and uses one complete relax-flex-relax cycle per second.
4. After exporting **Still (start)**, validate the new converted frame clock with `analyze_per_finger_feasibility.py --directory <session-directory> --validate-clock`. Continue only when it reports `PASS`; this uses the required first block and adds no collection.
5. Record and export exactly this order: **Still (start), All fingers, Thumb only, Index only, Pinky only, Still (end)**. Move only the named finger; keep all others relaxed. Do not remove or reposition the Watch between blocks.
6. Put the 30 exported files in one otherwise empty directory. A block consists of input WAV, reference WAV, frame CSV, metadata JSON, and IMU CSV.

The dedicated stage uses a 600-sample source chirp at 48 kHz (12.5 ms, 80 fps). The Watch's measured output route is 44.1 kHz, so AVAudioEngine performs continuous source-rate conversion; this is not equivalent to constructing a rounded 551-sample output chirp. The analyzer rejects the session if the metadata, measured input frame rate, direct-path SNR, or direct-peak drift do not confirm a stable frame clock.

```sh
MPLCONFIGDIR=.matplotlib-cache .venv/bin/python \
  analysis/analyze_per_finger_feasibility.py \
  --directory ~/Downloads/per-finger-session
```

The analyzer saves complete unaligned matched-filter profiles as compressed float arrays while retaining the raw WAV/reference pair as the source of truth. It then performs sliding fractional direct-path alignment, a three-frame temporal median filter, direct-path magnitude normalization, synchronized attitude regression, per-bin 1 Hz modulation relative to both still blocks, and split-half finger-pattern matching.

The fixed decision requires every single finger to have at least three residual bins at `>=6 dB`, with median top-five excess `>=6 dB`, and at least five of six held-out half-blocks to match their own finger. Failure to detect any finger or failure of split-half matching closes the pose direction after this one session. Attitude regression is reported as a sensitivity analysis because perfectly correlated Watch and finger motion cannot be causally separated by regression alone.

#### Interleaved recording-level pose gate

This supersedes the one-recording-per-finger accuracy estimate. Every recording contains all three labels, and evaluation leaves one whole recording out, so file-specific drift cannot stand in for finger identity.

1. Install the latest Watch build. In **Audio gate**, select **Interleaved fingers** and confirm `left wrist`, `crown right`, and dorsal mount.
2. Brace the forearm flat and keep the wrist still. Select **Round 1 of 4** and press **Run interleaved round**.
3. Follow the large Watch prompt. Each four-second trial is: `RELAX` for 1 second, `FLEX <finger>` and hold for 1.5 seconds, then `RELAX` for 1.5 seconds. Move only the named finger.
4. Export the round, then repeat rounds 2, 3, and 4 without removing or repositioning the Watch. Each 72-second round contains six trials per finger in a balanced order.
5. Put the 20 exported files in an otherwise empty directory. Each round exports input WAV, reference WAV, frame CSV, metadata JSON, and IMU CSV.

```sh
MPLCONFIGDIR=.matplotlib-cache .venv/bin/python \
  analysis/classify_interleaved_echo.py \
  --directory ~/Downloads/interleaved-finger-session \
  --output-dir analysis/results/interleaved_echo
```

The predeclared primary test uses WatchHand-style direct-relative bins `0-59`, original plus differential magnitude, and leave-one-recording-out cross-validation. It must reach at least 60% accuracy, 0.55 macro F1, 45% accuracy in every held-out round, and `p < 0.05` against within-recording label permutations. The old bins `14-56`, an extended `0-119` profile, and phase representations are reported only as secondary sensitivity analyses.

#### Known-reflector range calibration

Run this before interpreting any range-resolved finger result. Keep the Watch, wrist, strap, table, and room fixed throughout. Use a flat reflector centered directly above and parallel to the Watch screen, like a small ceiling spanning both the left speaker and right microphone. A paper-filled plastic folder is adequate if it stays flat. Measure the perpendicular gap from the Watch glass to the nearest reflector surface; do not place the reflector only beside one port or beyond the fingertips.

1. In **Audio gate**, choose **Range calibration**.
2. Select **No board baseline**, keep the distal space clear, run the 12-second capture, and export it.
3. Without moving the Watch, record and export separate captures at `10 cm` and `30 cm`. The other distances are optional for a fuller calibration.
4. If the two-point check detects the expected shift, add `20 cm` before calling the range axis validated. A failure at `10` versus `30 cm` is already useful because their expected separation is much larger than the compressed-pulse width.
4. Put the 24 exported files in one otherwise empty directory. Each condition exports input WAV, reference WAV, frame CSV, and metadata JSON.

```sh
MPLCONFIGDIR=.matplotlib-cache .venv/bin/python \
  analysis/analyze_range_calibration.py \
  --directory ~/Downloads/range-calibration-session \
  --output-dir analysis/results/range_calibration
```

The range-calibration waveform is a 600-sample cosine-tapered `18-21 kHz` chirp followed by a 600-sample silent guard, repeated at 40 fps. The guard makes the physical ambiguity interval about `4.29 m`; numerical FFT zero-padding alone cannot remove ambiguity from an endlessly repeated chirp. The cosine taper lowers compressed sidelobes at the cost of a wider main lobe.

The analyzer aligns every profile to the sliding fractional direct-path peak, removes per-frame common mode, subtracts the no-board profile, reports the original direct-path index and aligned index zero, and tests whether the strongest board-dependent return advances with distance at the expected `2 Fs / c` slope. The nominal lag-bin spacing is about `3.57 mm`; adjacent lag bins are oversampled, not independently resolved. Because the Watch speaker and microphone are separated, direct-path alignment can introduce a nonzero range intercept. Passing requires the measured slope and monotonic ordering, not an artificially forced zero intercept.

1. Open **Audio gate**, select **1-3 kHz**, and run the audible gate in a quiet room.
2. Hold still for the first two seconds. For the remaining six seconds, move fingers roughly 10 cm from the Watch without moving the wrist.
3. Confirm an obvious direct-path peak/SNR on the Watch and Export.
4. Analyze the WAV/reference/metadata files. If audible plumbing passes, continue with both orientations below.

**Outward / WatchHand:** Wear the Watch **dorsally** (body on the back of the wrist), select **Outward hand**, and confirm **Dorsal (back)** under Mount. Keep the Watch facing distally toward the hand. Hold still for two seconds, then move the fingers roughly 10 cm from the Watch for six seconds without moving the wrist. The app emits `18-21 kHz`. Export the four result files.

**Inward / EchoForce:** Flip the Watch to the **volar** side (body on the palm side of the wrist), select **Inward forearm**, and confirm **Volar (palm)** under Mount. Keep the transducers facing toward the proximal forearm. Relax for two seconds, then repeatedly grip and release for six seconds while keeping wrist and forearm position fixed. The app selects `20-29 kHz` when the granted route is at least 80 kHz, or a shifted `18-23 kHz` band at approximately 48 kHz. Export the four result files.

Mount side and acoustic target direction are separate metadata fields. The stage picker defaults to the literature-matched side but the Mount picker remains overrideable. If either direction produces an active response, repeat it once on the opposite side before larger data collection; only that matched crossover isolates the placement effect from task and frequency-band differences.

Set the physical **Wrist** and **Crown** pickers before every run. Those manual values drive filenames and primary metadata; the `WKInterfaceDevice` configuration is recorded separately because it may not match how the Watch was physically moved. The Gate 1 player generates native 10 ms chirps at each side of an asymmetric route: 441 output samples at 44.1 kHz and a separately generated 480-sample correlation reference at 48 kHz. This avoids relying on implicit sample-rate conversion while preserving a common physical chirp period.

For the placement sweep, keep **Outward hand**, **Dorsal**, and **Reference** fixed and record all four physical combinations: left wrist/crown left, left wrist/crown right, right wrist/crown left, and right wrist/crown right. Set the two manual pickers to match before each run. Use the same finger-motion cadence in every trial. If all four remain weak, choose the best geometry and repeat once with **Wide 12-20.5**; treat that as a commodity-hardware optimization rather than a faithful WatchHand replication.

```sh
.venv/bin/python analysis/analyze_audio_probe.py \
  --metadata path/to/audio_gate_STAGE_metadata.json \
  --input path/to/audio_gate_STAGE_input.wav \
  --reference path/to/audio_gate_STAGE_reference.wav \
  --output captures/audio_gate_STAGE_frames.csv
```

The gate reports direct-path peak bin, magnitude, SNR, last-100-frame jitter, the first-two-second peak trend, early-to-late AEC-like decay, and differential-profile energy after the active period begins. After direct-path alignment, motion energy uses only reflection bins **14-56** (approximately 5-20 cm at 48 kHz); the direct peak and near-case bins are excluded. A decaying static peak is not an automatic failure when moving reflections survive. Either an outward finger response or an inward grip/release response keeps the acoustic path alive. Outward supports pose work; inward supports force work and then requires dynamometer ground truth.

For held-pose analysis, use the original echo profile as well as the differential. The analyzer keeps each hold intact during validation and reports raw-original, session-centered, state-reference-centered, and differential results:

```sh
.venv/bin/python analysis/analyze_audio_pose_profiles.py \
  --name RUN_NAME \
  --protocol pose \
  --metadata path/to/audio_gate_outward_METADATA.json \
  --input path/to/audio_gate_outward_INPUT.wav \
  --reference path/to/audio_gate_outward_REFERENCE.wav
```

Before interpreting an outward null, characterize usable ultrasonic drive. Set Watch media volume to **100%** in Control Center and verify the on-screen value when the run begins. The app records the value but does not block capture because watchOS can expose a stale `outputVolume` reading. Keep **Outward hand**, dorsal, left wrist/crown right, strap tension, posture, and physical setup fixed. Photograph the setup.

Run the full amplitude sequence for **Reference 18-21** first, then repeat it for **Wide 12-20.5**: `0.18`, `0.30`, `0.45`, `0.60`, and `0.80`. This is ten separate runs total. Treat the two bands as separate sweeps because their speaker efficiency and distortion curves may differ.

For every amplitude and both bands, keep the forearm and Watch fixed. The Watch displays large **STRAIGHT** and **BEND IN/BACK** cues for the nominal cadence. Those cues are convenient guidance, not ground truth: do not analyze their fixed windows when the movements did not follow them.

For camera-derived timing, install a Watch build that exports `playback_clock_anchor`, then start a continuous camera session before running the acoustic gate:

```sh
.venv/bin/python analysis/capture_hand_ground_truth.py \
  --continuous --fps 60 --wrist left --condition on-wrist
```

Start each acoustic run with the open hand straight and fully visible. Move between straight and the approximately 90-degree displaced position at a comfortable pace, holding each state for roughly one second. Make at least two holds of each state; exact one-second boundaries are unnecessary. Quit the camera with `q`, export the Watch result, and run:

```sh
.venv/bin/python analysis/analyze_audio_camera_profiles.py \
  --name RUN_NAME \
  --metadata path/to/audio_gate_METADATA.json \
  --input path/to/audio_gate_INPUT.wav \
  --reference path/to/audio_gate_REFERENCE.wav \
  --camera-jsonl captures/session_TIMESTAMP/camera.jsonl
```

The analyzer maps Watch playback time to the camera's Unix timeline, optionally refines the offset from visible/acoustic transitions, clusters the two observed hand orientations, rejects transition frames, and tests only the camera-labeled held profiles.

```sh
.venv/bin/python analysis/analyze_audio_amplitude_sweep.py \
  --metadata path/to/a018_metadata.json path/to/a030_metadata.json \
             path/to/a045_metadata.json path/to/a060_metadata.json \
             path/to/a080_metadata.json \
  --output analysis/results/audio_amplitude_sweep.csv \
  --plot analysis/results/audio_amplitude_sweep.png
```

The sweep reports direct-path SNR, absolute and relative out-of-band energy, direct-peak width, jitter, receive clipping, raw input peak, and motion gain. Choose the amplitude where SNR is highest before clipping, out-of-band growth, or peak broadening. Do not choose `0.80` merely because it is loudest.

The **Sounds & Haptics** slider controls alerts, not media. To verify the media-volume control, use the Watch Control Center's Volume control. Record two otherwise identical, motionless runs at the same chirp amplitude and band, one at a low media setting and one at maximum, then compare the received ultrasonic band:

```sh
.venv/bin/python analysis/compare_audio_volume.py \
  --low path/to/low_volume_metadata.json \
  --high path/to/high_volume_metadata.json
```

`AVAudioSession.outputVolume` is retained as metadata but may be stale on the Watch. A measured in-band increase is the verification criterion.

#### Measurement versus default audio-session output

Use the dedicated **Output A/B** stage to test whether Watch `.measurement` mode reduces playback level enough to hurt active sensing. This is a paired test; do not move either device between runs.

1. Set Watch media volume to 100%. Place the Watch face-up and stationary with its speaker edge unobstructed. Point the iPhone's bottom microphone directly at the speaker openings, in roughly the same plane as the Watch case, and measure exactly 10 cm from speaker to microphone. Use a ruler or stand and keep both devices fixed.
2. On the iPhone app, select **Measurement** and tap **Record iPhone mic**. Wait at least one second.
3. On the Watch, open **Audio gate**, select **Output A/B**, **Measurement**, Reference band, and amplitude `0.45`. Run the 10-second probe and export its result. Wait at least one second, then stop the iPhone recording.
4. Without moving either device, repeat with **Default** selected in both apps. Keep band, amplitude, and media volume unchanged.
5. Share the two `external_10cm_*.wav` files and both Watch exports to the Mac. Analyze them with:

```sh
.venv/bin/python analysis/compare_audio_session_modes.py \
  --measurement-external path/to/external_10cm_measurement.wav \
  --default-external path/to/external_10cm_default.wav \
  --measurement-metadata path/to/audio_gate_output_level_measurement_metadata.json \
  --default-metadata path/to/audio_gate_output_level_default_metadata.json
```

The external iPhone result isolates the relative airborne playback change. The Watch loopback result includes both playback and mode-dependent microphone processing. Prefer `.default` for active sensing only if it materially increases external 18-21 kHz level and does not introduce clipping or destroy usable band SNR. The report intentionally uses dBFS and leaves absolute dBA unresolved.

At the chosen clean amplitude, repeat the gross-target run once dorsally and once volarly, then analyze both with `analyze_audio_pose_profiles.py --protocol gross`. This asks whether any large hand-dependent reflection is observable; it is not a finger-recognition trial.

- Gross target separates: the hand is acoustically observable; collect longer pose data using both original and differential channels.
- Gross target remains at chance with a stable direct peak: the end-to-end Watch speaker/air/hand/microphone path has no demonstrated hand echo. An external calibrated source is then needed to attribute the limit to transmit versus receive hardware.

An iPhone recording alone cannot provide an absolute ultrasonic SPL benchmark because its near-Nyquist microphone response is uncalibrated. Only report absolute dB at 10 cm when a known-SPL reference or calibrated measurement microphone is available.

### 4. Passive bio-acoustic events

This block remains open regardless of the active alias result because taps, snaps, and scratches couple mechanically through the hand and wrist without using the Watch speaker. In Setup select Purpose **Passive events**. Record five separate eight-second trials of each class:

- Index-thumb taps
- Middle-thumb taps
- Ring-thumb taps
- Pinky-thumb taps
- Finger snaps
- Scratching the same textured surface
- Rapid finger flexion/extension

Repeat only the selected event during a trial, keep the wrist/forearm still, use the same tempo and surface, and provide no speaker or haptic excitation. Export after all 35 trials.

```sh
.venv/bin/python analysis/analyze_passive_bioacoustics.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --output captures/passive_bioacoustic_features.csv \
  --plot captures/passive_bioacoustic_spectrograms.png
```

This reports leave-one-trial-out class accuracy/F1 and spectral feature importance, and saves representative spectrograms rather than relying on waveform inspection.

### 5. Vibrometry and strap tension: only if acoustics fail

Do not run this block when either acoustic orientation succeeds. Active vibration grip sensing is already claimed by Funato and Takemura (UIST 2017 adjunct), and the stock Watch measurement is structurally confounded: strap compliance is part of the measured spring, while one accelerometer provides only a lumped response rather than propagation-based stiffness.

If both acoustic orientations fail, use this only to quantify the strap confound. Mark the Watch position and loose/medium/tight strap positions physically. Keep the Watch on the wrist throughout the block and keep the hand completely relaxed.

1. Select Purpose **Strap sweep** and the desired strap condition.
2. Record, wait for raw batches, press **Run strap sweep**, wait for completion, then Stop.
3. Collect two complete sweeps each for loose, medium, and tight. Do not remove and re-don the Watch mid-block.
4. Export after all six sweeps.

```sh
.venv/bin/python analysis/analyze_strap_probe.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --output captures/strap_probe.csv
```

This is an uncalibrated single-location chassis/tissue response, not stiffness in physical units. If strap effects rival contraction effects, the method is not viable across sessions. A two-sensor propagation measurement would be required for shear-wave stiffness.

### Gate 1 decisions

- Outward succeeds: continue with WatchHand-style continuous pose.
- Inward succeeds: continue with EchoForce-style continuous grip force and acquire a dynamometer before model data collection.
- Both succeed: preserve both paths; their geometries and target quantities are complementary.
- Both fail: first check whether moving reflections survive AEC-like direct-path decay. If they do not, record the stock-hardware feasibility negative and prioritize aliasing/passive bio-acoustics.

## Phase 2: Passive MMG and Steady-State Vibrometry

The measured capability on this Apple Watch SE (2nd generation), watchOS 26.6, is approximately 797.6 Hz raw accelerometer and 199.2 Hz fused device motion, delivered in roughly one-second batches. Treat SE2 support as a methods clarification of ambiguous public documentation, not as a discovery or novelty claim.

The revised priority is passive mechanomyography (MMG). The Click impulse force experiment produced `p = 0.229`; do not use impulse ring-down as the force method at the Watch's 800 Hz ceiling.

### Passive MMG protocol

#### Subjective pilot without a dynamometer

Use this only as a qualitative gate. It tests whether relaxed, regular, and firm isometric effort produces repeatable MMG differences; it does not calibrate force or support force-regression claims.

1. Select Purpose **Passive MMG**, Protocol **Subjective pilot**, and keep Strap unchanged.
2. Hold the same rigid cylinder or bottle in the same hand posture for every trial. Keep the forearm rigidly supported and the wrist neutral.
3. Select **Relaxed**, **Regular**, or **Firm**. Change contraction effort, not hand posture.
4. Establish the condition, Record an 8-second steady hold, then Stop. Rest at least 15 seconds.
5. Collect at least six randomized trials per condition. Ten per condition is preferable after a successful shakedown.

Export the Watch files and run without a trial plan:

```sh
.venv/bin/python analysis/analyze_passive_mmg.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --output captures/mmg_subjective_features.csv
```

The report includes ordinal RMS/MPF trends and leave-one-trial-out three-class accuracy, macro F1, and confusion matrices. Treat separation as pilot evidence only because subjective effort is not a measured force label.

#### Measured MVC protocol

A hand dynamometer is required for the quantitative experiment. Measure MVC at the beginning, then generate a seeded randomized protocol:

```sh
.venv/bin/python analysis/create_mmg_protocol.py \
  --mvc-start-kg 42.5 \
  --repetitions 10 \
  --seed 42 \
  --strap medium \
  --output captures/mmg_protocol.csv
```

This creates 50 randomized trials at rest, 20, 40, 60, and 75% MVC. Do not add 80-100% levels; MMG RMS is expected to plateau above roughly 75% MVC.

On the Watch:

1. Select Purpose **Passive MMG** and Protocol **Measured MVC**. Capture automatically switches to the 800 Hz raw-accelerometer path.
2. Select the protocol row's force target and the unchanged strap-tension condition.
3. Rigidly support the forearm and hold a constant neutral wrist posture.
4. Reach the target on the dynamometer before Record, record an 8-second steady hold, then Stop.
5. Enter the Watch trial number and measured dynamometer value into `trial` and `actual_force_kg` in the protocol CSV.
6. Rest at least 20 seconds. Continue in the generated order.

Measure MVC again at the end. Reject the session if MVC fell by more than 15%. Export the three Watch files and run:

```sh
.venv/bin/python analysis/analyze_passive_mmg.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --plan captures/mmg_protocol.csv \
  --mvc-start-kg 42.5 \
  --mvc-end-kg 40.0 \
  --output captures/mmg_features.csv
```

The analyzer trims trial edges, separates 0.2-5 Hz motion, extracts 5-100 Hz RMS and mean power frequency, rejects excessive motion, fits leave-one-trial-out Ridge force regression, and repeats the analysis after downsampling to 200 and 100 Hz. The common 5-45 Hz band quantifies what the higher rates add without changing the compared bandwidth.

### Speaker-to-chassis gate

This is playback-only and does not use the microphone or depend on acoustic echo cancellation.

1. Select Purpose **Speaker gate**; the app automatically uses the 800 Hz accelerometer.
2. Record, wait for capture to begin, then press **Run Speaker Tones**.
3. The Watch plays 20, 50, 100, 200, and 300 Hz for two seconds each at fixed amplitude and records timestamped start/end markers.
4. Wait for **Speaker gate complete**, Stop, export, and run:

```sh
.venv/bin/python analysis/analyze_speaker_probe.py \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl
```

The analyzer performs I/Q lock-in detection at each commanded frequency and compares it with nearby off-frequency noise. Only proceed to a 10-300 Hz stepped-sine force experiment when the speaker gate repeats at useful SNR. If it fails, repeated Taptic excitation remains the coarse fallback.

## One-Time Setup

```sh
cd /Users/laurazhang/code/watch-gestures
python3 -m venv .venv
. .venv/bin/activate
pip install -r analysis/requirements.txt
open WatchGesturesNative/WatchGesturesNative.xcodeproj
```

Run the iPhone target on the paired phone. Then select the **WatchGesturesNative Watch App** scheme, choose the physical Watch, and Run. Grant Health, Motion, and Microphone access.

Apple Watch SE requires a 2.4 GHz or dual-band LAN for reliable Xcode installation. The Mac, paired iPhone, and Watch need to be on the same non-captive network; a phone hotspot may isolate clients.

## Part 0: Synchronized Baseline

Position the Mac camera facing the palm. Keep all landmarks visible and do not use markers. Start one continuous camera session, filling in the mount metadata:

```sh
.venv/bin/python analysis/capture_hand_ground_truth.py \
  --continuous --fps 60 \
  --wrist left \
  --strap "snug sport band" \
  --condition on-wrist \
  --mount-notes "watch one finger above wrist bone"
```

The camera creates `captures/session_TIMESTAMP/` containing:

- `camera.mp4`
- `camera.jsonl`, with both Mac clocks and absolute landmarks
- `landmarks_wrist_relative.csv`, with 20 x 3 wrist-relative coordinates
- `device_metadata.json`

On the Watch select **Baseline 100**. Use this order:

1. Enable **Sync calibration**, Record, make three sharp taps that visibly move the hand, then Stop.
2. Set Purpose to **Static pose**. Record five 20-second relaxed trials labeled baseline.
3. Still on Static pose, record five 20-second index-flexed trials labeled index. Begin each recording after the pose is already held and keep wrist orientation fixed.
4. Set Purpose to **Transitions** and label index. Record five 20-second trials repeatedly alternating between the same relaxed and index-flexed poses.
5. Enable Sync calibration again and repeat three sharp visible taps.
6. Press `q` in the camera window.
7. Press **Export Data** on the Watch. Open the iPhone receiver and share all three watch files to the Mac.

Put the exports into the camera session and calculate clock offset, drift, and corrected impulse residual:

```sh
.venv/bin/python analysis/assemble_session.py \
  --session captures/session_TIMESTAMP \
  --device-motion path/to/watch_gesture_trials.csv \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl
```

The resulting session directory adds `watch_device_motion.csv`, `watch_sensor_events.csv`, `watch_trial_manifest.jsonl`, and `sync.json`. A corrected impulse should land within about one camera frame, normally 33 ms at 30 fps.

Run the observability baseline:

```sh
.venv/bin/python analysis/analyze_imu_observability.py \
  --csv captures/session_TIMESTAMP/watch_device_motion.csv \
  --manifest captures/session_TIMESTAMP/watch_trial_manifest.jsonl
```

Static-pose accuracy near chance with much stronger transition RMS/peaks supports the expected observability limitation. A repeatable static difference is also a valid result and should be investigated as watch/tendon repositioning rather than assumed away.

## Probe A: High-Rate Motion

Run two short recordings without the camera:

1. Select **Batched 200**, baseline, Record for 10 seconds, then Stop.
2. Select **Raw accel probe**, Record for 10 seconds, then Stop.
3. Export Data and share the three watch files.

Report support flags, runtime errors, effective rates, batch sizes, and delivery cadence:

```sh
.venv/bin/python analysis/report_capability_probes.py \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --sensor-events path/to/watch_sensor_events.csv \
  --device-motion path/to/watch_gesture_trials.csv
```

The raw-accelerometer gate passes only when fetching succeeds and the measured rate is approximately 800 Hz. A `true` support flag followed by `CMErrorDomain 109` is a failure. Batched delivery remains offline-only even when it passes.

## Probe C: Taptic Engine

Prefer **Raw accel probe** so the haptic ring-down is sampled near 800 Hz:

1. Select a haptic type.
2. Record.
3. Press **Haptic Sweep**. It emits three pulses at each 1000, 500, 250, and 125 ms interval with timestamped markers.
4. Stop after the sweep finishes.
5. Repeat for the haptic types of interest, then export and run `report_capability_probes.py`.

The report compares peak and RMS acceleration by type and repeat interval. The most broadband, repeatable type becomes the active vibrometric probe signal.

## Probe B: Full-Duplex Audio

Open **Audio Gate** on the Watch. Run **1-3 kHz** first, then test and export both **Outward hand** and **Inward forearm**. The outward test uses `18-21 kHz`; the inward test uses `20-29 kHz` on a sufficiently fast route or shifts to `18-23 kHz` at approximately 48 kHz. The complete protocol and decision tree are in **Next Session: Gate 1 and Cheap Probes** above.

watchOS does not expose `setPreferredSampleRate`; the app attempts `.playAndRecord` with `.measurement` and records the actual input/output route rates. Runtime rejection is a gate result.

Analyze each exported pair:

```sh
.venv/bin/python analysis/analyze_audio_probe.py \
  --metadata path/to/audio_gate_STAGE_metadata.json \
  --input path/to/audio_probe_BAND_input.wav \
  --reference path/to/audio_probe_BAND_reference.wav
```

No recoverable loopback fails the gate. A strong response that decays by roughly 10 dB or more indicates AEC-like convergence and puts the acoustic path at risk. Persistent audible loopback clears plumbing only; an active differential response in at least one sensing orientation is required to keep pose or force work alive.

## Continuous MediaPipe IMU Test

This replaces manual Watch trial repetition with one continuous Watch recording and large randomized prompts on the Mac. MediaPipe supplies trial boundaries, finger-command compliance, and camera pose diagnostics. The classifier remains Watch-only: camera landmarks are never model features.

Support the forearm on a table, let the hand extend past the edge, and face the Mac camera toward the palm. Keep the whole hand visible. Start with a two-round, approximately 39-second smoke test:

```sh
.venv/bin/python analysis/capture_mediapipe_imu_protocol.py \
  --rounds 2 --fullscreen \
  --wrist left \
  --strap "one peg tighter"
```

The camera is already recording while the window says **READY**. On the Watch use **Baseline 100** and this order:

1. Enable **Sync trial**, Record, make three sharp visible wrist movements, and Stop.
2. Disable **Sync trial**, choose Purpose **Transitions**, set Capture to **IMU + MMG**, leave any finger label selected, and press Record once. This is the one long synchronized 100 Hz fused-motion plus 800 Hz raw-acceleration trial.
3. Press Space on the Mac and follow the `RELAX` / `FLEX` prompts. Space pauses or resumes without losing the session.
4. When the Mac says **PROTOCOL COMPLETE**, wait two seconds for the final raw batch, then stop the long Watch trial.
5. Enable **Sync trial** again, Record three sharp visible movements, and Stop.
6. Press `q` on the Mac, then export the Watch batch once.

The full balanced run is 25 randomized rounds, 150 automatically segmented trials, and about 8 minutes 48 seconds including breaks:

```sh
.venv/bin/python analysis/capture_mediapipe_imu_protocol.py \
  --rounds 25 --fullscreen \
  --wrist left \
  --strap "one peg tighter"
```

Assemble, segment, and evaluate the export:

```sh
.venv/bin/python analysis/assemble_session.py \
  --session captures/imu_mediapipe_TIMESTAMP \
  --device-motion path/to/watch_gesture_trials.csv \
  --sensor-events path/to/watch_sensor_events.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl

.venv/bin/python analysis/segment_mediapipe_imu.py \
  --watch-csv captures/imu_mediapipe_TIMESTAMP/watch_device_motion.csv \
  --manifest captures/imu_mediapipe_TIMESTAMP/watch_trial_manifest.jsonl \
  --camera-jsonl captures/imu_mediapipe_TIMESTAMP/camera.jsonl \
  --sync captures/imu_mediapipe_TIMESTAMP/sync.json \
  --sensor-events captures/imu_mediapipe_TIMESTAMP/watch_sensor_events.csv \
  --mmg-output captures/imu_mediapipe_TIMESTAMP/mmg_virtual_trials.csv \
  --output-csv captures/imu_mediapipe_TIMESTAMP/imu_virtual_trials.csv \
  --quality-csv captures/imu_mediapipe_TIMESTAMP/imu_trial_quality.csv

.venv/bin/python analysis/analyze_mediapipe_imu.py \
  --csv captures/imu_mediapipe_TIMESTAMP/imu_virtual_trials.csv \
  --quality captures/imu_mediapipe_TIMESTAMP/imu_trial_quality.csv \
  --mmg-csv captures/imu_mediapipe_TIMESTAMP/mmg_virtual_trials.csv \
  --output-dir captures/imu_mediapipe_TIMESTAMP/imu_results
```

The segmenter keeps the settled tail of each relaxed and flexed interval, checks the commanded finger with MediaPipe, and records palm-normal, hand-direction, and wrist-displacement changes. Evaluation leaves out one complete randomized round at a time. It compares the fixed contract features, orientation-aware Watch-only features, and held-window raw-accelerometer RMS/MPF in both 5-45 Hz and 5-100 Hz bands. It also reports camera-stable versus camera-unstable accuracy and a within-round shuffled-label null.

## Existing Discrete-Gesture Analysis

The original leave-one-trial-out RandomForest remains available:

```sh
.venv/bin/python analysis/analyze_watch_gestures.py \
  --csv path/to/watch_gesture_trials.csv \
  --manifest path/to/watch_gesture_trial_manifest.jsonl \
  --plot analysis/real_dgrav.svg
```

Camera landmarks are ground truth only and are never classifier inputs. All studies remain single-user, offline feasibility tests until a sensing path passes its gate.
