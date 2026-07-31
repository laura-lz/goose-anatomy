# Echo-profile rendering and phase audit

## Pipeline status

The existing pipeline discards quadrature phase. `circular_profile()` uses a real `irfft` correlation; downstream alignment and features repeatedly apply `abs()`. The on-watch `AcousticGateProcessor` likewise computes a real vDSP correlation. The raw input/reference WAV files are therefore required to reconstruct phase.

This renderer constructs the analytic signal of the real matched-filter output. Its magnitude is the correlation envelope and its angle is the recovered quadrature phase. Phase is referenced to the direct-path bin frame by frame, then unwrapped independently per range bin over time.

Caution: this is a phase-recovery feasibility analysis, not calibrated displacement. A chirp spans frequency, the output route converts 48 kHz source audio to 44.1 kHz, and low-SNR bins have arbitrary phase. Smooth phase confined to coherent, hand-range bins is meaningful; large unstructured wraps are not.

## Captures

| Condition | FPS | Raw direct bin | Aligned direct bin | Lag-bin spacing | Range resolution | Direct SNR | Peak drift | Median hand-bin phase coherence | Marker source |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| still_start | 80.00 | 583 | 0 | 3.57 mm | 57.17 mm | 17.04 dB | +2.49 bins | 0.799 | No commanded cadence |
| all | 80.00 | 580 | 0 | 3.57 mm | 57.17 mm | 16.89 dB | -1.59 bins | 0.568 | IMU-derived cadence phase (dominant rotation axis) |
| thumb | 80.00 | 581 | 0 | 3.57 mm | 57.17 mm | 17.09 dB | +0.75 bins | 0.738 | IMU-derived cadence phase (dominant rotation axis) |
| index | 80.00 | 580 | 0 | 3.57 mm | 57.17 mm | 17.19 dB | +0.38 bins | 0.790 | IMU-derived cadence phase (dominant rotation axis) |
| pinky | 80.00 | 579 | 0 | 3.57 mm | 57.17 mm | 17.01 dB | -0.49 bins | 0.700 | IMU-derived cadence phase (dominant rotation axis) |
| still_end | 80.00 | 580 | 0 | 3.57 mm | 57.17 mm | 16.83 dB | +0.03 bins | 0.864 | No commanded cadence |

## Rendering

Magnitude limits: `{"baseline_subtracted_db": [-129.8221893310547, -55.63578796386719], "common_mode": {"baseline_db": 15.913739204406738, "differential_db": 5.035714626312256, "full_db": 28.48952865600586, "hand_db": 18.591472625732422}, "differential_db": [-153.98458862304688, -65.15345764160156], "raw_db": [-132.12106323242188, -52.121063232421875]}`.
Phase limits: `{"phase_limit_rad": 58.64401626586914}`.
Each view uses one fixed color range across every capture in that view. Raw full-range and raw hand-crop views deliberately share the same limits. Direct path is bin 0 after fractional envelope alignment; expected hand returns are bins 14-56.
The common-mode views first apply a three-frame temporal median, then subtract each frame's mean across the displayed range bins. The final column additionally subtracts the session mean per bin.

Cadence markers are inferred from the synchronized IMU's dominant rotation axis because the external visual metronome did not save beat timestamps. They identify acoustic/IMU phase consistency but are not independently recorded pose labels.

## Verdict

Coherent, time-varying structure is visible beyond the direct path in the expected hand-bin region and survives per-frame range common-mode subtraction. Moving-minus-still variance is range-dependent rather than flat. The channel is therefore not a flat-noise or purely common-mode negative. The present images still do not establish stable finger identity: substantial session drift and phase steps occur in still captures, and each finger label belongs to only one recording.
