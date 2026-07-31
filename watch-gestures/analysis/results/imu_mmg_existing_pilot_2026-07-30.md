# Existing-pilot held-band ablation - 2026-07-30

## Purpose

This exploratory ablation asks whether 5-45 Hz raw-accelerometer features from the
settled end of each manually timed finger trial improve the corrected IMU pilot.
Trial 43 is relabeled from baseline to thumb. Evaluation leaves out one complete
six-trial round at a time.

The 100 Hz `accelerometer` stream is split into the first 25% (relaxed), middle
third (movement/settling), and last 25% (held). A fourth-order zero-phase 5-45 Hz
bandpass is applied. RMS per axis, vector RMS, MPF, held/relaxed log-RMS ratio,
and MPF change form the settled-window feature set.

## Results

| Feature set | Accuracy |
| --- | ---: |
| Contract IMU features | 0.683 |
| Held 5-45 Hz only | 0.433 |
| Contract plus held 5-45 Hz | 0.683 |
| Contract plus middle-window 5-45 Hz | 0.750 |

The held-window channel did not improve accuracy in this dataset. The middle-window
gain is exploratory and cannot be called MMG because gross finger/wrist motion
occupies the same band and is much larger. It motivates retaining transition-band
features, not claiming held-pose muscle discrimination.

## Interpretation

The proposed 800 Hz replication remains useful because it records unfused raw
acceleration simultaneously with fused orientation and gives MediaPipe-defined
settled windows. However, the prior passive-MMG blocks found 97.6% of native
5-100 Hz RMS below 45 Hz and no native-rate advantage over downsampled 100 or
200 Hz. The replication therefore tests raw-channel quality and held-pose content;
it should not presume that sample rate alone will raise accuracy.
