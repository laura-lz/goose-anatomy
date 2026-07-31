# Finger-cadence acoustic gate, 2026-07-30

## Protocol

- Apple Watch SE (2nd generation), left wrist, crown right, dorsal mount.
- Reference 18-21 kHz band, digital chirp amplitude 0.45, media volume 1.0.
- Separate 45-second still, 0.7 Hz, 1.0 Hz, and 1.3 Hz captures.
- Forearm supported with the hand extending past the table edge.
- One complete open-close-open cycle per commanded period.

## Results

| Cadence | Echo top-5 SNR | Still SNR | Echo excess | Echo peak | Rotation SNR | Rotation excess | Direct-path SNR | Near-case SNR |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.7 Hz | 15.01 dB | 2.98 dB | +12.04 dB | 0.692 Hz | 20.70 dB | +17.30 dB | 14.52 dB | 16.10 dB |
| 1.0 Hz | 16.46 dB | 8.20 dB | +8.27 dB | 1.000 Hz | 19.04 dB | +15.69 dB | 19.99 dB | 17.63 dB |
| 1.3 Hz | 12.64 dB | 4.96 dB | +7.68 dB | 1.308 Hz | 19.11 dB | +14.30 dB | 13.93 dB | 15.49 dB |

All three acoustic responses exceed the preregistered 6 dB absolute and 3 dB still-control thresholds in at least 26 of the 43 hand-distance bins. Input/output rates were 48/44.1 kHz, median direct-path SNR was 18.78-19.56 dB, and offline local direct-path jitter was 1.35-2.38 bins.

The standard device-motion stream used nominal 100 Hz timestamps but retained 81.6-86.4% of samples because the polling capture missed updates. Analysis therefore interpolated the timestamped samples to their 99.7 Hz nominal grid before spectral estimation. Rotation exceeds the still control by 14.3-17.3 dB at every commanded cadence.

## Verdict

**Cadence modulation detected, but Watch motion is a confound.**

The test establishes that finger flexion periodically changes both acoustic and inertial Watch measurements. It does not isolate an airborne hand echo: cadence energy is strong in the direct speaker-to-microphone path and near-case bins as well as the nominal 5-20 cm hand-distance bins, while the gyroscope tracks all three commands even more strongly. A frequency-only analysis cannot separate tendon-driven case displacement from airborne reflection when both share the same command.

The cheapest causal discriminator is a matched 1.0 Hz A/B test with a fixed acoustic barrier between Watch and hand that touches neither. Persistence behind the barrier favors Watch/case motion; substantial attenuation specifically in hand-distance bins supports airborne reflection. A complementary external-hand run can test airborne sensitivity while keeping the watch-wearing hand and Watch stationary.

## Artifacts

- `analysis/results/cadence_gate_2026-07-30.csv`
- `analysis/results/cadence_gate_2026-07-30.png`
