# Bounded per-finger acoustic feasibility report

**Verdict: ONLY GLOBAL OR NON-REPRODUCIBLE MODULATION - POSE OUT**

Split-half finger-pattern matches: 3/6 (pass threshold 5/6).
Supporting six-segment leave-one-out matches: 8/18 (one-sided chance p = 0.223). This does not alter the predeclared split-half verdict.

| Block | Direct SNR | Peak drift | Raw top-5 | After attitude regression | Bins >= 6 dB |
|---|---:|---:|---:|---:|---:|
| still_start | 19.39 dB | +1.01 bins | 2.65 dB | 2.68 dB | 0 |
| all | 17.77 dB | -1.98 bins | 19.44 dB | 18.51 dB | 35 |
| thumb | 16.83 dB | +1.32 bins | 23.73 dB | 20.05 dB | 39 |
| index | 17.32 dB | +1.22 bins | 18.27 dB | 18.85 dB | 32 |
| pinky | 16.43 dB | -1.24 bins | 32.27 dB | 33.68 dB | 41 |
| still_end | 14.18 dB | -0.09 bins | 2.82 dB | 2.88 dB | 0 |

Segment confusion (rows are true labels): `{"index": {"index": 1, "pinky": 3, "thumb": 2}, "pinky": {"index": 1, "pinky": 5, "thumb": 0}, "thumb": {"index": 2, "pinky": 2, "thumb": 2}}`

The decision uses fractional sliding direct-path alignment, a three-frame temporal median filter, direct-path magnitude normalization, and linear removal of synchronized gravity-referenced attitude. Full unaligned matched-filter profiles are retained in the profiles directory; raw WAV and reference files remain the source of truth.

Attitude regression is a sensitivity analysis, not causal proof: when finger motion and Watch rotation are tightly collinear, regression can remove either mechanism. The split-half test asks whether each finger's residual range-bin pattern reproduces better than the other fingers' patterns.
