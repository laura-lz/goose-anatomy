# Full range-by-time per-finger classification

Each sample is one IMU-phase-aligned cadence cycle rendered as 43 direct-path-relative range bins by 96 time frames. Magnitude is direct-path-normalized and session-baseline-subtracted; this suppresses static recording identity. Cross-validation leaves out one contiguous sixth of time from every finger capture.

| Representation | Cycles | Accuracy | Macro F1 | Thumb F1 | Index F1 | Pinky F1 | Chance p |
|---|---:|---:|---:|---:|---:|---:|---:|
| magnitude+differential | 267 | 0.674 | 0.674 | 0.722 | 0.610 | 0.689 | 6.68e-30 |
| phase-level | 267 | 0.899 | 0.898 | 0.881 | 0.931 | 0.881 | 4.46e-83 |
| phase-differential | 267 | 0.764 | 0.760 | 0.691 | 0.733 | 0.857 | 5.76e-47 |
| fused | 267 | 0.906 | 0.906 | 0.894 | 0.931 | 0.891 | 1.34e-85 |
| fused-dynamics | 267 | 0.779 | 0.775 | 0.700 | 0.789 | 0.836 | 2.79e-50 |
| fused-dynamics-far | 267 | 0.674 | 0.674 | 0.683 | 0.649 | 0.692 | 6.68e-30 |

Best sensitivity result: **fused at 90.6% accuracy**.
Phase-differential and fused-dynamics remove persistent phase level and classify from inter-frame motion. The far variant additionally masks bins 14-23, forcing the model to use returns at bins 24-56 (approximately 8.6-20.0 cm of lag distance).

Top range bins: 18 (20.3%), 26 (8.2%), 27 (6.4%), 16 (6.3%), 17 (6.3%), 29 (5.8%), 28 (5.6%), 15 (5.5%).
Top cycle phases: 0.698 (1.8%), 0.771 (1.7%), 0.260 (1.6%), 0.781 (1.5%), 0.823 (1.5%), 0.760 (1.5%), 0.083 (1.4%), 0.625 (1.4%).

## Interpretation limit

This is a representation sensitivity test, not an independent finger-identity validation. There is only one acoustic recording per finger, so finger label and recording session remain coupled even after session centering. The cycles are also temporally autocorrelated, so the binomial chance p-values are descriptive rather than valid independent-trial inference. A convincing identity result requires new interleaved labeled trials or repeated captures per finger and leave-one-recording-out validation.
