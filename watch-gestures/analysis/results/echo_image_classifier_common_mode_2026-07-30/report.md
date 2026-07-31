# Full range-by-time per-finger classification

Each sample is one IMU-phase-aligned cadence cycle rendered as 43 direct-path-relative range bins by 96 time frames. Magnitude is direct-path-normalized, three-frame median-filtered, and session-baseline-subtracted. The per-frame mean across range bins is also removed from magnitude and direct-referenced phase. Cross-validation leaves out one contiguous sixth of time from every finger capture.

| Representation | Cycles | Accuracy | Shuffled-label accuracy | Macro F1 | Thumb F1 | Index F1 | Pinky F1 | Chance p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| magnitude+differential | 267 | 0.659 | 0.285 | 0.658 | 0.720 | 0.611 | 0.642 | 1.73e-27 |
| phase-level | 267 | 0.734 | 0.303 | 0.736 | 0.849 | 0.695 | 0.663 | 9.26e-41 |
| phase-differential | 267 | 0.704 | 0.322 | 0.701 | 0.633 | 0.705 | 0.765 | 4.4e-35 |
| fused | 267 | 0.723 | 0.243 | 0.723 | 0.814 | 0.678 | 0.678 | 1.43e-38 |
| fused-dynamics | 267 | 0.727 | 0.296 | 0.724 | 0.679 | 0.723 | 0.772 | 2.72e-39 |
| fused-dynamics-far | 267 | 0.625 | 0.303 | 0.625 | 0.613 | 0.598 | 0.663 | 1.78e-22 |

Best sensitivity result: **phase-level at 73.4% accuracy**.
Phase-differential and fused-dynamics remove persistent phase level and classify from inter-frame motion. The far variant additionally masks bins 14-23, forcing the model to use returns at bins 24-56 (approximately 8.6-20.0 cm of lag distance).
Shuffled-label accuracy uses the identical model and folds after labels are independently permuted within each contiguous time group. It detects direct leakage or an implementation that can fit arbitrary labels, but it cannot by itself remove the one-recording-per-finger confound.

Top range bins: 48 (9.5%), 19 (8.8%), 50 (8.0%), 18 (7.0%), 21 (6.9%), 26 (4.6%), 17 (4.3%), 46 (4.2%).
Top cycle phases: 0.917 (1.5%), 0.656 (1.4%), 0.281 (1.4%), 0.479 (1.4%), 0.250 (1.4%), 0.417 (1.3%), 0.844 (1.3%), 0.833 (1.3%).

## Interpretation limit

This is a representation sensitivity test, not an independent finger-identity validation. There is only one acoustic recording per finger, so finger label and recording session remain coupled even after session centering. The cycles are also temporally autocorrelated, so the binomial chance p-values are descriptive rather than valid independent-trial inference. A convincing identity result requires new interleaved labeled trials or repeated captures per finger and leave-one-recording-out validation.
