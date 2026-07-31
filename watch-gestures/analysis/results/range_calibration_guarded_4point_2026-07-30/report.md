# Known-reflector range calibration

**FAIL: RANGE AXIS NOT VALIDATED**

Measured distances: 10 cm, 20 cm, 30 cm. Missing from the planned sweep: 5 cm, 15 cm.

Per-frame mean across bins 3-119 was removed before profile comparison.

| Distance | Nominal monostatic bin | Bistatic direct-relative bin | Global peak | Value at corrected bin | Corrected-bin specificity | Raw direct bin (signed) | Direct drift |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 cm | 28.0 | 22.9 | 50 | 0.57 dB | +4.76 dB | 1176 (-24) | +9.08 bins |
| 20 cm | 56.0 | 50.7 | 50 | 17.14 dB | -0.62 dB | 1182 (-18) | +0.20 bins |
| 30 cm | 84.0 | 78.6 | 52 | 14.95 dB | +2.09 dB | 1180 (-20) | +0.18 bins |

Measured slope: 10.00 bins/m; expected slope: 279.88 bins/m; ratio: 0.036.
Affine intercept: +48.67 bins; R2: 0.750; Spearman: 0.866; maximum fit residual: 0.67 bins.
Maximum absolute direct-path drift: 9.08 bins; effective range resolution: 32.00 bins.

The direct-path peak is reported in the original circular-correlation index and is moved to bin 0 before reflector analysis. Reflector bins are therefore direct-path-relative.

The nominal monostatic prediction is distance / 3.57 mm. The corrected prediction uses a 4.0 cm speaker/microphone separation and subtracts the direct path: (sqrt((2d)^2 + s^2) - s) / (c / fs).

Lag-bin spacing is 3.57 mm. The effective compressed-pulse half-width used by this capture is 32.0 bins (114.3 mm); adjacent bins are oversampled and should not be interpreted as independently resolved reflectors.

## Pairwise board-profile alignment

| Distances | Zero-lag correlation | Full-profile shift | Baseline-subtracted shift | Expected shift |
|---:|---:|---:|---:|---:|
| 10 vs 20 cm | 0.808 | +12 bins | +0 bins | +28.0 bins |
| 10 vs 30 cm | 0.572 | +31 bins | +0 bins | +56.0 bins |
| 20 vs 30 cm | 0.745 | +0 bins | +0 bins | +28.0 bins |

Best measured shift is reported in the outward-positive convention. A nonzero translation near the expected shift supports a range-resolved return; repeated zero shifts argue for a fixed system profile. The distances are nominal, so the largest separations are the most useful comparisons.
