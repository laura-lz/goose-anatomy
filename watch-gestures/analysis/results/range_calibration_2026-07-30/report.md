# Known-reflector range calibration

**FAIL: RANGE AXIS NOT VALIDATED**

Measured distances: 5 cm, 10 cm, 15 cm, 30 cm. Missing from the planned sweep: 20 cm.

Per-frame mean across bins 3-119 was removed before profile comparison.

| Distance | Naive predicted bin | Measured global peak | Peak excess | Raw direct bin (signed) | Direct drift |
|---:|---:|---:|---:|---:|---:|
| 5 cm | 14.0 | 108 | 6.17 dB | 586 (-14) | +22.32 bins |
| 10 cm | 28.0 | 108 | 5.32 dB | 595 (-5) | -1.26 bins |
| 15 cm | 42.0 | 43 | 6.81 dB | 1 (+1) | -0.72 bins |
| 30 cm | 84.0 | 64 | 5.47 dB | 598 (-2) | +0.48 bins |

Measured slope: -188.57 bins/m; expected slope: 279.88 bins/m; ratio: -0.674.
Affine intercept: +109.04 bins; R2: 0.390; Spearman: -0.738; maximum fit residual: 37.75 bins.
Maximum absolute direct-path drift: 22.32 bins; effective range resolution: 16.00 bins.

The direct-path peak is reported in the original circular-correlation index and is moved to bin 0 before reflector analysis. Reflector bins are therefore direct-path-relative.

The naive prediction assumes a monostatic colocated speaker/microphone. The Apple Watch is bistatic: speaker and microphone are separated, and direct-path alignment subtracts their nonzero path. A physically valid range axis should preserve the expected slope with a potentially nonzero affine intercept; it need not pass through the naive origin.

Lag-bin spacing is 3.57 mm. The effective compressed-pulse half-width used by this capture is 16.0 bins (57.2 mm); adjacent bins are oversampled and should not be interpreted as independently resolved reflectors.

## Pairwise board-profile alignment

| Distances | Zero-lag correlation | Best measured shift | Expected shift |
|---:|---:|---:|---:|
| 5 vs 10 cm | 0.928 | +0 bins | +14.0 bins |
| 5 vs 15 cm | 0.847 | +0 bins | +28.0 bins |
| 5 vs 30 cm | 0.933 | +0 bins | +70.0 bins |
| 10 vs 15 cm | 0.929 | +0 bins | +14.0 bins |
| 10 vs 30 cm | 0.968 | +0 bins | +56.0 bins |
| 15 vs 30 cm | 0.933 | +0 bins | +42.0 bins |

All board profiles aligning most strongly at zero lag, rather than shifting with distance, is evidence against a detected range-resolved board return. The distances are nominal, so small peak errors are not decisive; the large expected shifts between the most separated conditions are the useful comparison.
