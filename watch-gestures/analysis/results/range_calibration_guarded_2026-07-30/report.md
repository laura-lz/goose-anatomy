# Known-reflector range calibration

**FAIL: RANGE AXIS NOT VALIDATED**

Measured distances: 10 cm, 30 cm. Missing from the planned sweep: 5 cm, 15 cm, 20 cm.

Per-frame mean across bins 3-119 was removed before profile comparison.

| Distance | Naive predicted bin | Measured global peak | Peak excess | Raw direct bin (signed) | Direct drift |
|---:|---:|---:|---:|---:|---:|
| 10 cm | 28.0 | 31 | 18.19 dB | 1181 (-19) | +3.08 bins |
| 30 cm | 84.0 | 69 | 20.48 dB | 1181 (-19) | -0.31 bins |

Measured slope: 190.00 bins/m; expected slope: 279.88 bins/m; ratio: 0.679.
Affine intercept: +12.00 bins; R2: 1.000; Spearman: 1.000; maximum fit residual: 0.00 bins.
Maximum absolute direct-path drift: 3.08 bins; effective range resolution: 32.00 bins.

The direct-path peak is reported in the original circular-correlation index and is moved to bin 0 before reflector analysis. Reflector bins are therefore direct-path-relative.

The naive prediction assumes a monostatic colocated speaker/microphone. The Apple Watch is bistatic: speaker and microphone are separated, and direct-path alignment subtracts their nonzero path. A physically valid range axis should preserve the expected slope with a potentially nonzero affine intercept; it need not pass through the naive origin.

Lag-bin spacing is 3.57 mm. The effective compressed-pulse half-width used by this capture is 32.0 bins (114.3 mm); adjacent bins are oversampled and should not be interpreted as independently resolved reflectors.

## Pairwise board-profile alignment

| Distances | Zero-lag correlation | Full-profile shift | Baseline-subtracted shift | Expected shift |
|---:|---:|---:|---:|---:|
| 10 vs 30 cm | -0.013 | +49 bins | +23 bins | +56.0 bins |

Best measured shift is reported in the outward-positive convention. A nonzero translation near the expected shift supports a range-resolved return; repeated zero shifts argue for a fixed system profile. The distances are nominal, so the largest separations are the most useful comparisons.
