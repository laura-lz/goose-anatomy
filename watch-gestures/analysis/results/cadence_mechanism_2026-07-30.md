# Cadence mechanism reanalysis - 2026-07-30

## Question

Does the cadence-locked acoustic response disappear after every frame is aligned to the fractional direct-path peak, as expected if it is only a residual common shift of the correlation profile?

## Results

| Cadence | Integer-aligned top-5 SNR | Fractionally aligned | Change | Peak shift at cadence | Gradient correlation |
|---|---:|---:|---:|---:|---:|
| 0.7 Hz | 15.01 dB | 14.51 dB | -0.51 dB | 0.278 bins | 0.006 |
| 1.0 Hz | 15.36 dB | 17.96 dB | +2.59 dB | 0.168 bins | -0.181 |
| 1.3 Hz | 12.37 dB | 13.21 dB | +0.83 dB | 0.101 bins | 0.045 |

The direct-path fractional shift was itself cadence locked (13.62-16.31 dB spectral SNR), so there was a small common profile shift to remove. This may reflect route timing or correlation-peak drift; physical translation of the Watch does not change the rigid speaker-to-microphone path. The hand-range cadence response survived its removal at all three frequencies. Modulation amplitude did not correlate significantly with the static profile gradient (Spearman p = 0.181-0.965), which also argues against a residual-shift artifact.

The phase-folded plots show broad coherent profile changes, not an isolated echo ridge moving through range. Median top-five modulation depth in hand bins was 9.44, 6.50, and 4.09 dB. Nearby case bins were 11.24, 5.51, and 3.52 dB, respectively. Only the 1.0 and 1.3 Hz runs show a modest hand-range excess over nearby bins.

## Interpretation

The free reanalysis **passes the direct-path realignment discriminator**: the acoustic profile contains cadence-locked modulation that cannot be explained solely by an uncorrected translation of the complete range profile.

It does **not** yet establish finger-specific airborne echoes. The synchronized gyroscope contains strong cadence peaks during these nominally finger-only runs, so finger flexion and Watch orientation changed together. Rotation can alter speaker and microphone directivity, wrist shadowing, strap/case coupling, and the full multipath field even after range translation is corrected. A moving reflector also need not produce a single traveling ridge in this correlation profile, so ridge motion is supporting evidence rather than a required criterion.

The honest result is therefore: **acoustic cadence detected; residual common profile shift rejected; orientation versus finger mechanism unresolved.** A mechanically braced repeat with negligible cadence-locked gyroscope energy, or a barrier/control condition that changes the airborne hand path while preserving Watch motion, is required for causal attribution.
