# Subjective passive-MMG pilot: 2026-07-29

## Input and corrections

- Sensor events: `watch_sensor_events_2026-07-29T08-18-59Z.csv`
- Manifest: `watch_gesture_trial_manifest_2026-07-29T08-18-59Z.jsonl`
- Session: `4730D9B6-5DC3-4E14-88A8-C1F02F17605B` (Watch trials 51-68)
- Watch trial 54: corrected from `relaxed` to `firm` from the operator note
- Watch trial 59: excluded because the condition began with the wrong effort
- Raw files were not modified

Command:

```sh
.venv/bin/python analysis/analyze_passive_mmg.py \
  --sensor-events /Users/laurazhang/Downloads/watch_sensor_events_2026-07-29T08-18-59Z.csv \
  --manifest /Users/laurazhang/Downloads/watch_gesture_trial_manifest_2026-07-29T08-18-59Z.jsonl \
  --session-id 4730D9B6-5DC3-4E14-88A8-C1F02F17605B \
  --effort-override 54=firm \
  --exclude-trials 59 \
  --output analysis/results/mmg_subjective_2026-07-29.csv
```

## Data quality

- 17 usable trials: 4 relaxed, 6 regular, 7 firm
- Median measured sample rate: 797.7 Hz
- Capture duration range: 7.5-11.5 seconds
- Motion-threshold rejections: 0

## Results

| Rate | RMS vs effort Spearman | Ridge LOTO R2 | RF LOTO accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Native (~798 Hz) | 0.902 | 0.549 | 0.706 | 0.681 |
| 200 Hz | 0.902 | 0.551 | 0.765 | 0.758 |
| 100 Hz | 0.889 | 0.594 | 0.706 | 0.681 |

Native-rate confusion matrix, rows true and columns predicted in relaxed/regular/firm order:

```text
[[2, 2, 0],
 [1, 4, 1],
 [0, 1, 6]]
```

Median 5-100 Hz RMS by condition:

| Effort | RMS (g) | MPF (Hz) | Low-motion RMS (g) |
| --- | ---: | ---: | ---: |
| Relaxed | 0.00483 | 18.48 | 0.00306 |
| Regular | 0.00647 | 18.51 | 0.00417 |
| Firm | 0.01551 | 20.94 | 0.00685 |

The common 5-45 Hz RMS retained a median 96.8% of native 5-100 Hz RMS. Downsampling changed common-band RMS by only 0.41% at 200 Hz and 0.66% at 100 Hz.

## Interpretation

- RMS strongly and monotonically tracked subjective effort. Firm effort was the clearest condition.
- Relaxed and regular overlapped, so this block does not yet establish reliable three-level input.
- MPF did not show the hypothesized decrease with force; it was weakly positive here.
- Native 800 Hz did not outperform 200 or 100 Hz. Most measured vibration energy was below 45 Hz.
- Band-limited RMS and low-frequency motion were moderately correlated (Pearson 0.599), so a clean replication is needed to separate MMG/tremor from residual wrist motion.
- These are subjective effort labels, not calibrated force measurements.
