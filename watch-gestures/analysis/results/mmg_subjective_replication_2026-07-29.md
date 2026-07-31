# Subjective passive-MMG replication: 2026-07-29

## Block

- Source export: `watch_sensor_events_2026-07-29T08-32-21Z.csv`
- Watch trials: 69-86
- 18 accepted trials: 6 relaxed, 6 regular, 6 firm
- Motion-threshold rejections: 0

## Within-block results

| Rate | RMS vs effort Spearman | Ridge LOTO R2 | RF LOTO accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Native (~798 Hz) | 0.748 | 0.600 | 0.500 | 0.447 |
| 200 Hz | 0.748 | 0.604 | 0.500 | 0.447 |
| 100 Hz | 0.748 | 0.711 | 0.556 | 0.528 |

Native confusion matrix, rows true and columns predicted in relaxed/regular/firm order:

```text
[[4, 2, 0],
 [4, 0, 2],
 [0, 1, 5]]
```

Median native-rate features:

| Effort | RMS 5-100 Hz (g) | MPF (Hz) | Low-motion RMS (g) |
| --- | ---: | ---: | ---: |
| Relaxed | 0.00571 | 16.95 | 0.00382 |
| Regular | 0.00651 | 18.46 | 0.00525 |
| Firm | 0.01152 | 19.77 | 0.00551 |

## Cross-block generalization

Using RMS and MPF with a balanced Random Forest:

| Train -> test | Native 3-class accuracy | Native binary Firm F1 |
| --- | ---: | ---: |
| First -> replication | 0.556 | 0.800 |
| Replication -> first | 0.647 | 1.000 |

The replication preserves an ordinal MMG trend and a useful Firm-versus-not-Firm signal, but it does not support a reliable three-level vocabulary. Regular effort is not stable enough under subjective labeling. Native 800 Hz again offers no measurable advantage over lower rates; 97.6% of native vibration RMS is in the common 5-45 Hz band.
