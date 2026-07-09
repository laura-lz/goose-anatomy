# Goose Anatomy Label Scorer

Date: 2026-07-09

Manual labels:

- Total labeled masks: 199
- `full_goose_good`: 85
- non-good / review-worthy labels: 114

Label distribution:

- `full_goose_good`: 85
- `full_goose_mask_bad`: 32
- `head_missing`: 30
- `multi_goose`: 21
- `body_missing`: 18
- `unclear`: 8
- `partial_cutoff`: 4
- `not_goose`: 1

Background distribution:

- `land`: 96
- `sky`: 52
- `mixed`: 24
- `water`: 18
- `unknown`: 5
- blank: 4

## Baseline Auto Review

Treating the existing `mask_review_status == pass` as "usable":

- True pass: 70
- False pass: 90
- True review: 24
- False review: 15
- Precision: 0.438
- Recall: 0.824

This is too lenient for the current goal. It keeps many usable geese, but it also lets too many mask-bad, head-missing, body-missing, and multi-goose cases through.

## Label Model

Script: `scripts/train_label_scorer.py`

Model output:

- `labels/goose_label_model.json`
- `label_model_good_probability`
- `label_model_status`
- `label_model_threshold`

Current model:

- nearest-neighbor scorer
- features from existing mask metadata
- normalized 24x24 mask thumbnail
- `neighbors`: 1
- `threshold`: 0.5

Leave-one-out evaluation:

- True pass: 50
- False pass: 33
- True review: 81
- False review: 35
- Precision: 0.602
- Recall: 0.588

Interpretation: the label model is stricter and better aligned with the "only pass genuinely usable full-goose masks" goal. It reviews more good examples than the old heuristic, but cuts false passes substantially.

## Usage

Retrain and apply after adding more labels:

```bash
python3 scripts/train_label_scorer.py --neighbors 1 --threshold 0.5 --apply
```

For a more conservative pass set:

```bash
python3 scripts/train_label_scorer.py --neighbors 3 --threshold 0.67 --apply
```

The conservative setting has higher precision but reviews most masks, so the current default is the more balanced `neighbors=1`, `threshold=0.5`.
