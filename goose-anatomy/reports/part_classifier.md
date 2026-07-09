# Goose Part CNN

A compact CNN trained from manual anatomy labels and head/body/legs boxes.

- Train examples: 233
- Validation examples: 67
- Image size: 128
- Anatomy labels: {'head_missing': 52, 'good_multi_goose': 15, 'full_goose_mask_bad': 50, 'full_goose_good': 130, 'unclear': 12, 'body_missing': 22, 'partial_cutoff': 4, 'multi_goose': 13, 'not_goose': 2}
- Background labels: {'land': 97, 'snow': 7, 'unknown': 16, 'water': 32, 'mixed': 43, 'sky': 105}
- Part box counts: {'head': 292, 'body': 296, 'legs': 147}

## Validation

- `anatomy_accuracy`: 0.4627
- `background_accuracy`: 0.5672
- `part_presence_precision`: 0.9034
- `part_presence_recall`: 1.0
- `part_presence_f1`: 0.9493
- `mean_box_iou`: 0.3913
- `val_examples`: 67

## Outputs

- anatomy class
- background class
- part presence for head/body/legs
- normalized part boxes for head/body/legs

This is the first real part model. With only about 200 labels, treat it as a bootstrapping classifier for triage and pre-labeling rather than a final detector.
