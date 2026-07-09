# Goose Part CNN

A compact CNN trained from manual anatomy labels and head/body/legs boxes.

- Train examples: 233
- Validation examples: 66
- Image size: 128
- Anatomy labels: {'head_missing': 52, 'multi_goose': 21, 'full_goose_mask_bad': 50, 'full_goose_good': 136, 'unclear': 11, 'body_missing': 23, 'partial_cutoff': 4, 'not_goose': 2}
- Background labels: {'land': 102, 'snow': 1, 'unknown': 17, 'water': 32, 'mixed': 43, 'sky': 104}
- Part box counts: {'head': 293, 'body': 293, 'legs': 133}

## Validation

- `anatomy_accuracy`: 0.303
- `background_accuracy`: 0.6515
- `part_presence_precision`: 0.9157
- `part_presence_recall`: 0.9744
- `part_presence_f1`: 0.9441
- `mean_box_iou`: 0.3903
- `val_examples`: 66

## Outputs

- anatomy class
- background class
- part presence for head/body/legs
- normalized part boxes for head/body/legs

This is the first real part model. With only about 200 labels, treat it as a bootstrapping classifier for triage and pre-labeling rather than a final detector.
