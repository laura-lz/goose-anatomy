# Goose Part Detector Plan

Date: 2026-07-09

The current trained scorer is not a head/body detector. It is a whole-mask usability scorer trained from manual labels such as `full_goose_good`, `good_multi_goose`, `head_missing`, `body_missing`, and unusable `multi_goose`.

That helps triage masks, but it cannot truly prove:

- a head is present
- a body is present
- head and body belong to the same bird
- a neighboring bird is leaking into the mask

## Next Label Type

The next useful manual label layer should add part annotations:

- `head_box`: bounding box around visible head/beak/neck-head region
- `body_box`: bounding box around torso/body mass
- optional `neck_line`: simple line from head to body for long-neck poses
- `visible_parts`: `head`, `body`, `feet`, `wings`
- `part_notes`: free text for ambiguity

Minimum viable labels:

```json
{
  "item_key": "data/masks_v2_pass100:mask_00001",
  "head_box": [48, 12, 86, 61],
  "body_box": [28, 62, 174, 320],
  "visible_parts": ["head", "body"],
  "part_label_status": "complete"
}
```

Use image-local coordinates in the displayed cutout/crop coordinate system.

## Model Options

Practical progression:

1. Keep the current whole-mask scorer as a triage baseline.
2. Add a box/keypoint labeling mode to the browser labeler.
3. Label 100-200 examples with head/body boxes.
4. Train a small part-presence model first:
   - input: mask/cutout thumbnail + geometry features
   - output: `head_present`, `body_present`, `multi_bird_risk`
5. If box labels are consistent enough, train a lightweight detector or regressor:
   - head center / box
   - body center / box
   - relative size and distance checks

The highest-value first classifier is probably not exact box prediction. It is a part-presence validator:

```text
does this candidate contain a plausible head and a plausible body?
```

Exact boxes become useful once there are enough consistent part labels.

## Current Labeler Update

The labeler now exposes:

- accepted masks
- mask-stage rejects
- full crop inventory
- crop review/reject queues

This lets us inspect failures before masking, not only bad masks after segmentation.
