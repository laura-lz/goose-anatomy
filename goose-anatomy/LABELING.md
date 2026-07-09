# Goose Anatomy Labeling

Run the local review tool:

```bash
python3 scripts/label_review_server.py
```

Open:

```text
http://127.0.0.1:8765
```

Labels are appended to:

```text
labels/mask_labels.jsonl
```

The latest label per mask is also written to:

```text
labels/latest_labels.json
```

## Label Set

Anatomy labels:

- `full_goose_good`: head and body present, outline usable
- `good_multi_goose`: multiple geese included, but the resulting mask is intentionally usable and has no included background
- `full_goose_mask_bad`: goose complete, mask outline bad
- `head_missing`: body present, head/neck absent or cut off
- `body_missing`: head/neck or body fragment only
- `partial_cutoff`: visibly truncated or touching crop edge
- `multi_goose`: multiple birds merged in a way that makes the mask unusable
- `not_goose`: wrong object/species/background blob
- `unclear`: ambiguous

Background labels:

- `sky`
- `water`
- `land`
- `snow`
- `mixed`
- `unknown`

Part boxes:

- `head`: visible head/beak/head-neck region
- `body`: torso/body mass
- `legs`: visible legs/feet when useful

Draw part boxes on the crop image. You can draw multiple boxes for the active part, which is useful for `good_multi_goose`. Boxes are saved in the crop image's original pixel coordinates as `[[x, y, width, height], ...]`.

Mask issues:

- `includes_background`: the mask/cutout contains non-goose background inside the foreground region. Use this to disqualify otherwise complete goose masks.

## Keys

- `1`-`9`: anatomy label
- `s`, `w`, `l`, `m`, `u`: background label
- `n`: snow background label
- `h`, `b`, `g`: active part box, for head/body/legs
- `x`: toggle `includes_background`
- `Delete` / `Backspace`: mark the active part absent
- `Enter`: save
- `Space`: skip
- `Left` / `Right`: previous / next
- `Cmd+Enter` or `Ctrl+Enter`: save while typing notes

Use `No Part` when the active part is genuinely absent. This saves it in `absent_parts` and hides any CNN-predicted box for that part. Use `Clear Part` if you only want to remove your manual box and return the part to undecided.
