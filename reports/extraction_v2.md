# Goose Anatomy Extraction Pipeline

Date: 2026-07-08

This repo is now scoped to goose mask quality, anatomy validation, part boxes, background labels, and classifier training. The earlier alphabet/font candidate pipeline has been removed.

## Current Pipeline

1. `scripts/extract_instances_v2.py` detects goose-like boxes in source photos and writes crop inventories.
2. `scripts/mask_crops_v2.py` converts selected crops into masks, cutouts, silhouettes, and per-mask metadata.
3. `scripts/label_review_server.py` serves the local review UI for anatomy labels, background labels, and head/body/legs boxes.
4. `scripts/accept_cnn_part_boxes.py` backfills untouched CNN-generated part boxes as accepted labels.
5. `scripts/train_label_scorer.py` trains the lightweight mask quality scorer from manual labels and mask metadata.
6. `scripts/train_part_classifier.py` trains the anatomy/background/part-box CNN.

## Data In Use

- Crop inventory: `data/crops_v2_full`
- Mask batches: `data/masks_v2_pass100`, `data/masks_v2_pass100_b`, `data/masks_v2_pass100_c`
- Manual labels: `labels/mask_labels.jsonl`
- Latest label snapshot: `labels/latest_labels.json`
- Label scorer: `labels/goose_label_model.json`
- Anatomy CNN checkpoint: `labels/goose_part_cnn.pt`

## Crop Inventory

The full crop pass produced 2,203 candidate crops from 461 deduplicated source images. The crop quality filter labels crops as `pass`, `review`, or `reject` without deleting them, so future masking runs can choose strict or broad inputs.

Current crop quality summary:

- `pass`: 610
- `review`: 571
- `reject`: 1,022

## Mask Batches

The first three bounded mask runs cover 300 accepted/rejected mask review items:

- `data/masks_v2_pass100`
- `data/masks_v2_pass100_b`
- `data/masks_v2_pass100_c`

Each masked item stores the crop, mask, transparent cutout, silhouette, metadata, and diagnostic contact sheets. The review UI can show all accepted and rejected masks.

## Labels

Manual labels currently support:

- Anatomy: `full_goose_good`, `good_multi_goose`, `full_goose_mask_bad`, `head_missing`, `body_missing`, `partial_cutoff`, `multi_goose`, `not_goose`, `unclear`
- Background: `sky`, `water`, `land`, `snow`, `mixed`, `unknown`
- Part boxes: `head`, `body`, `legs`
- Explicit absent parts, for cases where a part is not visible

If a CNN-generated box was not changed during review, `scripts/accept_cnn_part_boxes.py` treats it as accepted unless that part was marked absent.

## Classifiers

`scripts/train_label_scorer.py` is a small nearest-neighbor mask triage model. It uses mask metadata, geometry fields, and mask thumbnails to predict whether a mask should be considered good or needs review.

`scripts/train_part_classifier.py` is the current anatomy CNN. It trains on labeled crop images and predicts:

- anatomy class
- background class
- part presence for head/body/legs
- normalized boxes for present parts

The CNN is intended as a pre-labeler and validation aid. Part presence is currently useful; box quality is improving but still benefits from manual correction.
