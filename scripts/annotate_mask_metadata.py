#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.mask_crops_v2 import classify_background, mask_review_status, score_goose_anatomy


DEFAULT_BATCHES = ("data/masks_v2_pass100", "data/masks_v2_pass100_b", "data/masks_v2_pass100_c")


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill anatomy/background metadata for existing mask batches.")
    parser.add_argument("--batch", action="append", default=None, help="Mask batch folder. Repeat to include several.")
    args = parser.parse_args()

    for batch in args.batch or DEFAULT_BATCHES:
        annotate_batch(Path(batch))


def annotate_batch(batch: Path) -> None:
    metadata_path = batch / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(metadata_path)

    rows = json.loads(metadata_path.read_text(encoding="utf-8"))
    updated = []
    for index, row in enumerate(rows, start=1):
        print(f"[{index}/{len(rows)}] {batch} {row.get('id')}", flush=True)
        record = dict(row)
        mask = Image.open(record["mask_path"]).convert("L")
        crop = Image.open(record["crop_path"]).convert("RGB")
        record.update(score_goose_anatomy(mask))
        record.update(classify_background(crop, mask))
        record.update(mask_review_status(record))
        updated.append(record)

    metadata_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    features_path = batch / "features.json"
    if features_path.exists():
        features_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
    update_summary(batch, updated)


def update_summary(batch: Path, rows: list[dict]) -> None:
    summary_path = batch / "summary.json"
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.update(
        {
            "mask_review_status_counts": dict(Counter(row.get("mask_review_status", "unknown") for row in rows)),
            "mask_review_reason_counts": dict(Counter(reason for row in rows for reason in row.get("mask_review_reasons", []))),
            "mask_anatomy_status_counts": dict(Counter(row.get("mask_anatomy_status", "unknown") for row in rows)),
            "mask_anatomy_reason_counts": dict(Counter(reason for row in rows for reason in row.get("mask_anatomy_reasons", []))),
            "background_label_counts": dict(Counter(row.get("background_label", "unknown") for row in rows)),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
