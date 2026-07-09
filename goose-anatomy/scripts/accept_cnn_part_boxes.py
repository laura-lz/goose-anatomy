#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


DEFAULT_BATCHES = ("data/masks_v2_pass100", "data/masks_v2_pass100_b", "data/masks_v2_pass100_c")


def main() -> None:
    parser = argparse.ArgumentParser(description="Accept untouched CNN part boxes into manual labels.")
    parser.add_argument("--labels", default="labels/mask_labels.jsonl")
    parser.add_argument("--batch", action="append", default=None)
    args = parser.parse_args()

    labels_path = Path(args.labels)
    labels = load_latest(labels_path)
    metadata = load_metadata([Path(path) for path in (args.batch or DEFAULT_BATCHES)])

    appended = []
    for item_key, label in labels.items():
        item = metadata.get(item_key)
        if not item:
            continue
        cnn_boxes = item.get("cnn_part_boxes") or {}
        if not cnn_boxes:
            continue
        part_boxes = normalize_part_boxes(label.get("part_boxes") or {})
        absent_parts = set(label.get("absent_parts") or [])
        changed = False
        for part, box in cnn_boxes.items():
            if part in part_boxes or part in absent_parts:
                continue
            part_boxes[part] = [box]
            changed = True
        if not changed:
            continue
        row = dict(label)
        row["part_boxes"] = part_boxes
        row["visible_parts"] = sorted(part_boxes)
        row["auto_accepted_cnn_parts"] = sorted(set(part_boxes) - set(label.get("part_boxes") or {}))
        row["labeled_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        appended.append(row)

    if appended:
        with labels_path.open("a", encoding="utf-8") as handle:
            for row in appended:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    latest = load_latest(labels_path)
    labels_path.with_name("latest_labels.json").write_text(json.dumps(latest, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Appended {len(appended)} label updates")


def load_latest(path: Path) -> dict[str, dict]:
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        latest[row["item_key"]] = row
    return latest


def load_metadata(batches: list[Path]) -> dict[str, dict]:
    metadata = {}
    for batch in batches:
        metadata_path = batch / "metadata.json"
        if not metadata_path.exists():
            continue
        for row in json.loads(metadata_path.read_text(encoding="utf-8")):
            metadata[f"{batch}:{row.get('id')}"] = row
    return metadata


def normalize_part_boxes(value: dict) -> dict[str, list[list[int]]]:
    boxes = {}
    if not isinstance(value, dict):
        return boxes
    for part, raw_boxes in value.items():
        if isinstance(raw_boxes, list) and len(raw_boxes) == 4 and not any(isinstance(item, list) for item in raw_boxes):
            raw_boxes = [raw_boxes]
        if not isinstance(raw_boxes, list):
            continue
        normalized = []
        for box in raw_boxes:
            if isinstance(box, list) and len(box) == 4 and box[2] > 0 and box[3] > 0:
                normalized.append([int(round(float(item))) for item in box])
        if normalized:
            boxes[part] = normalized
    return boxes


if __name__ == "__main__":
    main()
