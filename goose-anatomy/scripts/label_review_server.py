#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


ROOT = Path(__file__).resolve().parents[1]
WEB_ROOT = ROOT / "web" / "labeler"
DEFAULT_BATCHES = ("data/masks_v2_pass100", "data/masks_v2_pass100_b", "data/masks_v2_pass100_c")
DEFAULT_CROP_METADATA = ("data/crops_v2_full/metadata.json", "data/crops_goosetype_photos/metadata.json")
ANATOMY_LABELS = (
    "full_goose_good",
    "full_goose_mask_bad",
    "head_missing",
    "body_missing",
    "partial_cutoff",
    "multi_goose",
    "not_goose",
    "unclear",
    "good_multi_goose",
)
BACKGROUND_LABELS = ("sky", "water", "land", "snow", "mixed", "unknown")
PART_LABELS = ("head", "body", "legs")
MASK_ISSUES = ("includes_background",)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve a local goose mask labeling UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--batch", action="append", default=None, help="Mask batch folder. Repeat to include several.")
    parser.add_argument("--crop-metadata", action="append", default=None)
    parser.add_argument("--no-crops", action="store_true", help="Only show masked batches, not the full crop inventory.")
    parser.add_argument("--labels", default="labels/mask_labels.jsonl")
    args = parser.parse_args()

    batches = tuple(args.batch or DEFAULT_BATCHES)
    state = LabelState(
        batches=[ROOT / batch for batch in batches],
        crop_metadata=[] if args.no_crops else [ROOT / path for path in (args.crop_metadata or DEFAULT_CROP_METADATA)],
        labels_path=ROOT / args.labels,
    )
    handler = make_handler(state)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Goose labeler: http://{args.host}:{args.port}")
    print(f"Labels: {state.labels_path}")
    server.serve_forever()


class LabelState:
    def __init__(self, batches: list[Path], crop_metadata: list[Path], labels_path: Path) -> None:
        self.batches = batches
        self.crop_metadata = crop_metadata
        self.labels_path = labels_path
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)

    def items(self) -> list[dict]:
        rows = []
        for batch in self.batches:
            metadata_path = batch / "metadata.json"
            if not metadata_path.exists():
                continue
            batch_name = str(batch.relative_to(ROOT))
            for row in json.loads(metadata_path.read_text(encoding="utf-8")):
                item = public_item(row)
                item["item_kind"] = "mask"
                item["batch"] = batch_name
                item["item_key"] = f"{batch_name}:{row.get('id')}"
                item["asset_urls"] = {
                    "crop": asset_url(row.get("crop_path")),
                    "cutout": asset_url(row.get("cutout_path")),
                    "silhouette": asset_url(row.get("silhouette_path")),
                    "mask": asset_url(row.get("mask_path")),
                }
                rows.append(item)
            rows.extend(self.rejected_items(batch, batch_name))
        rows.extend(self.crop_items())
        return rows

    def rejected_items(self, batch: Path, batch_name: str) -> list[dict]:
        rejected_path = batch / "rejected.json"
        if not rejected_path.exists():
            return []
        crop_lookup = self.crop_lookup()
        rows = []
        for rejected in json.loads(rejected_path.read_text(encoding="utf-8")):
            crop_id = rejected.get("crop_id")
            crop = crop_lookup.get(crop_id, {})
            item = public_item(crop)
            item.update(
                {
                    "id": crop_id,
                    "item_kind": "mask_reject",
                    "batch": batch_name,
                    "item_key": f"{batch_name}:rejected:{crop_id}",
                    "rejected_reason": rejected.get("reason"),
                    "asset_urls": {
                        "crop": asset_url(crop.get("crop_path")),
                        "cutout": None,
                        "silhouette": None,
                        "mask": None,
                    },
                }
            )
            rows.append(item)
        return rows

    def crop_items(self) -> list[dict]:
        rows = []
        masked_crop_ids = self.masked_crop_ids()
        for metadata_path in self.crop_metadata:
            if not metadata_path.exists():
                continue
            batch_name = str(metadata_path.parent.relative_to(ROOT))
            for row in json.loads(metadata_path.read_text(encoding="utf-8")):
                item = public_item(row)
                item.update(
                    {
                        "id": row.get("id"),
                        "item_kind": "crop",
                        "batch": batch_name,
                        "item_key": f"{batch_name}:{row.get('id')}",
                        "already_masked": row.get("id") in masked_crop_ids,
                        "asset_urls": {
                            "crop": asset_url(row.get("crop_path")),
                            "cutout": None,
                            "silhouette": None,
                            "mask": None,
                        },
                    }
                )
                rows.append(item)
        return rows

    def crop_lookup(self) -> dict[str, dict]:
        lookup = {}
        for metadata_path in self.crop_metadata:
            if not metadata_path.exists():
                continue
            for row in json.loads(metadata_path.read_text(encoding="utf-8")):
                if row.get("id"):
                    lookup.setdefault(row["id"], row)
        return lookup

    def masked_crop_ids(self) -> set[str]:
        ids = set()
        for batch in self.batches:
            metadata_path = batch / "metadata.json"
            if not metadata_path.exists():
                continue
            for row in json.loads(metadata_path.read_text(encoding="utf-8")):
                if row.get("source_crop_id"):
                    ids.add(row["source_crop_id"])
        return ids

    def labels(self) -> dict[str, dict]:
        latest = {}
        if not self.labels_path.exists():
            return latest
        for line in self.labels_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = row.get("item_key")
            if key:
                latest[key] = row
        return latest

    def save_label(self, payload: dict) -> dict:
        item_key = str(payload.get("item_key") or "")
        anatomy_label = str(payload.get("anatomy_label") or "")
        background_label = str(payload.get("background_label") or "")
        if not item_key:
            raise ValueError("missing item_key")
        if anatomy_label and anatomy_label not in ANATOMY_LABELS:
            raise ValueError("unknown anatomy_label")
        if background_label and background_label not in BACKGROUND_LABELS:
            raise ValueError("unknown background_label")
        part_boxes = normalize_part_boxes(payload.get("part_boxes") or {})
        absent_parts = normalize_absent_parts(payload.get("absent_parts") or [])
        mask_issues = normalize_mask_issues(payload.get("mask_issues") or [])

        row = {
            "item_key": item_key,
            "id": payload.get("id"),
            "batch": payload.get("batch"),
            "anatomy_label": anatomy_label,
            "background_label": background_label,
            "mask_issues": mask_issues,
            "part_boxes": part_boxes,
            "absent_parts": absent_parts,
            "visible_parts": sorted(part_boxes),
            "notes": str(payload.get("notes") or ""),
            "labeled_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self.labels_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        self.write_latest()
        return row

    def write_latest(self) -> None:
        latest_path = self.labels_path.with_name("latest_labels.json")
        latest_path.write_text(json.dumps(self.labels(), indent=2, sort_keys=True), encoding="utf-8")


def asset_url(path: str | None) -> str | None:
    if not path:
        return None
    return "/asset/" + str(path).replace("\\", "/")


def public_item(row: dict) -> dict:
    keys = (
        "id",
        "source_crop_id",
        "source_image",
        "crop_path",
        "mask_path",
        "cutout_path",
        "silhouette_path",
        "crop_quality_status",
        "crop_quality_score",
        "mask_review_status",
        "mask_review_reasons",
        "mask_completeness_status",
        "mask_completeness_reasons",
        "mask_quality_score",
        "mask_quality_reasons",
        "goose_candidate_score",
        "goose_candidate_reasons",
        "mask_anatomy_status",
        "mask_anatomy_score",
        "mask_anatomy_reasons",
        "anatomy_head_candidate_count",
        "anatomy_head_profile_present",
        "anatomy_body_core_ratio",
        "anatomy_body_area_ratio",
        "anatomy_head_area_ratio",
        "background_label",
        "background_confidence",
        "background_mix",
        "label_model_good_probability",
        "label_model_status",
        "label_model_threshold",
        "cnn_anatomy_label",
        "cnn_anatomy_confidence",
        "cnn_background_label",
        "cnn_background_confidence",
        "cnn_part_presence",
        "cnn_part_boxes",
        "cnn_model_path",
        "crop_quality_reasons",
        "detection_area_fraction",
        "crop_area_fraction",
        "crop_aspect_ratio",
        "crop_edge_sides",
        "rejected_reason",
        "already_masked",
        "item_kind",
    )
    return {key: row.get(key) for key in keys if key in row}


def normalize_part_boxes(value) -> dict[str, list[list[int]]]:
    if not isinstance(value, dict):
        raise ValueError("part_boxes must be an object")
    boxes = {}
    for part, raw_boxes in value.items():
        if part not in PART_LABELS:
            raise ValueError(f"unknown part box: {part}")
        if is_single_box(raw_boxes):
            raw_boxes = [raw_boxes]
        if not isinstance(raw_boxes, list):
            raise ValueError(f"{part} boxes must be a list")
        normalized = []
        for box in raw_boxes:
            normalized_box = normalize_single_part_box(part, box)
            if normalized_box:
                normalized.append(normalized_box)
        if normalized:
            boxes[part] = normalized
    return boxes


def is_single_box(value) -> bool:
    return isinstance(value, list) and len(value) == 4 and not any(isinstance(item, list) for item in value)


def normalize_single_part_box(part: str, box) -> list[int] | None:
    if not isinstance(box, list) or len(box) != 4:
        raise ValueError(f"{part} box must be [x, y, width, height]")
    try:
        x, y, width, height = [int(round(float(item))) for item in box]
    except (TypeError, ValueError):
        raise ValueError(f"{part} box must contain numbers")
    if width <= 0 or height <= 0:
        return None
    return [max(0, x), max(0, y), width, height]


def normalize_absent_parts(value) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("absent_parts must be a list")
    absent = []
    for part in value:
        if part not in PART_LABELS:
            raise ValueError(f"unknown absent part: {part}")
        if part not in absent:
            absent.append(part)
    return sorted(absent)


def normalize_mask_issues(value) -> list[str]:
    if not isinstance(value, list):
        raise ValueError("mask_issues must be a list")
    issues = []
    for issue in value:
        if issue not in MASK_ISSUES:
            raise ValueError(f"unknown mask issue: {issue}")
        if issue not in issues:
            issues.append(issue)
    return sorted(issues)


def make_handler(state: LabelState):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/items":
                self.send_json({"items": apply_mode(state.items(), parse_qs(parsed.query)), "labels": state.labels()})
                return
            if parsed.path == "/api/labels":
                self.send_json({"labels": state.labels()})
                return
            if parsed.path.startswith("/asset/"):
                self.send_asset(parsed.path.removeprefix("/asset/"))
                return
            self.send_static(parsed.path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/labels":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                payload = self.read_json()
                row = state.save_label(payload)
            except ValueError as error:
                self.send_json({"error": str(error)}, status=HTTPStatus.BAD_REQUEST)
                return
            self.send_json({"label": row, "labels": state.labels()})

        def read_json(self) -> dict:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(body or "{}")
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")
            return payload

        def send_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json; charset=utf-8")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def send_static(self, request_path: str) -> None:
            relative = "index.html" if request_path in {"", "/"} else request_path.lstrip("/")
            path = safe_path(WEB_ROOT, relative)
            if path is None or not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_file(path)

        def send_asset(self, request_path: str) -> None:
            path = safe_path(ROOT, unquote(request_path))
            if path is None or not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.send_file(path)

        def send_file(self, path: Path) -> None:
            data = path.read_bytes()
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("content-type", content_type)
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:
            return

    return Handler


def safe_path(root: Path, relative: str) -> Path | None:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError:
        return None
    return candidate


def apply_mode(items: list[dict], query: dict[str, list[str]]) -> list[dict]:
    mode = (query.get("mode") or ["review-first"])[0]
    if mode == "all":
        return items
    if mode == "review-first":
        return sorted(items, key=review_sort_key)
    return items


def review_sort_key(item: dict) -> tuple[int, str]:
    status = item.get("mask_review_status")
    anatomy = item.get("mask_anatomy_status")
    if status == "review" or anatomy == "review":
        rank = 0
    elif status == "reject" or anatomy == "reject":
        rank = 1
    else:
        rank = 2
    return rank, item.get("item_key", "")


if __name__ == "__main__":
    main()
