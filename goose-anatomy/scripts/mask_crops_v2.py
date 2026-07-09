#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from goosetype.image_features import (
    Detection,
    build_instance_mask,
    build_foreground_mask,
    connected_components,
    crop_with_padding,
    cutout_from_mask,
    mask_quality_metrics,
    measure_mask,
    refine_instance_mask,
    score_goose_candidate,
    silhouette_from_mask,
)
from scripts.extract_instances_v2 import build_contact_sheet, mask_area


def main() -> None:
    parser = argparse.ArgumentParser(description="Mask GooseType v2 crop inventory records without rerunning detection.")
    parser.add_argument("--crops-metadata", default="data/crops_v2_full/metadata.json")
    parser.add_argument("--output", default="data/masks_v2_next")
    parser.add_argument("--status", action="append", default=None, help="Crop quality status to include. Default: pass.")
    parser.add_argument("--skip-items", type=int, default=0, help="Skip this many filtered crop records before masking.")
    parser.add_argument("--max-items", type=int, default=0)
    parser.add_argument("--segmentation-backend", choices=("sam", "rembg", "grabcut", "heuristic", "auto"), default="sam")
    parser.add_argument("--fallback-backend", choices=("rembg", "grabcut", "heuristic", "auto", "none"), default="rembg")
    parser.add_argument("--sam-model", default="facebook/sam-vit-base")
    parser.add_argument("--rembg-model", default="isnet-general-use")
    parser.add_argument("--max-segmentation-side", type=int, default=1000)
    parser.add_argument("--min-mask-area", type=int, default=120)
    parser.add_argument("--min-goose-score", type=float, default=0.18)
    parser.add_argument("--crop-padding", type=int, default=12)
    parser.add_argument("--keep-rejected", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    dirs = prepare_output_dirs(output, keep_rejected=args.keep_rejected)
    crop_records = load_crop_records(Path(args.crops_metadata), statuses=set(args.status or ["pass"]))
    if args.skip_items:
        crop_records = crop_records[args.skip_items :]
    if args.max_items:
        crop_records = crop_records[: args.max_items]

    metadata = []
    rejected = []
    for index, crop_record in enumerate(crop_records, start=1):
        print(f"[{index}/{len(crop_records)}] {crop_record['id']} {crop_record['crop_path']}", flush=True)
        try:
            result = mask_crop_record(crop_record, args)
        except Exception as error:
            result = None
            rejected.append({"crop_id": crop_record.get("id"), "reason": f"error:{error}"})
            print(f"  rejected error: {error}", flush=True)
        if result is None:
            rejected.append({"crop_id": crop_record.get("id"), "reason": "mask_quality"})
            continue
        record = save_masked_crop(result, dirs, len(metadata) + 1)
        metadata.append(record)
        print(f"  accepted {record['id']} mask={record.get('mask_quality_score', 0):.2f}", flush=True)

    (output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "features.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (output / "rejected.json").write_text(json.dumps(rejected, indent=2), encoding="utf-8")
    (output / "summary.json").write_text(
        json.dumps(
            {
                "schema": "goosetype-crop-masks-v2-summary",
                "source_metadata": args.crops_metadata,
                "input_records": len(crop_records),
                "skip_items": args.skip_items,
                "accepted": len(metadata),
                "rejected": len(rejected),
                "statuses": sorted(set(args.status or ["pass"])),
                "output": str(output),
                "mask_review_status_counts": dict(Counter(row.get("mask_review_status", "unknown") for row in metadata)),
                "mask_review_reason_counts": dict(Counter(reason for row in metadata for reason in row.get("mask_review_reasons", []))),
                "mask_anatomy_status_counts": dict(Counter(row.get("mask_anatomy_status", "unknown") for row in metadata)),
                "mask_anatomy_reason_counts": dict(Counter(reason for row in metadata for reason in row.get("mask_anatomy_reasons", []))),
                "background_label_counts": dict(Counter(row.get("background_label", "unknown") for row in metadata)),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    build_contact_sheet(output, metadata)
    build_mask_diagnostic_sheet(output, metadata)
    print(f"Wrote {len(metadata)} masked crops to {output}", flush=True)


def prepare_output_dirs(output: Path, keep_rejected: bool) -> dict[str, Path]:
    dirs = {
        "output": output,
        "masks": output / "masks",
        "cutouts": output / "cutouts",
        "silhouettes": output / "silhouettes",
        "rejected": output / "rejected",
    }
    for key in ("masks", "cutouts", "silhouettes"):
        dirs[key].mkdir(parents=True, exist_ok=True)
    if keep_rejected:
        dirs["rejected"].mkdir(parents=True, exist_ok=True)
    return dirs


def load_crop_records(path: Path, statuses: set[str]) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    return [row for row in rows if row.get("crop_quality_status") in statuses and row.get("crop_path")]


def mask_crop_record(crop_record: dict, args) -> dict | None:
    crop = Image.open(crop_record["crop_path"]).convert("RGBA")
    prompt_box = local_detection_box(crop_record, crop.size)
    mask = build_mask_with_fallback(crop, prompt_box, args)
    mask = refine_instance_mask(mask, min_island_area=max(18, args.min_mask_area // 10))
    if not mask.getbbox() or mask_area(mask) < args.min_mask_area:
        return None

    bbox = mask.getbbox()
    assert bbox is not None
    cropped_image, cropped_mask, padded_bbox = crop_with_padding(crop, mask, bbox, args.crop_padding)
    features = measure_mask(cropped_mask)
    goose_score = score_goose_candidate(features, crop.size, bbox=bbox)
    quality = mask_quality_metrics(cropped_mask)
    if goose_score["goose_candidate_score"] < args.min_goose_score:
        return None

    return {
        "crop_record": crop_record,
        "crop_image": crop,
        "cropped_image": cropped_image,
        "cropped_mask": cropped_mask,
        "padded_bbox": padded_bbox,
        "source_mask_bbox": bbox,
        "features": features,
        "goose_score": goose_score,
        "mask_quality": quality,
        "mask_area": mask_area(cropped_mask),
    }


def local_detection_box(crop_record: dict, crop_size: tuple[int, int]) -> tuple[int, int, int, int]:
    detection = crop_record.get("detection") or {}
    source_box = detection.get("bbox") or crop_record.get("crop_box")
    crop_box = crop_record.get("crop_box")
    if not source_box or not crop_box:
        return inset_box(crop_size, 0.08)
    x0, y0, x1, y1 = source_box
    cx0, cy0, _, _ = crop_box
    local = (
        max(0, int(round(x0 - cx0))),
        max(0, int(round(y0 - cy0))),
        min(crop_size[0], int(round(x1 - cx0))),
        min(crop_size[1], int(round(y1 - cy0))),
    )
    if local[2] - local[0] < 4 or local[3] - local[1] < 4:
        return inset_box(crop_size, 0.08)
    return local


def inset_box(size: tuple[int, int], ratio: float) -> tuple[int, int, int, int]:
    width, height = size
    inset = max(1, int(round(min(width, height) * ratio)))
    return inset, inset, max(inset + 1, width - inset), max(inset + 1, height - inset)


def build_mask_with_fallback(crop: Image.Image, prompt_box: tuple[int, int, int, int], args) -> Image.Image:
    try:
        support_mask = None
        if args.segmentation_backend == "sam":
            try:
                support_mask = build_foreground_mask(
                    crop,
                    backend=args.fallback_backend if args.fallback_backend != "none" else "rembg",
                    rembg_model=args.rembg_model,
                    max_segmentation_side=args.max_segmentation_side,
                )
            except Exception:
                support_mask = None
        return build_instance_mask(
            crop,
            bbox=prompt_box,
            backend=args.segmentation_backend,
            sam_model=args.sam_model,
            rembg_model=args.rembg_model,
            max_segmentation_side=args.max_segmentation_side,
            support_mask=support_mask,
        )
    except Exception as error:
        if args.fallback_backend == "none":
            raise
        print(f"  segmentation fallback ({args.segmentation_backend} -> {args.fallback_backend}): {error}", flush=True)
        return build_instance_mask(
            crop,
            bbox=prompt_box if args.fallback_backend == "sam" else None,
            backend=args.fallback_backend,
            rembg_model=args.rembg_model,
            max_segmentation_side=args.max_segmentation_side,
        )


def save_masked_crop(result: dict, dirs: dict[str, Path], index: int) -> dict:
    crop_record = result["crop_record"]
    mask_id = f"mask_{index:05d}"
    mask_path = dirs["masks"] / f"{mask_id}.png"
    cutout_path = dirs["cutouts"] / f"{mask_id}.png"
    silhouette_path = dirs["silhouettes"] / f"{mask_id}.png"
    result["cropped_mask"].save(mask_path)
    cutout_from_mask(result["cropped_image"], result["cropped_mask"]).save(cutout_path)
    silhouette_from_mask(result["cropped_mask"]).save(silhouette_path)

    x0, y0, x1, y1 = result["padded_bbox"]
    features = dict(result["features"])
    mask_bbox = features.pop("bbox", None)
    record = {
        "id": mask_id,
        "source_crop_id": crop_record["id"],
        "source_image": crop_record["source_image"],
        "crop_path": crop_record["crop_path"],
        "extraction_version": "v2-crop-mask",
        "instance_kind": "single",
        "crop_quality_status": crop_record.get("crop_quality_status"),
        "crop_quality_score": crop_record.get("crop_quality_score"),
        "detection": crop_record.get("detection"),
        "source_crop_bbox": crop_record.get("bbox"),
        "source_mask_bbox": list(result["source_mask_bbox"]),
        "bbox": [x0, y0, x1 - x0, y1 - y0],
        "mask_path": str(mask_path),
        "cutout_path": str(cutout_path),
        "silhouette_path": str(silhouette_path),
        "width": result["cropped_image"].width,
        "height": result["cropped_image"].height,
        "source_crop_width": result["crop_image"].width,
        "source_crop_height": result["crop_image"].height,
        "component_area": result["mask_area"],
        **features,
        "mask_bbox": mask_bbox,
        **result["goose_score"],
        **result["mask_quality"],
        **score_goose_anatomy(result["cropped_mask"]),
        **classify_background(result["cropped_image"], result["cropped_mask"]),
    }
    record.update(mask_completeness_status(record))
    record.update(mask_review_status(record))
    return record


def score_goose_anatomy(mask: Image.Image) -> dict:
    binary = mask.convert("L").point(lambda value: 255 if value > 127 else 0)
    bbox = binary.getbbox()
    if not bbox:
        return {
            "mask_anatomy_status": "reject",
            "mask_anatomy_score": 0.0,
            "mask_anatomy_reasons": ["empty_mask"],
            "anatomy_head_candidate_count": 0,
            "anatomy_head_profile_present": False,
            "anatomy_body_core_ratio": 0.0,
            "anatomy_body_area_ratio": 0.0,
            "anatomy_head_area_ratio": 0.0,
        }

    x0, y0, x1, y1 = bbox
    bbox_width = max(1, x1 - x0)
    bbox_height = max(1, y1 - y0)
    bbox_area = bbox_width * bbox_height
    area = mask_area(binary)
    body_area_ratio = area / max(1, bbox_area)

    core_kernel = odd_kernel(max(3, int(round(min(bbox_width, bbox_height) * 0.1))))
    core = binary.filter(ImageFilter.MinFilter(core_kernel))
    core_components = connected_components(core, min_area=max(12, int(area * 0.025)))
    body_core_area = core_components[0].area if core_components else 0
    body_core_ratio = body_core_area / max(1, area)

    body_mask = Image.new("L", binary.size, 0)
    if core_components:
        body_mask = component_mask_from_binary(core, core_components[0].bbox)
        dilation_kernel = odd_kernel(max(3, int(round(min(bbox_width, bbox_height) * 0.11))))
        body_mask = body_mask.filter(ImageFilter.MaxFilter(dilation_kernel))

    protrusions = ImageChops.subtract(binary, body_mask)
    protrusion_components = connected_components(protrusions, min_area=max(8, int(area * 0.008)))
    head_candidates = []
    for component in protrusion_components:
        cx0, cy0, cx1, cy1 = component.bbox
        component_width = max(1, cx1 - cx0)
        component_height = max(1, cy1 - cy0)
        component_area_ratio = component.area / max(1, area)
        center_x = (cx0 + cx1) / 2 / max(1, binary.width)
        center_y = (cy0 + cy1) / 2 / max(1, binary.height)
        touches_outer_extreme = (
            cx0 <= x0 + bbox_width * 0.18
            or cx1 >= x1 - bbox_width * 0.18
            or cy0 <= y0 + bbox_height * 0.28
        )
        plausible_size = 0.008 <= component_area_ratio <= 0.42
        plausible_shape = component_width <= bbox_width * 0.68 and component_height <= bbox_height * 0.82
        plausible_position = center_y <= 0.84 or center_x <= 0.4 or center_x >= 0.6
        if plausible_size and plausible_shape and plausible_position and touches_outer_extreme:
            head_candidates.append(component)

    head_profile_present = has_head_profile(binary, bbox, area)
    head_area_ratio = max((component.area / max(1, area) for component in head_candidates), default=0.0)
    if head_profile_present and not head_candidates:
        head_area_ratio = 0.02

    reasons = []
    score = 1.0
    if body_area_ratio < 0.16:
        score -= 0.34
        reasons.append("weak_body_mass")
    if body_core_ratio < 0.08:
        score -= 0.32
        reasons.append("missing_body_core")
    if not head_candidates and not head_profile_present:
        score -= 0.34
        reasons.append("no_head_or_neck_candidate")
    elif head_area_ratio < 0.012:
        score -= 0.16
        reasons.append("tiny_head_or_neck_candidate")
    if len(protrusion_components) >= 5:
        score -= 0.18
        reasons.append("many_detached_or_neighbor_shapes")
    if body_area_ratio > 0.78 and not head_candidates:
        score -= 0.14
        reasons.append("body_only_blob")

    score = round(max(0.0, min(1.0, score)), 4)
    if score < 0.46 or "missing_body_core" in reasons and "no_head_or_neck_candidate" in reasons:
        status = "reject"
    elif score < 0.72 or reasons:
        status = "review"
    else:
        status = "pass"

    return {
        "mask_anatomy_status": status,
        "mask_anatomy_score": score,
        "mask_anatomy_reasons": reasons,
        "anatomy_head_candidate_count": len(head_candidates),
        "anatomy_head_profile_present": head_profile_present,
        "anatomy_body_core_ratio": round(body_core_ratio, 4),
        "anatomy_body_area_ratio": round(body_area_ratio, 4),
        "anatomy_head_area_ratio": round(head_area_ratio, 4),
    }


def has_head_profile(mask: Image.Image, bbox: tuple[int, int, int, int], area: int) -> bool:
    x0, y0, x1, y1 = bbox
    width = max(1, x1 - x0)
    height = max(1, y1 - y0)
    pixels = mask.load()

    row_widths = []
    top_mass = 0
    top_limit = y0 + int(round(height * 0.45))
    for y in range(y0, top_limit):
        xs = [x for x in range(x0, x1) if pixels[x, y] > 127]
        row_width = (max(xs) - min(xs) + 1) if xs else 0
        row_widths.append(row_width)
        top_mass += len(xs)
    max_row_width = max(row_widths, default=0)
    narrow_head_rows = [
        value for value in row_widths if max(3, width * 0.08) <= value <= max(5, width * 0.68)
    ]
    top_head = (
        max_row_width >= width * 0.12
        and len(narrow_head_rows) >= max(2, int(round(height * 0.045)))
        and top_mass / max(1, area) >= 0.035
    )

    col_heights = []
    outer_mass = 0
    left_limit = x0 + int(round(width * 0.35))
    right_start = x1 - int(round(width * 0.35))
    for x in list(range(x0, left_limit)) + list(range(right_start, x1)):
        ys = [y for y in range(y0, y1) if pixels[x, y] > 127]
        col_height = (max(ys) - min(ys) + 1) if ys else 0
        col_heights.append(col_height)
        outer_mass += len(ys)
    max_col_height = max(col_heights, default=0)
    side_head_cols = [
        value for value in col_heights if max(3, height * 0.06) <= value <= max(5, height * 0.68)
    ]
    side_head = (
        max_col_height >= height * 0.1
        and len(side_head_cols) >= max(2, int(round(width * 0.04)))
        and outer_mass / max(1, area) >= 0.025
    )
    return top_head or side_head


def component_mask_from_binary(mask: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image:
    x0, y0, x1, y1 = bbox
    source = mask.convert("L")
    pixels = source.load()
    component = Image.new("L", source.size, 0)
    out = component.load()
    for y in range(y0, y1):
        for x in range(x0, x1):
            if pixels[x, y] > 127:
                out[x, y] = 255
    return component


def odd_kernel(value: int) -> int:
    value = max(3, value)
    return value if value % 2 else value + 1


def classify_background(image: Image.Image, mask: Image.Image) -> dict:
    source = image.convert("RGB")
    binary = mask.convert("L")
    if binary.size != source.size:
        binary = binary.resize(source.size, Image.Resampling.NEAREST)
    background_mask = binary.filter(ImageFilter.MaxFilter(odd_kernel(max(5, min(source.size) // 18))))
    pixels = source.load()
    mask_pixels = background_mask.load()

    counts = Counter()
    samples = 0
    stride = max(1, min(source.size) // 180)
    for y in range(0, source.height, stride):
        for x in range(0, source.width, stride):
            if mask_pixels[x, y] > 24:
                continue
            label = classify_background_pixel(pixels[x, y])
            counts[label] += 1
            samples += 1

    if samples < 24:
        return {
            "background_label": "unknown",
            "background_confidence": 0.0,
            "background_mix": {},
        }
    label, count = counts.most_common(1)[0]
    return {
        "background_label": label,
        "background_confidence": round(count / samples, 4),
        "background_mix": {key: round(value / samples, 4) for key, value in sorted(counts.items())},
    }


def classify_background_pixel(rgb: tuple[int, int, int]) -> str:
    r, g, b = rgb
    h, s, v = Image.new("RGB", (1, 1), rgb).convert("HSV").getpixel((0, 0))
    if v > 165 and s < 70 and b >= r - 8:
        return "sky"
    if b > r + 8 and b >= g - 20 and v > 55:
        return "water"
    if g > r * 0.88 and g > b * 0.82 and s > 35:
        return "land"
    if r > g * 0.95 and g > b * 0.78 and s > 28:
        return "land"
    if v < 62 and s < 58:
        return "shadow"
    return "mixed"


def mask_completeness_status(record: dict) -> dict:
    x0, y0, x1, y1 = record.get("source_mask_bbox") or [0, 0, 0, 0]
    width = int(record.get("source_crop_width") or 0)
    height = int(record.get("source_crop_height") or 0)
    tolerance = max(3, int(round(min(width or 1, height or 1) * 0.015)))
    edges = []
    if x0 <= tolerance:
        edges.append("left")
    if y0 <= tolerance:
        edges.append("top")
    if width and x1 >= width - tolerance:
        edges.append("right")
    if height and y1 >= height - tolerance:
        edges.append("bottom")

    reasons = []
    if edges:
        reasons.append("mask_touches_crop_edge")
    if len(edges) >= 2:
        reasons.append("mask_touches_multiple_crop_edges")
    if record.get("crop_quality_status") == "review":
        reasons.append("borderline_source_crop")

    status = "review" if reasons else "pass"
    return {
        "mask_completeness_status": status,
        "mask_completeness_reasons": reasons,
        "mask_crop_edge_sides": edges,
    }


def mask_review_status(record: dict) -> dict:
    reasons = set(record.get("mask_quality_reasons") or [])
    crop_quality = float(record.get("crop_quality_score") or 0)
    mask_quality = float(record.get("mask_quality_score") or 0)
    goose_score = float(record.get("goose_candidate_score") or 0)
    review_reasons = []

    if crop_quality < 0.72:
        review_reasons.append("borderline_source_crop")
    if record.get("mask_completeness_status") == "review":
        review_reasons.extend(record.get("mask_completeness_reasons") or [])
    if record.get("mask_anatomy_status") == "review":
        review_reasons.extend(record.get("mask_anatomy_reasons") or [])
    if mask_quality < 0.72:
        review_reasons.append("low_mask_quality")
    if goose_score < 0.35:
        review_reasons.append("low_goose_geometry_score")
    for reason in (
        "overfilled_blob_mask",
        "giant_or_noisy_patch",
        "foreground_touches_crop_edge",
        "jagged_or_shredded_mask",
        "fragmented_components",
    ):
        if reason in reasons:
            review_reasons.append(reason)

    if record.get("mask_anatomy_status") == "reject":
        review_reasons.extend(record.get("mask_anatomy_reasons") or [])
        status = "reject"
    elif "empty_mask" in reasons or mask_quality < 0.42 or goose_score < 0.18:
        status = "reject"
    elif review_reasons:
        status = "review"
    else:
        status = "pass"

    return {
        "mask_review_status": status,
        "mask_review_reasons": sorted(set(review_reasons)),
    }


def build_mask_diagnostic_sheet(output: Path, metadata: list[dict]) -> None:
    if not metadata:
        return
    columns = 3
    cell_w = 300
    image_h = 112
    label_h = 38
    header_h = 34
    per_sheet = 36
    paths = []
    for start in range(0, len(metadata), per_sheet):
        chunk = metadata[start : start + per_sheet]
        filename = "diagnostic_sheet.png" if start == 0 else f"diagnostic_sheet_{start // per_sheet + 1:03d}.png"
        path = draw_mask_diagnostic_sheet(output, filename, chunk, start, len(metadata), columns, cell_w, image_h, label_h, header_h)
        paths.append(str(path))
    (output / "diagnostic_sheets.json").write_text(json.dumps(paths, indent=2), encoding="utf-8")


def draw_mask_diagnostic_sheet(
    output: Path,
    filename: str,
    rows: list[dict],
    start_index: int,
    total: int,
    columns: int,
    cell_w: int,
    image_h: int,
    label_h: int,
    header_h: int,
) -> Path:
    sheet_rows = (len(rows) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_w, header_h + sheet_rows * (image_h + label_h)), "white")
    draw = ImageDraw.Draw(sheet)
    title_font, label_font = load_fonts()
    draw.text((10, 8), f"Crop / cutout / silhouette: {start_index + 1}-{start_index + len(rows)} of {total}", fill=(20, 24, 28), font=title_font)
    for index, item in enumerate(rows):
        x = (index % columns) * cell_w
        y = header_h + (index // columns) * (image_h + label_h)
        draw.rectangle((x, y, x + cell_w - 1, y + image_h + label_h - 1), outline=(225, 225, 225))
        previews = [
            Image.open(item["crop_path"]).convert("RGBA"),
            Image.open(item["cutout_path"]).convert("RGBA"),
            Image.open(item["silhouette_path"]).convert("RGBA"),
        ]
        slot_w = cell_w // 3
        for slot, preview in enumerate(previews):
            preview.thumbnail((slot_w - 8, image_h - 8), Image.Resampling.LANCZOS)
            tile = Image.new("RGBA", (slot_w, image_h), (255, 255, 255, 255))
            tile.alpha_composite(preview, ((slot_w - preview.width) // 2, (image_h - preview.height) // 2))
            sheet.paste(tile.convert("RGB"), (x + slot * slot_w, y))
        label = (
            f"{item['id']} {item.get('mask_review_status', 'pass')} "
            f"q={float(item.get('mask_quality_score') or 0):.2f}"
        )
        draw.text((x + 6, y + image_h + 5), label[:42], fill=(48, 54, 60), font=label_font)
        reasons = ",".join((item.get("mask_quality_reasons") or item.get("goose_candidate_reasons") or [])[:2])
        draw.text((x + 6, y + image_h + 21), reasons[:42], fill=(80, 86, 92), font=label_font)
    path = output / filename
    sheet.save(path)
    return path


def load_fonts():
    try:
        return (
            ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 17),
            ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 11),
        )
    except OSError:
        return ImageFont.load_default(), ImageFont.load_default()


if __name__ == "__main__":
    main()
