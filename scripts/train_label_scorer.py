#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from PIL import Image, ImageOps


DEFAULT_BATCHES = ("data/masks_v2_pass100", "data/masks_v2_pass100_b", "data/masks_v2_pass100_c")
GOOD_LABELS = ("full_goose_good", "good_multi_goose")
NUMERIC_KEYS = (
    "crop_quality_score",
    "mask_quality_score",
    "goose_candidate_score",
    "mask_anatomy_score",
    "anatomy_head_candidate_count",
    "anatomy_head_profile_present",
    "anatomy_body_core_ratio",
    "anatomy_body_area_ratio",
    "anatomy_head_area_ratio",
    "component_area",
    "solidity",
    "curvature_score",
    "thinness_score",
    "boldness_score",
    "aspect_ratio",
    "bbox_width_ratio",
    "bbox_height_ratio",
    "fill_ratio",
    "mask_component_count",
    "mask_largest_component_ratio",
    "mask_crop_edge_contact_ratio",
    "mask_padding_balance",
    "mask_patchiness_score",
    "mask_edge_density",
    "bbox_area_ratio",
    "border_contact_ratio",
)
ARRAY_KEYS = (
    "grid_3x3",
    "grid_5x7",
    "projection_x",
    "projection_y",
    "horizontal_run_signature",
    "vertical_run_signature",
    "diagonal_grid_signature",
    "diagonal_band_signature",
    "corner_balance",
)
CAT_KEYS = ("mask_review_status", "mask_completeness_status", "mask_anatomy_status", "background_label")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small label-based usable-goose scorer.")
    parser.add_argument("--batch", action="append", default=None)
    parser.add_argument("--labels", default="labels/mask_labels.jsonl")
    parser.add_argument("--model", default="labels/goose_label_model.json")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--neighbors", type=int, default=1)
    parser.add_argument("--apply", action="store_true", help="Write label_model_* fields back to batch metadata.")
    args = parser.parse_args()

    batches = [Path(path) for path in (args.batch or DEFAULT_BATCHES)]
    labels = load_labels(Path(args.labels))
    rows = load_rows(batches)
    labeled_rows = [row for row in rows if row["item_key"] in labels]
    if not labeled_rows:
        raise SystemExit("No labeled rows found.")

    vocab = build_vocab(rows)
    examples = []
    for row in labeled_rows:
        label = labels[row["item_key"]]
        examples.append(
            {
                "item_key": row["item_key"],
                "id": row.get("id"),
                "batch": row.get("batch"),
                "anatomy_label": label.get("anatomy_label"),
                "background_label": label.get("background_label"),
                "is_good": is_valid_mask_label(label),
                "features": feature_vector(row, vocab),
            }
        )
    scaler = build_scaler([example["features"] for example in examples])
    for example in examples:
        example["features"] = scale_vector(example["features"], scaler)

    model = {
        "schema": "goose-anatomy-label-knn-v1",
        "good_labels": list(GOOD_LABELS),
        "threshold": args.threshold,
        "neighbors": args.neighbors,
        "numeric_keys": list(NUMERIC_KEYS),
        "array_keys": list(ARRAY_KEYS),
        "cat_keys": list(CAT_KEYS),
        "vocab": vocab,
        "scaler": scaler,
        "label_counts": dict(Counter(example["anatomy_label"] for example in examples)),
        "background_counts": dict(Counter(example["background_label"] or "" for example in examples)),
        "evaluation": evaluate_examples(examples, k=args.neighbors, threshold=args.threshold),
        "examples": examples,
    }
    model_path = Path(args.model)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print_summary(model)
    print(f"Wrote {model_path}")

    if args.apply:
        apply_model_to_batches(model, batches)


def load_labels(path: Path) -> dict[str, dict]:
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        latest[row["item_key"]] = row
    return latest


def is_valid_mask_label(label: dict) -> bool:
    return label.get("anatomy_label") in GOOD_LABELS and "includes_background" not in (label.get("mask_issues") or [])


def load_rows(batches: list[Path]) -> list[dict]:
    rows = []
    for batch in batches:
        metadata_path = batch / "metadata.json"
        for row in json.loads(metadata_path.read_text(encoding="utf-8")):
            item = dict(row)
            item["batch"] = str(batch)
            item["item_key"] = f"{batch}:{item.get('id')}"
            rows.append(item)
    return rows


def build_vocab(rows: list[dict]) -> dict[str, list[str]]:
    return {key: sorted({str(row.get(key) or "") for row in rows}) for key in CAT_KEYS}


def feature_vector(row: dict, vocab: dict[str, list[str]]) -> list[float]:
    features = []
    for key in NUMERIC_KEYS:
        features.append(number(row.get(key)))
    for key in ARRAY_KEYS:
        features.extend(number(value) for value in row.get(key) or [])
    for key in CAT_KEYS:
        value = str(row.get(key) or "")
        features.extend(1.0 if value == option else 0.0 for option in vocab[key])
    features.extend(mask_thumbnail(row.get("mask_path")))
    return features


def build_scaler(vectors: list[list[float]]) -> dict:
    length = max((len(vector) for vector in vectors), default=0)
    means = []
    scales = []
    for index in range(length):
        values = [vector[index] if index < len(vector) else 0.0 for vector in vectors]
        mean = sum(values) / max(1, len(values))
        variance = sum((value - mean) ** 2 for value in values) / max(1, len(values))
        scale = math.sqrt(variance)
        means.append(round(mean, 8))
        scales.append(round(scale if scale >= 1e-8 else 1.0, 8))
    return {"mean": means, "scale": scales}


def scale_vector(vector: list[float], scaler: dict) -> list[float]:
    means = scaler["mean"]
    scales = scaler["scale"]
    scaled = []
    for index, mean in enumerate(means):
        value = vector[index] if index < len(vector) else 0.0
        scaled.append((value - mean) / scales[index])
    return scaled


def number(value) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(result):
        return 0.0
    return result


def mask_thumbnail(path: str | None, size: int = 24) -> list[float]:
    if not path:
        return [0.0] * (size * size)
    image = Image.open(path).convert("L")
    image = ImageOps.contain(image, (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), 0)
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return [pixel / 255.0 for pixel in canvas.getdata()]


def evaluate_examples(examples: list[dict], k: int, threshold: float) -> dict:
    probabilities = []
    for index, example in enumerate(examples):
        train = examples[:index] + examples[index + 1 :]
        probabilities.append(predict_probability(example["features"], train, k=k))
    return metrics(examples, probabilities, threshold)


def predict_probability(features: list[float], examples: list[dict], k: int) -> float:
    if not examples:
        return 0.0
    distances = []
    for example in examples:
        distances.append((squared_distance(features, example["features"]), example))
    nearest = [example for _, example in sorted(distances, key=lambda item: item[0])[: max(1, k)]]
    return sum(1.0 if example["is_good"] else 0.0 for example in nearest) / len(nearest)


def squared_distance(left: list[float], right: list[float]) -> float:
    length = min(len(left), len(right))
    return sum((left[index] - right[index]) ** 2 for index in range(length))


def metrics(examples: list[dict], probabilities: list[float], threshold: float) -> dict:
    counts = Counter()
    by_label = {}
    for example, probability in zip(examples, probabilities):
        predicted_good = probability >= threshold
        actual_good = bool(example["is_good"])
        if predicted_good and actual_good:
            counts["true_pass"] += 1
        elif predicted_good and not actual_good:
            counts["false_pass"] += 1
        elif not predicted_good and actual_good:
            counts["false_review"] += 1
        else:
            counts["true_review"] += 1
        by_label.setdefault(example["anatomy_label"], []).append(probability)

    true_pass = counts["true_pass"]
    false_pass = counts["false_pass"]
    false_review = counts["false_review"]
    precision = true_pass / max(1, true_pass + false_pass)
    recall = true_pass / max(1, true_pass + false_review)
    label_means = {
        label: round(sum(values) / len(values), 4)
        for label, values in sorted(by_label.items())
        if values
    }
    return {
        **dict(counts),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "review_count": counts["true_review"] + counts["false_review"],
        "pass_count": counts["true_pass"] + counts["false_pass"],
        "mean_probability_by_label": label_means,
    }


def print_summary(model: dict) -> None:
    print("Labels:", model["label_counts"])
    print("Backgrounds:", model["background_counts"])
    print("Leave-one-out evaluation:", model["evaluation"])


def apply_model_to_batches(model: dict, batches: list[Path]) -> None:
    examples = model["examples"]
    threshold = float(model["threshold"])
    k = int(model["neighbors"])
    vocab = model["vocab"]
    for batch in batches:
        metadata_path = batch / "metadata.json"
        rows = json.loads(metadata_path.read_text(encoding="utf-8"))
        for row in rows:
            item = dict(row)
            item["batch"] = str(batch)
            item["item_key"] = f"{batch}:{item.get('id')}"
            probability = predict_probability(scale_vector(feature_vector(item, vocab), model["scaler"]), examples, k=k)
            row["label_model_good_probability"] = round(probability, 4)
            row["label_model_status"] = "pass" if probability >= threshold else "review"
            row["label_model_threshold"] = threshold
        metadata_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        features_path = batch / "features.json"
        if features_path.exists():
            features_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        update_summary(batch, rows)
        print(f"Updated {metadata_path}")


def update_summary(batch: Path, rows: list[dict]) -> None:
    summary_path = batch / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["label_model_status_counts"] = dict(Counter(row.get("label_model_status") for row in rows))
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
