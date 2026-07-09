#!/usr/bin/env python3
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import random
from pathlib import Path

from PIL import Image, ImageOps

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small CNN for goose anatomy, background, and part boxes.")
    parser.add_argument("--batch", action="append", default=None)
    parser.add_argument("--crop-metadata", action="append", default=None)
    parser.add_argument("--no-crops", action="store_true", help="Do not include labels saved against crop-only items.")
    parser.add_argument("--labels", default="labels/mask_labels.jsonl")
    parser.add_argument("--output", default="labels/goose_part_cnn.pt")
    parser.add_argument("--report", default="reports/part_classifier.md")
    parser.add_argument("--checkpoint", default=None, help="Existing checkpoint to apply without retraining.")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--image-size", type=int, default=160)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    rows = load_rows(
        [Path(path) for path in (args.batch or DEFAULT_BATCHES)],
        crop_metadata=[] if args.no_crops else [Path(path) for path in (args.crop_metadata or DEFAULT_CROP_METADATA)],
    )
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model = GoosePartCNN(
            anatomy_classes=len(checkpoint["anatomy_labels"]),
            background_classes=len(checkpoint["background_labels"]),
            part_count=len(checkpoint["part_labels"]),
        ).to(device)
        model.load_state_dict(checkpoint["state_dict"])
        apply_model(model, rows, Path(args.checkpoint), image_size=int(checkpoint["image_size"]), device=device)
        return

    labels = load_labels(Path(args.labels))
    examples = build_examples(rows, labels)
    if len(examples) < 20:
        raise SystemExit("Need at least 20 labeled examples.")

    train_examples, val_examples = split_examples(examples, seed=args.seed)
    train_ds = GoosePartDataset(train_examples, image_size=args.image_size, augment=True)
    val_ds = GoosePartDataset(val_examples, image_size=args.image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = GoosePartCNN(
        anatomy_classes=len(ANATOMY_LABELS),
        background_classes=len(BACKGROUND_LABELS),
        part_count=len(PART_LABELS),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.012)
    best_state = None
    best_score = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        metrics = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4), **round_metrics(metrics)})
        score = metrics["anatomy_accuracy"] + metrics["part_presence_f1"] + metrics["mean_box_iou"]
        if score > best_score:
            best_score = score
            best_state = {key: value.cpu() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:03d} loss={train_loss:.3f} anatomy={metrics['anatomy_accuracy']:.3f} parts={metrics['part_presence_f1']:.3f} box_iou={metrics['mean_box_iou']:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    final_metrics = evaluate(model, val_loader, device)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "schema": "goose-part-cnn-v1",
        "image_size": args.image_size,
        "anatomy_labels": ANATOMY_LABELS,
        "background_labels": BACKGROUND_LABELS,
        "part_labels": PART_LABELS,
        "state_dict": model.state_dict(),
        "history": history,
        "final_metrics": round_metrics(final_metrics),
        "label_counts": dict(Counter(example["anatomy_label"] for example in examples)),
        "background_counts": dict(Counter(example["background_label"] for example in examples)),
        "part_counts": dict(Counter(part for example in examples for part in example["part_boxes"])),
    }
    torch.save(checkpoint, output)
    write_report(Path(args.report), checkpoint, train_examples, val_examples)
    print(f"Wrote {output}")
    print(f"Wrote {args.report}")

    if args.apply:
        apply_model(model, rows, output, image_size=args.image_size, device=device)


def load_labels(path: Path) -> dict[str, dict]:
    latest = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        latest[row["item_key"]] = row
    return latest


def load_rows(batches: list[Path], crop_metadata: list[Path] | None = None) -> dict[str, dict]:
    rows = {}
    crop_lookup = load_crop_lookup(crop_metadata)
    for batch in batches:
        metadata_path = batch / "metadata.json"
        if not metadata_path.exists():
            continue
        batch_name = str(batch)
        for row in json.loads(metadata_path.read_text(encoding="utf-8")):
            item = dict(row)
            item["batch"] = batch_name
            item["item_key"] = f"{batch_name}:{item.get('id')}"
            rows[item["item_key"]] = item
        rejected_path = batch / "rejected.json"
        if rejected_path.exists():
            for rejected in json.loads(rejected_path.read_text(encoding="utf-8")):
                crop_id = rejected.get("crop_id")
                crop = dict(crop_lookup.get(crop_id, {}))
                if not crop:
                    continue
                crop["id"] = crop_id
                crop["batch"] = batch_name
                crop["item_kind"] = "mask_reject"
                crop["rejected_reason"] = rejected.get("reason")
                crop["item_key"] = f"{batch_name}:rejected:{crop_id}"
                rows[crop["item_key"]] = crop
    for metadata_path in crop_metadata or []:
        if not metadata_path.exists():
            continue
        batch_name = str(metadata_path.parent)
        for crop in json.loads(metadata_path.read_text(encoding="utf-8")):
            item = dict(crop)
            item["batch"] = batch_name
            item["item_kind"] = "crop"
            item["item_key"] = f"{batch_name}:{item.get('id')}"
            rows.setdefault(item["item_key"], item)
    return rows


def load_crop_lookup(paths: list[Path] | None) -> dict[str, dict]:
    lookup = {}
    for path in paths or []:
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row.get("id"):
                lookup.setdefault(row["id"], row)
    return lookup


def build_examples(rows: dict[str, dict], labels: dict[str, dict]) -> list[dict]:
    examples = []
    for item_key, label in labels.items():
        row = rows.get(item_key)
        if not row or not row.get("crop_path"):
            continue
        anatomy = label.get("anatomy_label") or "unclear"
        if anatomy not in ANATOMY_LABELS:
            continue
        background = label.get("background_label") or "unknown"
        if background not in BACKGROUND_LABELS:
            background = "unknown"
        examples.append(
            {
                "item_key": item_key,
                "crop_path": row["crop_path"],
                "anatomy_label": anatomy,
                "background_label": background,
                "part_boxes": normalize_boxes(label.get("part_boxes") or {}),
            }
        )
    return examples


def normalize_boxes(raw: dict) -> dict[str, list[float]]:
    boxes = {}
    if not isinstance(raw, dict):
        return boxes
    for part in PART_LABELS:
        part_boxes = normalize_box_list(raw.get(part))
        if part_boxes:
            boxes[part] = union_boxes(part_boxes)
    return boxes


def normalize_box_list(raw) -> list[list[float]]:
    if isinstance(raw, list) and len(raw) == 4 and not any(isinstance(item, list) for item in raw):
        raw = [raw]
    if not isinstance(raw, list):
        return []
    boxes = []
    for box in raw:
        if isinstance(box, list) and len(box) == 4 and box[2] > 0 and box[3] > 0:
            boxes.append([float(value) for value in box])
    return boxes


def union_boxes(boxes: list[list[float]]) -> list[float]:
    x0 = min(box[0] for box in boxes)
    y0 = min(box[1] for box in boxes)
    x1 = max(box[0] + box[2] for box in boxes)
    y1 = max(box[1] + box[3] for box in boxes)
    return [x0, y0, x1 - x0, y1 - y0]


def split_examples(examples: list[dict], seed: int) -> tuple[list[dict], list[dict]]:
    grouped = defaultdict(list)
    for example in examples:
        grouped[example["anatomy_label"]].append(example)
    rng = random.Random(seed)
    train = []
    val = []
    for rows in grouped.values():
        rng.shuffle(rows)
        count = max(1, round(len(rows) * 0.22)) if len(rows) >= 4 else 1
        val.extend(rows[:count])
        train.extend(rows[count:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


class GoosePartDataset(Dataset):
    def __init__(self, examples: list[dict], image_size: int, augment: bool) -> None:
        self.examples = examples
        ops = [
            transforms.Resize((image_size, image_size)),
        ]
        if augment:
            ops.extend(
                [
                    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
                    transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)], p=0.12),
                ]
            )
        ops.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        self.transform = transforms.Compose(ops)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict:
        example = self.examples[index]
        image = ImageOps.exif_transpose(Image.open(example["crop_path"])).convert("RGB")
        width, height = image.size
        part_present = torch.zeros(len(PART_LABELS), dtype=torch.float32)
        part_boxes = torch.zeros(len(PART_LABELS), 4, dtype=torch.float32)
        for part_index, part in enumerate(PART_LABELS):
            box = example["part_boxes"].get(part)
            if not box:
                continue
            x, y, box_width, box_height = box
            part_present[part_index] = 1.0
            part_boxes[part_index] = torch.tensor(
                [
                    clamp01(x / width),
                    clamp01(y / height),
                    clamp01((x + box_width) / width),
                    clamp01((y + box_height) / height),
                ],
                dtype=torch.float32,
            )
        return {
            "image": self.transform(image),
            "anatomy": torch.tensor(ANATOMY_LABELS.index(example["anatomy_label"]), dtype=torch.long),
            "background": torch.tensor(BACKGROUND_LABELS.index(example["background_label"]), dtype=torch.long),
            "part_present": part_present,
            "part_boxes": part_boxes,
        }


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


class GoosePartCNN(nn.Module):
    def __init__(self, anatomy_classes: int, background_classes: int, part_count: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            block(3, 24),
            nn.MaxPool2d(2),
            block(24, 48),
            nn.MaxPool2d(2),
            block(48, 96),
            nn.MaxPool2d(2),
            block(96, 128),
            nn.MaxPool2d(2),
            block(128, 192),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.shared = nn.Sequential(nn.Dropout(0.22), nn.Linear(192, 192), nn.ReLU(inplace=True))
        self.anatomy = nn.Linear(192, anatomy_classes)
        self.background = nn.Linear(192, background_classes)
        self.part_present = nn.Linear(192, part_count)
        self.part_boxes = nn.Linear(192, part_count * 4)

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        x = self.shared(self.features(image))
        return {
            "anatomy": self.anatomy(x),
            "background": self.background(x),
            "part_present": self.part_present(x),
            "part_boxes": torch.sigmoid(self.part_boxes(x)).view(image.shape[0], len(PART_LABELS), 4),
        }


def block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def train_one_epoch(model, loader, optimizer, device: str) -> float:
    model.train()
    total = 0.0
    for batch_data in loader:
        batch_data = to_device(batch_data, device)
        output = model(batch_data["image"])
        loss = compute_loss(output, batch_data)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += float(loss.item()) * batch_data["image"].shape[0]
    return total / max(1, len(loader.dataset))


def compute_loss(output: dict, target: dict) -> torch.Tensor:
    anatomy_loss = nn.functional.cross_entropy(output["anatomy"], target["anatomy"])
    background_loss = nn.functional.cross_entropy(output["background"], target["background"])
    presence_loss = nn.functional.binary_cross_entropy_with_logits(output["part_present"], target["part_present"])
    present = target["part_present"].unsqueeze(-1)
    box_loss = nn.functional.smooth_l1_loss(output["part_boxes"] * present, target["part_boxes"] * present, reduction="sum")
    box_loss = box_loss / torch.clamp(present.sum() * 4, min=1.0)
    return anatomy_loss + 0.55 * background_loss + 0.85 * presence_loss + 1.4 * box_loss


def evaluate(model, loader, device: str) -> dict[str, float]:
    model.eval()
    anatomy_correct = background_correct = total = 0
    part_tp = part_fp = part_fn = 0
    ious = []
    with torch.no_grad():
        for batch_data in loader:
            batch_data = to_device(batch_data, device)
            output = model(batch_data["image"])
            anatomy_pred = output["anatomy"].argmax(dim=1)
            background_pred = output["background"].argmax(dim=1)
            anatomy_correct += int((anatomy_pred == batch_data["anatomy"]).sum().item())
            background_correct += int((background_pred == batch_data["background"]).sum().item())
            total += int(batch_data["image"].shape[0])

            part_pred = torch.sigmoid(output["part_present"]) >= 0.5
            part_true = batch_data["part_present"] >= 0.5
            part_tp += int((part_pred & part_true).sum().item())
            part_fp += int((part_pred & ~part_true).sum().item())
            part_fn += int((~part_pred & part_true).sum().item())
            for pred_box, true_box, present in zip(output["part_boxes"].cpu(), batch_data["part_boxes"].cpu(), batch_data["part_present"].cpu()):
                for part_index in range(len(PART_LABELS)):
                    if present[part_index] > 0.5:
                        ious.append(box_iou(pred_box[part_index].tolist(), true_box[part_index].tolist()))

    precision = part_tp / max(1, part_tp + part_fp)
    recall = part_tp / max(1, part_tp + part_fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "anatomy_accuracy": anatomy_correct / max(1, total),
        "background_accuracy": background_correct / max(1, total),
        "part_presence_precision": precision,
        "part_presence_recall": recall,
        "part_presence_f1": f1,
        "mean_box_iou": sum(ious) / max(1, len(ious)),
        "val_examples": total,
    }


def box_iou(left: list[float], right: list[float]) -> float:
    lx0, ly0, lx1, ly1 = left
    rx0, ry0, rx1, ry1 = right
    ix0 = max(lx0, rx0)
    iy0 = max(ly0, ry0)
    ix1 = min(lx1, rx1)
    iy1 = min(ly1, ry1)
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    left_area = max(0.0, lx1 - lx0) * max(0.0, ly1 - ly0)
    right_area = max(0.0, rx1 - rx0) * max(0.0, ry1 - ry0)
    return intersection / max(1e-9, left_area + right_area - intersection)


def to_device(batch_data: dict, device: str) -> dict:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch_data.items()}


def round_metrics(metrics: dict) -> dict:
    return {key: round(value, 4) if isinstance(value, float) else value for key, value in metrics.items()}


def write_report(path: Path, checkpoint: dict, train_examples: list[dict], val_examples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Goose Part CNN",
        "",
        "A compact CNN trained from manual anatomy labels and head/body/legs boxes.",
        "",
        f"- Train examples: {len(train_examples)}",
        f"- Validation examples: {len(val_examples)}",
        f"- Image size: {checkpoint['image_size']}",
        f"- Anatomy labels: {checkpoint['label_counts']}",
        f"- Background labels: {checkpoint['background_counts']}",
        f"- Part box counts: {checkpoint['part_counts']}",
        "",
        "## Validation",
        "",
    ]
    for key, value in checkpoint["final_metrics"].items():
        lines.append(f"- `{key}`: {value}")
    lines.extend(
        [
            "",
            "## Outputs",
            "",
            "- anatomy class",
            "- background class",
            "- part presence for head/body/legs",
            "- normalized part boxes for head/body/legs",
            "",
            "This is the first real part model. With only about 200 labels, treat it as a bootstrapping classifier for triage and pre-labeling rather than a final detector.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def apply_model(model: nn.Module, rows: dict[str, dict], output_path: Path, image_size: int, device: str) -> None:
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    grouped = defaultdict(list)
    for item_key, row in rows.items():
        grouped[row["batch"]].append((item_key, row))
    for batch, entries in grouped.items():
        metadata_path = Path(batch) / "metadata.json"
        current_rows = {f"{batch}:{row.get('id')}": row for row in json.loads(metadata_path.read_text(encoding="utf-8"))}
        for item_key, row in entries:
            if item_key not in current_rows or not row.get("crop_path"):
                continue
            image = ImageOps.exif_transpose(Image.open(row["crop_path"])).convert("RGB")
            width, height = image.size
            tensor = transform(image).unsqueeze(0).to(device)
            with torch.no_grad():
                output = model(tensor)
            anatomy_probs = torch.softmax(output["anatomy"], dim=1)[0].cpu()
            background_probs = torch.softmax(output["background"], dim=1)[0].cpu()
            part_probs = torch.sigmoid(output["part_present"])[0].cpu()
            part_boxes = output["part_boxes"][0].cpu()
            target = current_rows[item_key]
            anatomy_index = int(anatomy_probs.argmax().item())
            background_index = int(background_probs.argmax().item())
            target["cnn_anatomy_label"] = ANATOMY_LABELS[anatomy_index]
            target["cnn_anatomy_confidence"] = round(float(anatomy_probs[anatomy_index]), 4)
            target["cnn_background_label"] = BACKGROUND_LABELS[background_index]
            target["cnn_background_confidence"] = round(float(background_probs[background_index]), 4)
            target["cnn_part_presence"] = {part: round(float(part_probs[index]), 4) for index, part in enumerate(PART_LABELS)}
            target["cnn_part_boxes"] = {
                part: denormalize_box(part_boxes[index].tolist(), width, height)
                for index, part in enumerate(PART_LABELS)
                if float(part_probs[index]) >= 0.35
            }
            target["cnn_model_path"] = str(output_path)
        metadata_path.write_text(json.dumps(list(current_rows.values()), indent=2), encoding="utf-8")
        summary_path = Path(batch) / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
        summary["cnn_anatomy_label_counts"] = dict(Counter(row.get("cnn_anatomy_label") for row in current_rows.values()))
        summary["cnn_background_label_counts"] = dict(Counter(row.get("cnn_background_label") for row in current_rows.values()))
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Updated {metadata_path}")


def denormalize_box(box: list[float], width: int, height: int) -> list[int]:
    x0, y0, x1, y1 = box
    x = round(clamp01(x0) * width)
    y = round(clamp01(y0) * height)
    x2 = round(clamp01(x1) * width)
    y2 = round(clamp01(y1) * height)
    return [x, y, max(1, x2 - x), max(1, y2 - y)]


if __name__ == "__main__":
    main()
