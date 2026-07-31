#!/usr/bin/env python3
"""Classify per-finger cadence cycles from full range-by-time echo images."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from render_echo_profiles import (
    HAND_BIN_END,
    HAND_BIN_START,
    EchoCapture,
    capture_condition,
    discover_metadata,
    process_capture,
)


FINGERS = ("thumb", "index", "pinky")
PHASE_BINS = 96
GROUP_COUNT = 6


@dataclass
class ImageDataset:
    labels: np.ndarray
    groups: np.ndarray
    magnitude: np.ndarray
    differential: np.ndarray
    phase: np.ndarray
    phase_differential: np.ndarray


def interpolate_image(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(query, times, values[:, column]) for column in range(values.shape[1])])


def cycle_images(
    capture: EchoCapture,
    common_mode: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    target = 1.0
    period = 1 / target
    hand = capture.complex_profile[:, HAND_BIN_START:HAND_BIN_END]
    direct = capture.complex_profile[:, [0]]
    log_magnitude = 20 * np.log10(np.abs(hand) + 1e-12)
    log_magnitude -= 20 * np.log10(np.abs(direct) + 1e-12)
    log_magnitude = median_filter(log_magnitude, size=(3, 1), mode="nearest")
    if common_mode:
        log_magnitude -= np.mean(log_magnitude, axis=1, keepdims=True)
    log_magnitude -= np.median(log_magnitude, axis=0, keepdims=True)
    differential = np.diff(log_magnitude, axis=0, prepend=log_magnitude[:1])

    relative_phase = np.angle(hand * np.conj(direct))
    phase = np.unwrap(relative_phase, axis=0)
    centered_time = capture.times - np.mean(capture.times)
    denominator = np.sum(centered_time * centered_time) + 1e-18
    slope = np.sum(centered_time[:, None] * phase, axis=0) / denominator
    phase -= centered_time[:, None] * slope[None, :]
    phase = median_filter(phase, size=(3, 1), mode="nearest")
    if common_mode:
        phase -= np.mean(phase, axis=1, keepdims=True)
    phase -= np.median(phase, axis=0, keepdims=True)
    phase_differential = np.diff(phase, axis=0, prepend=phase[:1])

    magnitude_images = []
    differential_images = []
    phase_images = []
    phase_differential_images = []
    groups = []
    for marker in capture.marker_times:
        start = marker - period / 2
        end = marker + period / 2
        if start < capture.times[0] or end > capture.times[-1]:
            continue
        query = np.linspace(start, end, PHASE_BINS, endpoint=False)
        magnitude_images.append(interpolate_image(capture.times, log_magnitude, query))
        differential_images.append(interpolate_image(capture.times, differential, query))
        phase_images.append(interpolate_image(capture.times, phase, query))
        phase_differential_images.append(
            interpolate_image(capture.times, phase_differential, query)
        )
        group = min(GROUP_COUNT - 1, int(GROUP_COUNT * marker / capture.times[-1]))
        groups.append(group)
    return (
        np.asarray(magnitude_images, dtype=np.float32),
        np.asarray(differential_images, dtype=np.float32),
        np.asarray(phase_images, dtype=np.float32),
        np.asarray(phase_differential_images, dtype=np.float32),
        np.asarray(groups, dtype=int),
    )


def build_dataset(
    captures: dict[str, EchoCapture], common_mode: bool = False
) -> ImageDataset:
    labels = []
    groups = []
    magnitudes = []
    differentials = []
    phases = []
    phase_differentials = []
    for finger in FINGERS:
        magnitude, differential, phase, phase_differential, capture_groups = cycle_images(
            captures[finger], common_mode=common_mode
        )
        labels.extend([finger] * len(magnitude))
        groups.extend(capture_groups)
        magnitudes.append(magnitude)
        differentials.append(differential)
        phases.append(phase)
        phase_differentials.append(phase_differential)
    return ImageDataset(
        labels=np.asarray(labels),
        groups=np.asarray(groups),
        magnitude=np.concatenate(magnitudes),
        differential=np.concatenate(differentials),
        phase=np.concatenate(phases),
        phase_differential=np.concatenate(phase_differentials),
    )


def representation(dataset: ImageDataset, name: str) -> np.ndarray:
    if name == "magnitude+differential":
        return np.stack([dataset.magnitude, dataset.differential], axis=1)
    if name == "phase-level":
        return dataset.phase[:, None]
    if name == "phase-differential":
        return dataset.phase_differential[:, None]
    if name == "fused":
        return np.stack([dataset.magnitude, dataset.differential, dataset.phase], axis=1)
    if name == "fused-dynamics":
        return np.stack([dataset.differential, dataset.phase_differential], axis=1)
    if name == "fused-dynamics-far":
        images = np.stack([dataset.differential, dataset.phase_differential], axis=1)
        images[:, :, :24 - HAND_BIN_START, :] = 0
        return images
    raise ValueError(name)


def classifier() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=29,
        n_jobs=-1,
    )


def cross_validated_predictions(
    flat: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> np.ndarray:
    predictions = np.empty_like(labels)
    logo = LeaveOneGroupOut()
    for train, test in logo.split(flat, labels, groups):
        model = classifier()
        model.fit(flat[train], labels[train])
        predictions[test] = model.predict(flat[test])
    return predictions


def evaluate(dataset: ImageDataset, name: str) -> tuple[dict, np.ndarray, np.ndarray]:
    images = representation(dataset, name)
    flat = images.reshape(len(images), -1)
    predictions = cross_validated_predictions(flat, dataset.labels, dataset.groups)
    rng = np.random.default_rng(73029)
    shuffled_labels = dataset.labels.copy()
    for group in np.unique(dataset.groups):
        selected = np.flatnonzero(dataset.groups == group)
        shuffled_labels[selected] = rng.permutation(shuffled_labels[selected])
    shuffled_predictions = cross_validated_predictions(flat, shuffled_labels, dataset.groups)
    labels = list(FINGERS)
    matrix = confusion_matrix(dataset.labels, predictions, labels=labels)
    accuracy = float(accuracy_score(dataset.labels, predictions))
    model = classifier()
    model.fit(flat, dataset.labels)
    importance = model.feature_importances_.reshape(images.shape[1:])
    correct = int(np.sum(predictions == dataset.labels))
    p_value = float(
        binomtest(correct, len(predictions), 1 / len(FINGERS), alternative="greater").pvalue
    )
    result = {
        "representation": name,
        "cycles": len(predictions),
        "accuracy": accuracy,
        "macro_f1": float(f1_score(dataset.labels, predictions, labels=labels, average="macro")),
        "shuffled_label_accuracy": float(
            accuracy_score(shuffled_labels, shuffled_predictions)
        ),
        "chance_p": p_value,
        **{
            f"{finger}_f1": float(
                f1_score(dataset.labels, predictions, labels=[finger], average="macro")
            )
            for finger in FINGERS
        },
    }
    return result, matrix, importance


def plot_results(
    results: list[dict],
    matrices: dict[str, np.ndarray],
    importances: dict[str, np.ndarray],
    path: Path,
) -> None:
    figure, axes = plt.subplots(len(results), 2, figsize=(12, 4 * len(results)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row, result in enumerate(results):
        name = result["representation"]
        matrix = matrices[name]
        image = axes[row, 0].imshow(matrix, cmap="Blues")
        axes[row, 0].set_xticks(range(len(FINGERS)), FINGERS)
        axes[row, 0].set_yticks(range(len(FINGERS)), FINGERS)
        axes[row, 0].set_xlabel("Predicted")
        axes[row, 0].set_ylabel("True")
        axes[row, 0].set_title(
            f"{name}: accuracy {result['accuracy']:.3f}; "
            f"shuffled {result['shuffled_label_accuracy']:.3f}"
        )
        for y in range(len(FINGERS)):
            for x in range(len(FINGERS)):
                axes[row, 0].text(x, y, str(matrix[y, x]), ha="center", va="center")
        figure.colorbar(image, ax=axes[row, 0], shrink=0.8)

        contribution = np.sum(importances[name], axis=0)
        contribution /= np.sum(contribution) + 1e-18
        image = axes[row, 1].imshow(
            contribution,
            origin="lower",
            aspect="auto",
            extent=(0, 1, HAND_BIN_START, HAND_BIN_END - 1),
            cmap="viridis",
        )
        axes[row, 1].set_xlabel("Cadence-cycle phase")
        axes[row, 1].set_ylabel("Direct-relative range bin")
        axes[row, 1].set_title(f"{name}: summed pixel importance")
        figure.colorbar(image, ax=axes[row, 1], label="fraction of importance", shrink=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def contribution_rows(importances: dict[str, np.ndarray]) -> pd.DataFrame:
    rows = []
    for name, importance in importances.items():
        contribution = np.sum(importance, axis=0)
        total = np.sum(contribution) + 1e-18
        by_bin = np.sum(contribution, axis=1) / total
        by_frame = np.sum(contribution, axis=0) / total
        for index in np.argsort(by_bin)[-8:][::-1]:
            rows.append({
                "representation": name,
                "dimension": "range_bin",
                "index": int(HAND_BIN_START + index),
                "cycle_phase": np.nan,
                "importance_fraction": float(by_bin[index]),
            })
        for index in np.argsort(by_frame)[-8:][::-1]:
            rows.append({
                "representation": name,
                "dimension": "frame",
                "index": int(index),
                "cycle_phase": float(index / PHASE_BINS),
                "importance_fraction": float(by_frame[index]),
            })
    return pd.DataFrame(rows)


def write_report(
    results: list[dict], contribution: pd.DataFrame, path: Path, common_mode: bool
) -> None:
    lines = [
        "# Full range-by-time per-finger classification",
        "",
        "Each sample is one IMU-phase-aligned cadence cycle rendered as 43 direct-path-relative range bins by 96 time frames. Magnitude is direct-path-normalized, three-frame median-filtered, and session-baseline-subtracted. "
        + ("The per-frame mean across range bins is also removed from magnitude and direct-referenced phase. " if common_mode else "")
        + "Cross-validation leaves out one contiguous sixth of time from every finger capture.",
        "",
        "| Representation | Cycles | Accuracy | Shuffled-label accuracy | Macro F1 | Thumb F1 | Index F1 | Pinky F1 | Chance p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['representation']} | {result['cycles']} | {result['accuracy']:.3f} | "
            f"{result['shuffled_label_accuracy']:.3f} | "
            f"{result['macro_f1']:.3f} | {result['thumb_f1']:.3f} | {result['index_f1']:.3f} | "
            f"{result['pinky_f1']:.3f} | {result['chance_p']:.3g} |"
        )
    best = max(results, key=lambda item: item["accuracy"])
    best_rows = contribution[contribution.representation == best["representation"]]
    bins = best_rows[best_rows.dimension == "range_bin"]
    frames = best_rows[best_rows.dimension == "frame"]
    lines.extend([
        "",
        f"Best sensitivity result: **{best['representation']} at {best['accuracy']:.1%} accuracy**.",
        "Phase-differential and fused-dynamics remove persistent phase level and classify from inter-frame motion. The far variant additionally masks bins 14-23, forcing the model to use returns at bins 24-56 (approximately 8.6-20.0 cm of lag distance).",
        "Shuffled-label accuracy uses the identical model and folds after labels are independently permuted within each contiguous time group. It detects direct leakage or an implementation that can fit arbitrary labels, but it cannot by itself remove the one-recording-per-finger confound.",
        "",
        "Top range bins: " + ", ".join(
            f"{int(row.index)} ({row.importance_fraction:.1%})" for row in bins.itertuples()
        ) + ".",
        "Top cycle phases: " + ", ".join(
            f"{row.cycle_phase:.3f} ({row.importance_fraction:.1%})" for row in frames.itertuples()
        ) + ".",
        "",
        "## Interpretation limit",
        "",
        "This is a representation sensitivity test, not an independent finger-identity validation. There is only one acoustic recording per finger, so finger label and recording session remain coupled even after session centering. The cycles are also temporally autocorrelated, so the binomial chance p-values are descriptive rather than valid independent-trial inference. A convincing identity result requires new interleaved labeled trials or repeated captures per finger and leave-one-recording-out validation.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/echo_image_classifier"))
    parser.add_argument(
        "--common-mode",
        action="store_true",
        help="Remove each frame's mean across hand-range bins before classification",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selected: dict[str, Path] = {}
    for path in discover_metadata(args.directory):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        condition = capture_condition(metadata)
        if metadata.get("stage") == "per_finger" and condition in FINGERS:
            selected[condition] = path
    missing = [finger for finger in FINGERS if finger not in selected]
    if missing:
        raise SystemExit("Missing captures: " + ", ".join(missing))
    captures = {}
    for finger in FINGERS:
        print(f"Processing {finger}...", flush=True)
        captures[finger] = process_capture(selected[finger])
    dataset = build_dataset(captures, common_mode=args.common_mode)
    names = (
        "magnitude+differential",
        "phase-level",
        "phase-differential",
        "fused",
        "fused-dynamics",
        "fused-dynamics-far",
    )
    results = []
    matrices = {}
    importances = {}
    for name in names:
        print(f"Evaluating {name}...", flush=True)
        result, matrix, importance = evaluate(dataset, name)
        results.append(result)
        matrices[name] = matrix
        importances[name] = importance
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(output / "metrics.csv", index=False)
    contribution = contribution_rows(importances)
    contribution.to_csv(output / "top_contributions.csv", index=False)
    plot_results(results, matrices, importances, output / "classification_and_importance.png")
    write_report(results, contribution, output / "report.md", args.common_mode)
    print(result_frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    for path in (output / "metrics.csv", output / "top_contributions.csv", output / "classification_and_importance.png", output / "report.md"):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
