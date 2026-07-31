#!/usr/bin/env python3
"""Evaluate interleaved finger identity with leave-one-recording-out folds."""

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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from render_echo_profiles import discover_metadata, process_capture


LABELS = ("thumb", "index", "pinky")
TIME_PIXELS = 96
PRIMARY_VIEW = "watchhand_0_59"
PRIMARY_REPRESENTATION = "magnitude+differential"
VIEWS = {
    "watchhand_0_59": (0, 60),
    "legacy_14_56": (14, 57),
    "extended_0_119": (0, 120),
}
REPRESENTATIONS = (
    "magnitude+differential",
    "fused-dynamics",
    "fused",
)


@dataclass
class Dataset:
    labels: np.ndarray
    groups: np.ndarray
    trials: np.ndarray
    magnitude: np.ndarray
    differential: np.ndarray
    phase: np.ndarray
    phase_differential: np.ndarray


def interpolate(times: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    return np.stack(
        [np.interp(query, times, values[:, column]) for column in range(values.shape[1])]
    )


def normalize_image(image: np.ndarray) -> np.ndarray:
    centered = image - np.mean(image, axis=(2, 3), keepdims=True)
    scale = np.std(centered, axis=(2, 3), keepdims=True) + 1e-6
    return centered / scale


def capture_channels(capture, end_bin: int = 120) -> tuple[np.ndarray, ...]:
    profile = capture.complex_profile[:, :end_bin]
    direct = capture.complex_profile[:, [0]]

    magnitude = 20 * np.log10(np.abs(profile) + 1e-12)
    magnitude -= 20 * np.log10(np.abs(direct) + 1e-12)
    magnitude = median_filter(magnitude, size=(3, 1), mode="nearest")
    magnitude -= np.mean(magnitude, axis=1, keepdims=True)
    magnitude -= np.median(magnitude, axis=0, keepdims=True)
    differential = np.diff(magnitude, axis=0, prepend=magnitude[:1])

    relative_phase = np.unwrap(np.angle(profile * np.conj(direct)), axis=0)
    centered_time = capture.times - np.mean(capture.times)
    denominator = np.sum(centered_time * centered_time) + 1e-18
    slope = np.sum(centered_time[:, None] * relative_phase, axis=0) / denominator
    phase = relative_phase - centered_time[:, None] * slope[None, :]
    phase = median_filter(phase, size=(3, 1), mode="nearest")
    phase -= np.mean(phase, axis=1, keepdims=True)
    phase -= np.median(phase, axis=0, keepdims=True)
    phase_differential = np.diff(phase, axis=0, prepend=phase[:1])
    return magnitude, differential, phase, phase_differential


def build_dataset(directory: Path) -> Dataset:
    selected: dict[int, tuple[Path, dict]] = {}
    for path in discover_metadata(directory):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("stage") != "interleaved_finger":
            continue
        round_id = int(metadata["interleaved_round"])
        if round_id in selected:
            raise SystemExit(f"More than one capture for round {round_id}; isolate one session")
        selected[round_id] = (path, metadata)
    missing = [round_id for round_id in range(1, 5) if round_id not in selected]
    if missing:
        raise SystemExit("Missing interleaved rounds: " + ", ".join(map(str, missing)))

    labels: list[str] = []
    groups: list[int] = []
    trials: list[int] = []
    channel_images: list[list[np.ndarray]] = [[], [], [], []]
    for round_id in range(1, 5):
        path, metadata = selected[round_id]
        print(f"Processing interleaved round {round_id}...", flush=True)
        capture = process_capture(path)
        channels = capture_channels(capture)
        cues = metadata["interleaved_finger_cues"]
        for cue in cues:
            label = str(cue["label"])
            if label not in LABELS:
                continue
            # Human reaction follows the visual FLEX cue; sample early hold after 250 ms.
            start = float(cue["flex_start_s"]) + 0.25
            end = start + 1.2
            if start < capture.times[0] or end > capture.times[-1]:
                continue
            query = np.linspace(start, end, TIME_PIXELS, endpoint=False)
            for destination, values in zip(channel_images, channels):
                destination.append(interpolate(capture.times, values, query))
            labels.append(label)
            groups.append(round_id)
            trials.append(int(cue["trial"]))
    if len(labels) != 72:
        raise SystemExit(f"Expected 72 labeled trials, found {len(labels)}")
    return Dataset(
        labels=np.asarray(labels),
        groups=np.asarray(groups, dtype=int),
        trials=np.asarray(trials, dtype=int),
        magnitude=np.asarray(channel_images[0], dtype=np.float32),
        differential=np.asarray(channel_images[1], dtype=np.float32),
        phase=np.asarray(channel_images[2], dtype=np.float32),
        phase_differential=np.asarray(channel_images[3], dtype=np.float32),
    )


def synthetic_dataset() -> Dataset:
    rng = np.random.default_rng(73030)
    labels = []
    groups = []
    trials = []
    channels = [[], [], [], []]
    label_order = list(LABELS) * 6
    for group in range(1, 5):
        rng.shuffle(label_order)
        group_drift = rng.normal(0, 0.5, size=(120, 1))
        for trial, label in enumerate(label_order, 1):
            base = rng.normal(0, 1, size=(120, TIME_PIXELS)) + group_drift
            index = LABELS.index(label)
            spatial = slice(8 + 24 * index, 20 + 24 * index)
            temporal = slice(25, 72)
            magnitude = base.copy()
            magnitude[spatial, temporal] += 2.5
            differential = np.diff(magnitude, axis=1, prepend=magnitude[:, :1])
            phase = rng.normal(0, 1, size=magnitude.shape)
            phase[spatial, temporal] += 1.5
            phase_differential = np.diff(phase, axis=1, prepend=phase[:, :1])
            for destination, values in zip(
                channels, (magnitude, differential, phase, phase_differential)
            ):
                destination.append(values)
            labels.append(label)
            groups.append(group)
            trials.append(trial)
    return Dataset(
        labels=np.asarray(labels),
        groups=np.asarray(groups),
        trials=np.asarray(trials),
        magnitude=np.asarray(channels[0], dtype=np.float32),
        differential=np.asarray(channels[1], dtype=np.float32),
        phase=np.asarray(channels[2], dtype=np.float32),
        phase_differential=np.asarray(channels[3], dtype=np.float32),
    )


def images(dataset: Dataset, view: str, representation: str) -> np.ndarray:
    start, end = VIEWS[view]
    if representation == "magnitude+differential":
        result = np.stack(
            [dataset.magnitude[:, start:end], dataset.differential[:, start:end]], axis=1
        )
    elif representation == "fused-dynamics":
        result = np.stack(
            [
                dataset.differential[:, start:end],
                dataset.phase_differential[:, start:end],
            ],
            axis=1,
        )
    elif representation == "fused":
        result = np.stack(
            [
                dataset.magnitude[:, start:end],
                dataset.differential[:, start:end],
                dataset.phase[:, start:end],
            ],
            axis=1,
        )
    else:
        raise ValueError(representation)
    return normalize_image(result)


def model(seed: int = 73030) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def logo_predictions(features: np.ndarray, dataset: Dataset, seed: int = 73030) -> np.ndarray:
    predictions = np.empty_like(dataset.labels)
    flat = features.reshape(len(features), -1)
    for train, test in LeaveOneGroupOut().split(flat, dataset.labels, dataset.groups):
        classifier = model(seed)
        classifier.fit(flat[train], dataset.labels[train])
        predictions[test] = classifier.predict(flat[test])
    return predictions


def evaluate(features: np.ndarray, dataset: Dataset) -> tuple[dict, np.ndarray, np.ndarray]:
    predictions = logo_predictions(features, dataset)
    matrix = confusion_matrix(dataset.labels, predictions, labels=LABELS)
    fold_accuracy = {
        int(group): float(
            accuracy_score(dataset.labels[dataset.groups == group], predictions[dataset.groups == group])
        )
        for group in np.unique(dataset.groups)
    }
    result = {
        "accuracy": float(accuracy_score(dataset.labels, predictions)),
        "macro_f1": float(f1_score(dataset.labels, predictions, labels=LABELS, average="macro")),
        "minimum_round_accuracy": min(fold_accuracy.values()),
        **{f"round_{group}_accuracy": accuracy for group, accuracy in fold_accuracy.items()},
        **{
            f"{label}_f1": float(
                f1_score(dataset.labels, predictions, labels=[label], average="macro")
            )
            for label in LABELS
        },
    }
    return result, matrix, predictions


def permutation_null(
    features: np.ndarray, dataset: Dataset, count: int
) -> np.ndarray:
    rng = np.random.default_rng(73031)
    scores = []
    for permutation in range(count):
        shuffled = dataset.labels.copy()
        for group in np.unique(dataset.groups):
            selected = np.flatnonzero(dataset.groups == group)
            shuffled[selected] = rng.permutation(shuffled[selected])
        permuted = Dataset(
            labels=shuffled,
            groups=dataset.groups,
            trials=dataset.trials,
            magnitude=dataset.magnitude,
            differential=dataset.differential,
            phase=dataset.phase,
            phase_differential=dataset.phase_differential,
        )
        predictions = logo_predictions(features, permuted, seed=74000 + permutation)
        scores.append(accuracy_score(shuffled, predictions))
    return np.asarray(scores)


def plot_confusions(matrices: dict[str, np.ndarray], path: Path) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(12, 11), constrained_layout=True)
    for axis, (name, matrix) in zip(axes.flat, matrices.items()):
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=6)
        axis.set_title(name.replace("|", "\n"), fontsize=9)
        axis.set_xticks(range(3), LABELS, rotation=25)
        axis.set_yticks(range(3), LABELS)
        for row in range(3):
            for column in range(3):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(results: pd.DataFrame, null: np.ndarray, path: Path) -> None:
    primary = results[
        (results.view == PRIMARY_VIEW)
        & (results.representation == PRIMARY_REPRESENTATION)
    ].iloc[0]
    p_value = (1 + int(np.sum(null >= primary.accuracy))) / (len(null) + 1)
    success = bool(
        primary.accuracy >= 0.60
        and primary.macro_f1 >= 0.55
        and primary.minimum_round_accuracy >= 0.45
        and p_value < 0.05
    )
    lines = [
        "# Interleaved acoustic finger classification",
        "",
        f"**{'PASS' if success else 'FAIL'}: predeclared WatchHand-view gate**",
        "",
        "Each of four recordings contains six thumb, six index, and six pinky trials. Cross-validation leaves one entire recording out. Images are normalized independently per trial. The primary test was fixed before capture: bins 0-59, original plus differential magnitude.",
        "",
        "| View | Representation | Accuracy | Macro F1 | Worst round | Thumb F1 | Index F1 | Pinky F1 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results.itertuples():
        lines.append(
            f"| {row.view} | {row.representation} | {row.accuracy:.3f} | "
            f"{row.macro_f1:.3f} | {row.minimum_round_accuracy:.3f} | "
            f"{row.thumb_f1:.3f} | {row.index_f1:.3f} | {row.pinky_f1:.3f} |"
        )
    lines.extend([
        "",
        f"Primary permutation null: median {np.median(null):.3f}, 95th percentile {np.quantile(null, 0.95):.3f}, p={p_value:.4f} from {len(null)} within-recording label permutations.",
        "",
        "Secondary crops and phase representations are sensitivity analyses. They do not override a failed primary gate, but they can identify whether information lies outside WatchHand's 60-bin view.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--directory", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--permutations", type=int, default=50)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("analysis/results/interleaved_echo")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = synthetic_dataset() if args.synthetic else build_dataset(args.directory)
    rows = []
    matrices = {}
    prediction_rows = []
    primary_features = None
    for view in VIEWS:
        for representation in REPRESENTATIONS:
            print(f"Evaluating {view} | {representation}...", flush=True)
            feature_images = images(dataset, view, representation)
            result, matrix, predictions = evaluate(feature_images, dataset)
            result.update({"view": view, "representation": representation})
            rows.append(result)
            matrices[f"{view}|{representation}"] = matrix
            for label, prediction, group, trial in zip(
                dataset.labels, predictions, dataset.groups, dataset.trials
            ):
                prediction_rows.append({
                    "view": view,
                    "representation": representation,
                    "round": group,
                    "trial": trial,
                    "label": label,
                    "prediction": prediction,
                })
            if view == PRIMARY_VIEW and representation == PRIMARY_REPRESENTATION:
                primary_features = feature_images
    assert primary_features is not None
    print(f"Running {args.permutations} primary-label permutations...", flush=True)
    null = permutation_null(primary_features, dataset, args.permutations)

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(output / "predictions.csv", index=False)
    pd.DataFrame({"permutation_accuracy": null}).to_csv(
        output / "permutation_null.csv", index=False
    )
    plot_confusions(matrices, output / "confusion_matrices.png")
    write_report(results, null, output / "report.md")
    print(results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    for path in (
        output / "metrics.csv",
        output / "predictions.csv",
        output / "permutation_null.csv",
        output / "confusion_matrices.png",
        output / "report.md",
    ):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
