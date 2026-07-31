#!/usr/bin/env python3
"""Extract passive wrist bio-acoustic spectra and classify event classes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import spectrogram, welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict


EVENT_ORDER = [
    "index_thumb_tap",
    "middle_thumb_tap",
    "ring_thumb_tap",
    "pinky_thumb_tap",
    "finger_snap",
    "surface_scratch",
    "rapid_flex",
]
BANDS = [(5, 20), (20, 50), (50, 100), (100, 200), (200, 350)]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def uniform_signal(frame: pd.DataFrame) -> tuple[np.ndarray, float]:
    frame = frame.sort_values("cm_timestamp")
    times = frame.cm_timestamp.to_numpy(float)
    values = frame[["x", "y", "z"]].to_numpy(float)
    sample_rate = (len(times) - 1) / (times[-1] - times[0])
    uniform_times = times[0] + np.arange(len(times)) / sample_rate
    uniform = np.column_stack([np.interp(uniform_times, times, values[:, axis]) for axis in range(3)])
    return uniform - np.mean(uniform, axis=0, keepdims=True), sample_rate


def features_for_trial(values: np.ndarray, sample_rate: float) -> dict[str, float]:
    frequencies, axis_power = welch(
        values,
        fs=sample_rate,
        axis=0,
        nperseg=min(len(values), max(256, int(round(sample_rate)))),
    )
    power = np.sum(axis_power, axis=1)
    selected = (frequencies >= 5) & (frequencies <= min(350, sample_rate * 0.45))
    selected_frequency = frequencies[selected]
    selected_power = power[selected]
    total = float(np.sum(selected_power)) + 1e-18
    centroid = float(np.sum(selected_frequency * selected_power) / total)
    bandwidth = float(np.sqrt(np.sum((selected_frequency - centroid) ** 2 * selected_power) / total))
    flatness = float(np.exp(np.mean(np.log(selected_power + 1e-18))) / np.mean(selected_power + 1e-18))
    peak_frequency = float(selected_frequency[np.argmax(selected_power)])

    _, _, axis_spectrogram = spectrogram(
        values,
        fs=sample_rate,
        axis=0,
        nperseg=max(64, int(round(sample_rate * 0.10))),
        noverlap=max(32, int(round(sample_rate * 0.075))),
    )
    frame_energy = np.sum(axis_spectrogram, axis=(0, 1))
    temporal_cv = float(np.std(frame_energy) / (np.mean(frame_energy) + 1e-18))
    burst_ratio = float(np.max(frame_energy) / (np.median(frame_energy) + 1e-18))

    result = {
        "rms_g": float(np.sqrt(np.mean(np.sum(values * values, axis=1)))),
        "spectral_centroid_hz": centroid,
        "spectral_bandwidth_hz": bandwidth,
        "spectral_flatness": flatness,
        "peak_frequency_hz": peak_frequency,
        "temporal_cv": temporal_cv,
        "burst_ratio": burst_ratio,
    }
    for low, high in BANDS:
        mask = (frequencies >= low) & (frequencies < min(high, sample_rate * 0.45))
        result[f"energy_{low}_{high}_fraction"] = float(np.sum(power[mask]) / total)
    return result


def extract(events: pd.DataFrame, manifest: list[dict]) -> pd.DataFrame:
    rows = []
    for entry in manifest:
        if entry.get("kind") != "passive_bioacoustic":
            continue
        trial = int(entry["trial"])
        frame = events[(events.trial == trial) & (events.stream == "batched_accelerometer")]
        if len(frame) < 1_000:
            print(f"Skipping trial {trial}: fewer than 1000 samples")
            continue
        values, sample_rate = uniform_signal(frame)
        edge = int(round(sample_rate * 0.5))
        values = values[edge:-edge]
        row = {
            "trial": trial,
            "event_class": entry.get("experiment", {}).get("event_class", "unknown"),
            "sample_rate_hz": sample_rate,
        }
        row.update(features_for_trial(values, sample_rate))
        rows.append(row)
    return pd.DataFrame(rows)


def evaluate(frame: pd.DataFrame) -> None:
    labels = [label for label in EVENT_ORDER if label in set(frame.event_class)]
    counts = frame.groupby("event_class").size()
    print("Trials per class:")
    print(counts.to_string())
    if len(frame) < 12 or len(labels) < 2 or counts.min() < 2:
        print("Not enough repeated trials for leave-one-trial-out classification")
        return

    feature_columns = [column for column in frame.columns if column not in {"trial", "event_class", "sample_rate_hz"}]
    model = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
    )
    predictions = cross_val_predict(model, frame[feature_columns], frame.event_class, cv=LeaveOneOut())
    print(f"LOTO accuracy: {accuracy_score(frame.event_class, predictions):.3f}")
    print(f"Macro F1: {f1_score(frame.event_class, predictions, labels=labels, average='macro'):.3f}")
    print(f"Confusion rows=true, columns=predicted ({', '.join(labels)}):")
    print(confusion_matrix(frame.event_class, predictions, labels=labels))

    model.fit(frame[feature_columns], frame.event_class)
    importance = pd.Series(model.feature_importances_, index=feature_columns).sort_values(ascending=False)
    print("Top spectral features:")
    print(importance.head(8).to_string())


def save_spectrogram_examples(
    events: pd.DataFrame,
    manifest: list[dict],
    output: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    entries = [entry for entry in manifest if entry.get("kind") == "passive_bioacoustic"]
    examples: dict[str, tuple[np.ndarray, float]] = {}
    for entry in entries:
        event_class = entry.get("experiment", {}).get("event_class", "unknown")
        if event_class in examples:
            continue
        trial = int(entry["trial"])
        frame = events[(events.trial == trial) & (events.stream == "batched_accelerometer")]
        if len(frame) >= 1_000:
            examples[event_class] = uniform_signal(frame)

    figure, axes = plt.subplots(len(EVENT_ORDER), 1, figsize=(10, 2.5 * len(EVENT_ORDER)), squeeze=False)
    for axis, event_class in zip(axes[:, 0], EVENT_ORDER):
        if event_class not in examples:
            axis.set_visible(False)
            continue
        values, sample_rate = examples[event_class]
        strongest_axis = int(np.argmax(np.mean(values * values, axis=0)))
        frequencies, times, spectrum = spectrogram(
            values[:, strongest_axis],
            fs=sample_rate,
            nperseg=max(64, int(round(sample_rate * 0.10))),
            noverlap=max(32, int(round(sample_rate * 0.075))),
        )
        selected = frequencies <= min(350, sample_rate * 0.45)
        axis.pcolormesh(times, frequencies[selected], 10 * np.log10(spectrum[selected] + 1e-18), shading="auto")
        axis.set_title(event_class.replace("_", " "))
        axis.set_ylabel("Hz")
    axes[-1, 0].set_xlabel("Seconds")
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/passive_bioacoustic_features.csv"))
    parser.add_argument("--plot", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events = pd.read_csv(args.sensor_events)
    manifest = load_jsonl(args.manifest)
    features = extract(events, manifest)
    if features.empty:
        raise SystemExit("No usable passive_bioacoustic trials found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    evaluate(features)
    if args.plot:
        save_spectrogram_examples(events, manifest, args.plot)
        print(f"Saved spectrograms: {args.plot}")
    print(f"Saved features: {args.output}")


if __name__ == "__main__":
    main()
