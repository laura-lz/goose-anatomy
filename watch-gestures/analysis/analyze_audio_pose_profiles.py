#!/usr/bin/env python3
"""Test held-state separability in original Apple Watch echo profiles."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_audio_probe import (
    REFLECTION_BIN_END,
    REFLECTION_BIN_START,
    analyze_signal,
    extract_aligned_profiles,
    mono_float,
    playback_window,
)


# Deliberately omit the movement intervals around each prompted transition.
HELD_PROTOCOLS = {
    "pose": (
        ("open_1", "open", 0.5, 1.1),
        ("fist_1", "fist", 2.2, 2.8),
        ("open_2", "open", 3.2, 3.8),
        ("fist_2", "fist", 4.2, 4.8),
        ("open_3", "open", 5.2, 5.8),
        ("fist_3", "fist", 6.2, 6.8),
        ("open_4", "open", 7.2, 7.8),
    ),
    "gross": (
        ("present_1", "present", 0.5, 1.1),
        ("absent_1", "absent", 2.2, 2.8),
        ("present_2", "present", 3.2, 3.8),
        ("absent_2", "absent", 4.2, 4.8),
        ("present_3", "present", 5.2, 5.8),
        ("absent_3", "absent", 6.2, 6.8),
        ("present_4", "present", 7.2, 7.8),
    ),
}


def separation_score(features: np.ndarray, labels: np.ndarray) -> float:
    classes = list(dict.fromkeys(labels))
    first_values = features[labels == classes[0]]
    second_values = features[labels == classes[1]]
    center_distance = np.linalg.norm(first_values.mean(axis=0) - second_values.mean(axis=0))
    within = np.concatenate(
        [
            np.linalg.norm(first_values - first_values.mean(axis=0), axis=1),
            np.linalg.norm(second_values - second_values.mean(axis=0), axis=1),
        ]
    )
    return float(center_distance / (np.sqrt(np.mean(within**2)) + 1e-18))


def exact_permutation_p(features: np.ndarray, labels: np.ndarray) -> float:
    observed = separation_score(features, labels)
    classes = list(dict.fromkeys(labels))
    second_count = int(np.sum(labels == classes[1]))
    scores = []
    for second_indices in itertools.combinations(range(len(labels)), second_count):
        permuted = np.full(len(labels), classes[0], dtype=object)
        permuted[list(second_indices)] = classes[1]
        scores.append(separation_score(features, permuted))
    scores_array = np.asarray(scores)
    return float(np.mean(scores_array >= observed - 1e-12))


def leave_one_block_out(features: np.ndarray, labels: np.ndarray) -> tuple[int, list[str]]:
    classes = list(dict.fromkeys(labels))
    predictions = []
    for held_out in range(len(labels)):
        train = np.arange(len(labels)) != held_out
        centers = {
            label: features[train & (labels == label)].mean(axis=0)
            for label in classes
        }
        prediction = min(centers, key=lambda label: np.linalg.norm(features[held_out] - centers[label]))
        predictions.append(prediction)
    return int(np.sum(np.asarray(predictions) == labels)), predictions


def held_block_features(
    profiles: np.ndarray,
    differential: np.ndarray,
    frame_duration: float,
    blocks: tuple[tuple[str, str, float, float], ...],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rows = []
    originals = []
    differences = []
    for block, label, start, end in blocks:
        indices = np.flatnonzero(
            (np.arange(len(profiles)) * frame_duration >= start)
            & (np.arange(len(profiles)) * frame_duration < end)
        )
        if not len(indices):
            raise SystemExit(f"No frames found for held block {block}")
        originals.append(np.median(profiles[indices], axis=0))
        differences.append(np.median(np.abs(differential[indices]), axis=0))
        rows.append(
            {
                "block": block,
                "label": label,
                "start_s": start,
                "end_s": end,
                "frames": len(indices),
            }
        )
    return pd.DataFrame(rows), np.stack(originals), np.stack(differences)


def representation_report(name: str, features: np.ndarray, labels: np.ndarray) -> dict:
    correct, predictions = leave_one_block_out(features, labels)
    return {
        "representation": name,
        "separation_ratio": separation_score(features, labels),
        "exact_permutation_p": exact_permutation_p(features, labels),
        "lobo_correct": correct,
        "lobo_total": len(labels),
        "lobo_accuracy": correct / len(labels),
        "predictions": ";".join(predictions),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True, help="Short run name used in output")
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--protocol", choices=sorted(HELD_PROTOCOLS), default="pose")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/audio_pose"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    input_rate, recorded = mono_float(args.input)
    reference_rate, reference = mono_float(args.reference)
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference sample-rate mismatch: {input_rate} vs {reference_rate}")

    metrics = analyze_signal(recorded, reference, input_rate, metadata)
    aligned, _, magnitudes, _, _ = extract_aligned_profiles(recorded, reference, input_rate, metadata)
    playback = playback_window(metrics, metadata)
    onset = int(playback.attrs["onset_frame"])
    count = len(playback)
    aligned = aligned[onset : onset + count]
    magnitudes = magnitudes[onset : onset + count]

    # Remove the direct path and divide out frame-wise transmit/receive gain.
    original = aligned[:, REFLECTION_BIN_START:REFLECTION_BIN_END]
    original = original / (magnitudes[:, None] + 1e-18)
    differential = np.zeros_like(original)
    differential[1:] = np.abs(original[1:]) - np.abs(original[:-1])
    frame_duration = float(metadata.get("chirp_samples", len(reference))) / input_rate
    blocks, original_blocks, differential_blocks = held_block_features(
        original,
        differential,
        frame_duration,
        HELD_PROTOCOLS[args.protocol],
    )
    labels = blocks.label.to_numpy()

    session_center = original.mean(axis=0)
    reference_label = labels[0]
    state_reference = original_blocks[labels == reference_label].mean(axis=0)
    reports = [
        representation_report("original", original_blocks, labels),
        representation_report("original_minus_session_mean", original_blocks - session_center, labels),
        representation_report("original_minus_state_reference", original_blocks - state_reference, labels),
        representation_report("differential_held", differential_blocks, labels),
    ]
    report = pd.DataFrame(reports)
    for index, prediction_string in enumerate(report.predictions):
        predictions = prediction_string.split(";")
        blocks[f"prediction_{report.iloc[index].representation}"] = predictions

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"{args.name}_summary.csv"
    blocks_path = args.output_dir / f"{args.name}_blocks.csv"
    report.to_csv(report_path, index=False)
    blocks.to_csv(blocks_path, index=False)

    print(f"Run: {args.name}")
    print(f"Playback onset frame: {onset}; analyzed frames: {count}")
    print(f"Original reflection bins: {REFLECTION_BIN_START}-{REFLECTION_BIN_END - 1}")
    print(report.to_string(index=False, formatters={
        "separation_ratio": "{:.3f}".format,
        "exact_permutation_p": "{:.3f}".format,
        "lobo_accuracy": "{:.3f}".format,
    }))
    centered_equal = np.array_equal(
        blocks.prediction_original.to_numpy(),
        blocks.prediction_original_minus_session_mean.to_numpy(),
    ) and np.array_equal(
        blocks.prediction_original.to_numpy(),
        blocks.prediction_original_minus_state_reference.to_numpy(),
    )
    print(f"Centering leaves predictions unchanged: {centered_equal}")
    print(f"Saved: {report_path}")
    print(f"Saved: {blocks_path}")


if __name__ == "__main__":
    main()
