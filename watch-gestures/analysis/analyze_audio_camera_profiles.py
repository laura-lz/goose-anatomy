#!/usr/bin/env python3
"""Align an acoustic capture to camera-derived hand states and test held profiles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from align_camera_watch import camera_motion, load_jsonl, normalized_correlation, smooth
from analyze_audio_pose_profiles import representation_report
from analyze_audio_probe import (
    REFLECTION_BIN_END,
    REFLECTION_BIN_START,
    analyze_signal,
    extract_aligned_profiles,
    mono_float,
    playback_window,
)


def camera_feature(row: dict) -> np.ndarray | None:
    hands = row.get("hands", [])
    if not hands:
        return None
    points = hands[0].get("wrist_relative_landmarks", [])
    if len(points) != 20:
        return None
    return np.asarray([[point[axis] for axis in "xyz"] for point in points], dtype=float).ravel()


def correlation_at_offset(
    offset_s: float,
    watch_times: np.ndarray,
    watch_motion: np.ndarray,
    camera_times: np.ndarray,
    camera_signal: np.ndarray,
) -> float:
    query = watch_times - offset_s
    inside = (query >= camera_times[0]) & (query <= camera_times[-1])
    if inside.sum() < len(query) * 0.8:
        return -1.0
    sampled = np.interp(query[inside], camera_times, camera_signal)
    return normalized_correlation(watch_motion[inside], sampled)


def choose_clock_offset(
    nominal_s: float,
    search_s: float,
    watch_times: np.ndarray,
    watch_motion: np.ndarray,
    camera_times: np.ndarray,
    camera_signal: np.ndarray,
) -> tuple[float, float, bool]:
    if search_s <= 0:
        score = correlation_at_offset(
            nominal_s, watch_times, watch_motion, camera_times, camera_signal
        )
        return nominal_s, score, False
    offsets = np.arange(nominal_s - search_s, nominal_s + search_s + 0.005, 0.005)
    scores = np.asarray([
        correlation_at_offset(offset, watch_times, watch_motion, camera_times, camera_signal)
        for offset in offsets
    ])
    best = int(np.argmax(scores))
    if scores[best] < 0.25:
        nominal_score = correlation_at_offset(
            nominal_s, watch_times, watch_motion, camera_times, camera_signal
        )
        return nominal_s, nominal_score, False
    return float(offsets[best]), float(scores[best]), True


def derive_camera_states(
    rows: list[dict],
    camera_signal_times: np.ndarray,
    camera_signal: np.ndarray,
    start_s: float,
    end_s: float,
) -> pd.DataFrame:
    selected = [row for row in rows if start_s - 0.2 <= row["unix_ns"] / 1e9 <= end_s + 0.2]
    if len(selected) < 20:
        raise SystemExit("Camera timeline has too few frames overlapping the Watch capture")

    times = np.asarray([row["unix_ns"] / 1e9 for row in selected])
    features = [camera_feature(row) for row in selected]
    detected = np.asarray([feature is not None for feature in features])
    if detected.sum() < 20:
        raise SystemExit("Too few detected hand frames; keep the full open hand visible to the camera")

    detected_features = np.stack([feature for feature in features if feature is not None])
    center = np.median(detected_features, axis=0)
    scale = np.std(detected_features, axis=0)
    scale[scale < 1e-5] = 1.0
    standardized = (detected_features - center) / scale
    model = KMeans(n_clusters=2, n_init=20, random_state=17).fit(standardized)
    cluster = np.full(len(selected), -1, dtype=int)
    cluster[detected] = model.labels_

    initial = detected & (times >= start_s) & (times < start_s + 0.8)
    if initial.sum() < 5:
        raise SystemExit("The initial straight-hand state was not visible for long enough")
    present_cluster = int(np.bincount(cluster[initial], minlength=2).argmax())
    labels = np.full(len(selected), "unknown", dtype=object)
    labels[detected & (cluster == present_cluster)] = "present"
    labels[detected & (cluster != present_cluster)] = "absent"

    motion = np.interp(times, camera_signal_times, camera_signal)
    motion_threshold = float(np.quantile(motion[detected], 0.60))
    stable = detected & (motion <= motion_threshold)
    neighborhood_s = 0.15
    for index in np.flatnonzero(stable):
        neighborhood = (times >= times[index] - neighborhood_s) & (times <= times[index] + neighborhood_s)
        if np.any(labels[neighborhood] != labels[index]):
            stable[index] = False

    return pd.DataFrame({
        "camera_frame": [row["frame"] for row in selected],
        "camera_unix_s": times,
        "camera_t": [row["t"] for row in selected],
        "detected": detected,
        "state": labels,
        "motion": motion,
        "stable": stable,
    })


def contiguous_blocks(labels: np.ndarray, valid: np.ndarray, frame_duration: float) -> list[np.ndarray]:
    blocks: list[np.ndarray] = []
    current: list[int] = []

    def finish_current() -> None:
        if len(current) * frame_duration >= 0.30:
            blocks.append(np.asarray(current, dtype=int))

    for index in range(len(labels)):
        continues = (
            bool(current)
            and valid[index]
            and index == current[-1] + 1
            and labels[index] == labels[current[-1]]
        )
        if continues:
            current.append(index)
            continue
        finish_current()
        current = [index] if valid[index] else []
    finish_current()
    return blocks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--camera-jsonl", type=Path, required=True)
    parser.add_argument(
        "--clock-offset-s",
        type=float,
        default=0.0,
        help="watch_unix - camera_unix; normally zero for network-synchronized devices",
    )
    parser.add_argument(
        "--refine-seconds",
        type=float,
        default=0.5,
        help="Refine clock offset using visible/acoustic transitions within this radius",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/audio_camera"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    anchor = metadata.get("playback_clock_anchor")
    if not anchor:
        raise SystemExit(
            "Metadata has no playback_clock_anchor. Install the camera-sync Watch build and record again."
        )
    camera_rows = load_jsonl(args.camera_jsonl)
    camera_times, camera_signal = camera_motion(camera_rows)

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
    original = aligned[:, REFLECTION_BIN_START:REFLECTION_BIN_END]
    original = original / (magnitudes[:, None] + 1e-18)

    relative_times = playback.playback_time_s.to_numpy(dtype=float)
    wall_start = float(anchor["wall_unix_ns"]) / 1e9 + float(metadata.get("output_latency_s", 0))
    watch_times = wall_start + relative_times
    watch_motion = smooth(
        np.log1p(playback.differential_energy.to_numpy(dtype=float) * 1e8),
        max(1, int(round(0.05 / (relative_times[1] - relative_times[0])))),
    )
    offset, alignment_correlation, refined = choose_clock_offset(
        args.clock_offset_s,
        args.refine_seconds,
        watch_times,
        watch_motion,
        camera_times,
        camera_signal,
    )
    mapped_camera_times = watch_times - offset
    camera = derive_camera_states(
        camera_rows,
        camera_times,
        camera_signal,
        float(mapped_camera_times[0]),
        float(mapped_camera_times[-1]),
    )

    camera_time_values = camera.camera_unix_s.to_numpy()
    nearest = np.searchsorted(camera_time_values, mapped_camera_times)
    nearest = np.clip(nearest, 1, len(camera) - 1)
    previous = nearest - 1
    use_previous = (
        np.abs(camera_time_values[previous] - mapped_camera_times)
        <= np.abs(camera_time_values[nearest] - mapped_camera_times)
    )
    nearest[use_previous] = previous[use_previous]
    labels = camera.state.to_numpy()[nearest]
    stable = camera.stable.to_numpy(dtype=bool)[nearest]
    valid = stable & np.isin(labels, ["present", "absent"])

    frame_duration = float(metadata.get("chirp_samples", len(reference))) / input_rate
    block_indices = contiguous_blocks(labels, valid, frame_duration)
    if len(block_indices) < 4:
        raise SystemExit(
            "Fewer than four stable camera-labeled holds were found. Keep each state held for about one second."
        )
    block_labels = np.asarray([labels[indices[len(indices) // 2]] for indices in block_indices])
    if min(np.sum(block_labels == "present"), np.sum(block_labels == "absent")) < 2:
        raise SystemExit("Need at least two stable holds of both straight and bent states")
    block_features = np.stack([np.median(original[indices], axis=0) for indices in block_indices])
    report = pd.DataFrame([representation_report("camera_labeled_original", block_features, block_labels)])
    blocks = pd.DataFrame({
        "block": np.arange(1, len(block_indices) + 1),
        "state": block_labels,
        "start_s": [relative_times[indices[0]] for indices in block_indices],
        "end_s": [relative_times[indices[-1]] + frame_duration for indices in block_indices],
        "frames": [len(indices) for indices in block_indices],
    })
    labels_output = pd.DataFrame({
        "audio_frame": np.arange(count),
        "audio_t": relative_times,
        "watch_unix_s": watch_times,
        "mapped_camera_unix_s": mapped_camera_times,
        "camera_frame": camera.camera_frame.to_numpy()[nearest],
        "camera_state": labels,
        "camera_stable": stable,
        "acoustic_differential_energy": playback.differential_energy.to_numpy(),
    })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / f"{args.name}_summary.csv"
    blocks_path = args.output_dir / f"{args.name}_blocks.csv"
    labels_path = args.output_dir / f"{args.name}_aligned_frames.csv"
    report.to_csv(report_path, index=False)
    blocks.to_csv(blocks_path, index=False)
    labels_output.to_csv(labels_path, index=False)

    print(f"Clock offset (watch - camera): {offset:+.3f} s")
    print(f"Transition alignment correlation: {alignment_correlation:.3f} ({'refined' if refined else 'wall-clock fallback'})")
    print(f"Stable camera-labeled holds: {len(blocks)}")
    print(blocks.to_string(index=False, formatters={"start_s": "{:.2f}".format, "end_s": "{:.2f}".format}))
    print(report.to_string(index=False, formatters={
        "separation_ratio": "{:.3f}".format,
        "exact_permutation_p": "{:.3f}".format,
        "lobo_accuracy": "{:.3f}".format,
    }))
    print(f"Saved: {report_path}")
    print(f"Saved: {blocks_path}")
    print(f"Saved: {labels_path}")


if __name__ == "__main__":
    main()
