#!/usr/bin/env python3
"""Estimate camera-to-watch clock alignment from wrist-roll sync trials."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class SyncResult:
    trial: int
    camera_mid_unix_s: float
    offset_s: float
    correlation: float
    camera_frames: int
    impulse_residual_s: float


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"Invalid JSON on {path}:{line_number}: {error}") from error
    return rows


def smooth(values: np.ndarray, points: int) -> np.ndarray:
    points = max(1, points)
    if points == 1:
        return values
    kernel = np.ones(points, dtype=float) / points
    return np.convolve(values, kernel, mode="same")


def camera_motion(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    times = np.array([row["unix_ns"] / 1e9 for row in rows], dtype=float)
    motion = np.full(len(rows), np.nan, dtype=float)
    previous_points: np.ndarray | None = None
    previous_time: float | None = None

    for index, (row, timestamp) in enumerate(zip(rows, times)):
        hands = row.get("hands", [])
        if not hands or len(hands[0].get("landmarks", [])) != 21:
            previous_points = None
            previous_time = None
            continue

        points = np.array([[point["x"], point["y"]] for point in hands[0]["landmarks"]], dtype=float)
        if previous_points is not None and previous_time is not None and timestamp > previous_time:
            displacement = np.linalg.norm(points - previous_points, axis=1)
            motion[index] = float(np.median(displacement) / (timestamp - previous_time))
        previous_points = points
        previous_time = timestamp

    valid = np.isfinite(motion)
    if valid.sum() < 10:
        raise SystemExit("Camera JSONL has too few consecutive hand detections for alignment.")
    motion[~valid] = np.interp(times[~valid], times[valid], motion[valid])
    frame_rate = 1.0 / np.median(np.diff(times))
    return times, smooth(motion, int(round(frame_rate * 0.06)))


def normalized_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = left - np.mean(left)
    right = right - np.mean(right)
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 1e-12 else -1.0


def event_envelope(values: np.ndarray) -> np.ndarray:
    baseline = float(np.median(values))
    scale = float(np.percentile(values, 95) - baseline)
    if scale <= 1e-9:
        return np.zeros_like(values)
    return np.clip((values - baseline) / scale, 0, 4)


def mapped_watch_times(trial: pd.DataFrame, entry: dict) -> np.ndarray:
    anchor = entry["clock_anchor"]
    motion_uptime = float(entry["first_motion_timestamp_s"]) + trial["t"].to_numpy(dtype=float)
    return anchor["wall_unix_ns"] / 1e9 + motion_uptime - float(anchor["uptime_s"])


def estimate_sync(
    trial: pd.DataFrame,
    entry: dict,
    camera_times: np.ndarray,
    camera_signal: np.ndarray,
    search_s: float,
) -> SyncResult:
    watch_times = mapped_watch_times(trial, entry)
    gyro = np.linalg.norm(trial[["rrx", "rry", "rrz"]].to_numpy(dtype=float), axis=1)
    acceleration = np.linalg.norm(trial[["uax", "uay", "uaz"]].to_numpy(dtype=float), axis=1)
    watch_rate = (len(watch_times) - 1) / (watch_times[-1] - watch_times[0])
    watch_signal = event_envelope(gyro) + event_envelope(acceleration)
    watch_signal = smooth(watch_signal, int(round(watch_rate * 0.04)))

    def score(offset: float) -> float:
        camera_sample_times = watch_times - offset
        inside = (camera_sample_times >= camera_times[0]) & (camera_sample_times <= camera_times[-1])
        if inside.sum() < max(20, len(watch_times) // 2):
            return -1.0
        sampled = np.interp(camera_sample_times[inside], camera_times, camera_signal)
        return normalized_correlation(watch_signal[inside], sampled)

    coarse_offsets = np.arange(-search_s, search_s + 0.010, 0.010)
    coarse_scores = np.array([score(offset) for offset in coarse_offsets])
    coarse_best = float(coarse_offsets[int(np.argmax(coarse_scores))])
    fine_offsets = np.arange(coarse_best - 0.015, coarse_best + 0.0151, 0.001)
    fine_scores = np.array([score(offset) for offset in fine_offsets])
    best_index = int(np.argmax(fine_scores))
    best_offset = float(fine_offsets[best_index])

    camera_start = watch_times[0] - best_offset
    camera_end = watch_times[-1] - best_offset
    camera_window = (camera_times >= camera_start) & (camera_times <= camera_end)
    frame_count = int(np.count_nonzero(camera_window))
    watch_peak_time = float(watch_times[int(np.argmax(watch_signal))])
    camera_window_indices = np.flatnonzero(camera_window)
    if len(camera_window_indices):
        camera_peak_index = int(camera_window_indices[np.argmax(camera_signal[camera_window])])
        corrected_camera_peak = float(camera_times[camera_peak_index] + best_offset)
        impulse_residual = corrected_camera_peak - watch_peak_time
    else:
        impulse_residual = float("nan")
    return SyncResult(
        trial=int(entry["trial"]),
        camera_mid_unix_s=(camera_start + camera_end) / 2,
        offset_s=best_offset,
        correlation=float(fine_scores[best_index]),
        camera_frames=frame_count,
        impulse_residual_s=impulse_residual,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Watch motion CSV")
    parser.add_argument("--manifest", type=Path, required=True, help="Watch trial timing JSONL")
    parser.add_argument("--camera-jsonl", type=Path, required=True, help="Continuous camera JSONL")
    parser.add_argument("--output", type=Path, default=Path("analysis/camera_watch_alignment.json"))
    parser.add_argument("--search-seconds", type=float, default=3.0, help="Offset search radius (default: 3)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    watch = pd.read_csv(args.csv)
    manifest = load_jsonl(args.manifest)
    camera_rows = load_jsonl(args.camera_jsonl)
    sync_entries = [entry for entry in manifest if entry.get("kind") == "sync"]
    if not sync_entries:
        raise SystemExit("No sync trials in the manifest. Record wrist-roll sync trials at session start and end.")

    camera_times, camera_signal = camera_motion(camera_rows)
    results = []
    for entry in sync_entries:
        trial = watch[watch["trial"] == int(entry["trial"])].sort_values("t")
        if len(trial) < 20:
            print(f"Skipping sync trial {entry['trial']}: fewer than 20 watch samples")
            continue
        results.append(estimate_sync(trial, entry, camera_times, camera_signal, args.search_seconds))

    if not results:
        raise SystemExit("No usable sync trials were found in both the CSV and manifest.")

    origin = results[0].camera_mid_unix_s
    relative_times = np.array([result.camera_mid_unix_s - origin for result in results])
    offsets = np.array([result.offset_s for result in results])
    if len(results) >= 2 and np.ptp(relative_times) > 1.0:
        drift, offset_at_origin = np.polyfit(relative_times, offsets, 1)
    else:
        drift, offset_at_origin = 0.0, float(np.mean(offsets))

    payload = {
        "schema": "camera-watch-alignment-v1",
        "equation": "watch_unix_s = camera_unix_s + offset_at_origin_s + drift_s_per_s * (camera_unix_s - camera_origin_unix_s)",
        "camera_origin_unix_s": origin,
        "offset_at_origin_s": float(offset_at_origin),
        "drift_s_per_s": float(drift),
        "drift_ppm": float(drift * 1e6),
        "expected_precision_s": float(np.median(np.diff(camera_times))),
        "sync_trials": [result.__dict__ for result in results],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print("Camera -> watch alignment")
    for result in results:
        print(
            f"  sync trial {result.trial}: offset {result.offset_s:+.3f} s, "
            f"correlation {result.correlation:.3f}, impulse residual {result.impulse_residual_s:+.3f} s"
        )
    print(f"  drift: {payload['drift_ppm']:+.2f} ppm")
    print(f"  nominal precision: +/- {payload['expected_precision_s']:.3f} s (one camera frame)")
    if any(result.correlation < 0.35 for result in results):
        print("Warning: a sync correlation is weak; repeat with three sharp, visible taps.")
    if any(abs(result.impulse_residual_s) > payload["expected_precision_s"] * 1.5 for result in results):
        print("Warning: a corrected impulse misses by more than about one camera frame.")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
