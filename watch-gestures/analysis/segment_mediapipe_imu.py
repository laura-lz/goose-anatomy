#!/usr/bin/env python3
"""Convert one continuous Watch IMU recording into MediaPipe-labeled trials."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from analyze_watch_gestures import SCHEMA
except ModuleNotFoundError:
    from analysis.analyze_watch_gestures import SCHEMA


FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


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


def mapped_watch_times(trial: pd.DataFrame, entry: dict) -> np.ndarray:
    anchor = entry["clock_anchor"]
    motion_uptime = float(entry["first_motion_timestamp_s"]) + trial["t"].to_numpy(dtype=float)
    return anchor["wall_unix_ns"] / 1e9 + motion_uptime - float(anchor["uptime_s"])


def camera_to_watch(times: np.ndarray, sync: dict | None) -> np.ndarray:
    if sync is None:
        return times
    origin = float(sync["camera_origin_unix_s"])
    return (
        times
        + float(sync["offset_at_origin_s"])
        + float(sync["drift_s_per_s"]) * (times - origin)
    )


def first_hand(row: dict) -> dict | None:
    hands = row.get("hands", [])
    return hands[0] if hands else None


def median_flex(rows: list[dict]) -> dict[str, float]:
    output = {}
    for finger in FINGERS:
        values = []
        for row in rows:
            hand = first_hand(row)
            if hand and finger in hand.get("flex", {}):
                values.append(float(hand["flex"][finger]))
        output[finger] = float(np.median(values)) if values else float("nan")
    return output


def median_landmarks(rows: list[dict]) -> np.ndarray | None:
    frames = []
    for row in rows:
        hand = first_hand(row)
        if not hand or len(hand.get("landmarks", [])) != 21:
            continue
        frames.append(
            [[point["x"], point["y"], point["z"]] for point in hand["landmarks"]]
        )
    return np.median(np.asarray(frames, dtype=float), axis=0) if frames else None


def unit(vector: np.ndarray) -> np.ndarray:
    magnitude = np.linalg.norm(vector)
    return vector / magnitude if magnitude > 1e-12 else np.full(3, np.nan)


def palm_geometry(points: np.ndarray | None) -> dict[str, np.ndarray | float]:
    if points is None:
        missing = np.full(3, np.nan)
        return {"normal": missing, "direction": missing, "wrist": missing, "scale": float("nan")}
    wrist = points[0]
    index_mcp = points[5]
    middle_mcp = points[9]
    pinky_mcp = points[17]
    normal = unit(np.cross(index_mcp - wrist, pinky_mcp - wrist))
    direction = unit(middle_mcp - wrist)
    return {
        "normal": normal,
        "direction": direction,
        "wrist": wrist,
        "scale": float(np.linalg.norm(index_mcp - pinky_mcp)),
    }


def angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
        return float("nan")
    return math.degrees(math.acos(float(np.clip(np.dot(left, right), -1.0, 1.0))))


def tail_fraction(rows: list[dict], fraction: float = 0.6) -> list[dict]:
    if not rows:
        return []
    start = int(len(rows) * (1.0 - fraction))
    return rows[start:]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch-csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--camera-jsonl", type=Path, required=True)
    parser.add_argument("--sync", type=Path, help="Optional camera-watch sync JSON")
    parser.add_argument("--watch-trial", type=int, help="Long Watch trial ID; default is longest non-sync trial")
    parser.add_argument("--sensor-events", type=Path, help="Optional Watch sensor-events CSV with 800 Hz raw acceleration")
    parser.add_argument("--mmg-output", type=Path, help="Segmented raw-accelerometer CSV; requires --sensor-events")
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--quality-csv", type=Path, required=True)
    parser.add_argument("--drop-invalid", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.sensor_events) != bool(args.mmg_output):
        raise SystemExit("--sensor-events and --mmg-output must be supplied together")
    watch = pd.read_csv(args.watch_csv)
    missing = [column for column in SCHEMA if column not in watch.columns]
    if missing:
        raise SystemExit(f"Watch CSV is missing: {', '.join(missing)}")
    manifest = load_jsonl(args.manifest)
    camera = load_jsonl(args.camera_jsonl)
    sync = json.loads(args.sync.read_text(encoding="utf-8")) if args.sync else None
    if sync is None:
        print("Warning: no --sync supplied; relying on device wall clocks")

    candidates = [entry for entry in manifest if entry.get("kind") != "sync"]
    if args.watch_trial is not None:
        candidates = [entry for entry in candidates if int(entry["trial"]) == args.watch_trial]
    if not candidates:
        raise SystemExit("No matching continuous Watch trial found")
    entry = max(candidates, key=lambda item: int(item.get("sample_count", 0)))
    watch_trial_id = int(entry["trial"])
    long_trial = watch[watch["trial"] == watch_trial_id].sort_values("t").copy()
    if len(long_trial) < 100:
        raise SystemExit(f"Watch trial {watch_trial_id} has fewer than 100 samples")
    watch_times = mapped_watch_times(long_trial, entry)
    raw_events = None
    if args.sensor_events:
        sensor_events = pd.read_csv(args.sensor_events)
        event_columns = {"trial", "label", "stream", "t", "cm_timestamp", "unix_ns", "x", "y", "z"}
        missing_events = sorted(event_columns - set(sensor_events.columns))
        if missing_events:
            raise SystemExit(f"Sensor-events CSV is missing: {', '.join(missing_events)}")
        raw_events = sensor_events[
            (sensor_events.trial == watch_trial_id)
            & (sensor_events.stream == "batched_accelerometer")
        ].sort_values("unix_ns").copy()
        if raw_events.empty:
            raise SystemExit(f"Watch trial {watch_trial_id} has no batched_accelerometer events")

    prompted = [
        row for row in camera
        if row.get("protocol") == "mediapipe_imu_v1"
        and row.get("protocol_trial") is not None
        and row.get("protocol_phase") in {"relax", "pose", "recover"}
    ]
    trial_ids = sorted({int(row["protocol_trial"]) for row in prompted})
    if not trial_ids:
        raise SystemExit("Camera JSONL contains no completed MediaPipe IMU protocol trials")

    segmented = []
    segmented_raw = []
    quality_rows = []
    for output_trial, protocol_trial in enumerate(trial_ids, 1):
        rows = [row for row in prompted if int(row["protocol_trial"]) == protocol_trial]
        relax_rows = tail_fraction([row for row in rows if row["protocol_phase"] == "relax"])
        pose_rows = tail_fraction([row for row in rows if row["protocol_phase"] == "pose"])
        if not relax_rows or not pose_rows:
            continue
        label = str(rows[0]["commanded_label"])
        camera_phase_bounds = np.array([
            min(row["unix_ns"] for row in relax_rows) / 1e9,
            max(row["unix_ns"] for row in relax_rows) / 1e9,
            min(row["unix_ns"] for row in pose_rows) / 1e9,
            max(row["unix_ns"] for row in pose_rows) / 1e9,
        ])
        watch_phase_bounds = camera_to_watch(camera_phase_bounds, sync)
        watch_bounds = watch_phase_bounds[[0, 3]]
        selected = (watch_times >= watch_bounds[0]) & (watch_times <= watch_bounds[1])
        segment = long_trial.loc[selected, SCHEMA].copy()
        raw_segment = None
        raw_sample_rate = float("nan")
        if raw_events is not None:
            raw_times = raw_events.unix_ns.to_numpy(dtype=np.int64) / 1e9
            raw_selected = (raw_times >= watch_bounds[0]) & (raw_times <= watch_bounds[1])
            raw_segment = raw_events.loc[raw_selected].copy()
            if len(raw_segment) >= 2:
                raw_timestamps = raw_segment.cm_timestamp.to_numpy(dtype=float)
                raw_sample_rate = (len(raw_timestamps) - 1) / (
                    raw_timestamps[-1] - raw_timestamps[0]
                )

        relax_flex = median_flex(relax_rows)
        pose_flex = median_flex(pose_rows)
        flex_delta = {
            finger: pose_flex[finger] - relax_flex[finger]
            for finger in FINGERS
        }
        relax_geometry = palm_geometry(median_landmarks(relax_rows))
        pose_geometry = palm_geometry(median_landmarks(pose_rows))
        detection_fraction = np.mean([
            first_hand(row) is not None for row in relax_rows + pose_rows
        ])
        target_delta = flex_delta.get(label, 0.0) if label != "baseline" else 0.0
        max_flex_delta = max(flex_delta.values())
        compliance = (
            max_flex_delta < 0.12
            if label == "baseline"
            else target_delta >= 0.05
        )
        raw_valid = raw_segment is None or len(raw_segment) >= 300
        valid = len(segment) >= 100 and detection_fraction >= 0.80 and compliance and raw_valid

        quality = {
            "trial": output_trial,
            "protocol_trial": protocol_trial,
            "protocol_round": int(rows[0]["protocol_round"]),
            "label": label,
            "watch_source_trial": watch_trial_id,
            "sample_count": len(segment),
            "raw_accelerometer_sample_count": len(raw_segment) if raw_segment is not None else 0,
            "raw_accelerometer_sample_rate_hz": raw_sample_rate,
            "duration_s": float(watch_bounds[1] - watch_bounds[0]),
            "relax_start_t_s": 0.0,
            "relax_end_t_s": float(watch_phase_bounds[1] - watch_bounds[0]),
            "pose_start_t_s": float(watch_phase_bounds[2] - watch_bounds[0]),
            "pose_end_t_s": float(watch_phase_bounds[3] - watch_bounds[0]),
            "camera_detection_fraction": float(detection_fraction),
            "target_flex_delta": float(target_delta),
            "max_flex_delta": float(max_flex_delta),
            "command_compliance": bool(compliance),
            "valid": bool(valid),
            "palm_normal_change_deg": angle_degrees(
                relax_geometry["normal"],
                pose_geometry["normal"],
            ),
            "hand_direction_change_deg": angle_degrees(
                relax_geometry["direction"],
                pose_geometry["direction"],
            ),
            "wrist_displacement_normalized": float(
                np.linalg.norm(pose_geometry["wrist"] - relax_geometry["wrist"])
                / max(float(relax_geometry["scale"]), 1e-9)
            ),
        }
        for finger in FINGERS:
            quality[f"{finger}_flex_delta"] = flex_delta[finger]
        for prefix, geometry in (("relax", relax_geometry), ("pose", pose_geometry)):
            for axis, value in zip("xyz", geometry["normal"]):
                quality[f"{prefix}_palm_normal_{axis}"] = value
            for axis, value in zip("xyz", geometry["direction"]):
                quality[f"{prefix}_hand_direction_{axis}"] = value
        quality_rows.append(quality)

        if segment.empty or (args.drop_invalid and not valid):
            continue
        segment["trial"] = output_trial
        segment["label"] = label
        segment["t"] = watch_times[selected] - watch_bounds[0]
        segmented.append(segment)
        if raw_segment is not None and not raw_segment.empty:
            raw_segment["trial"] = output_trial
            raw_segment["label"] = label
            raw_segment["t"] = raw_segment.unix_ns.to_numpy(dtype=np.int64) / 1e9 - watch_bounds[0]
            segmented_raw.append(raw_segment)

    if not segmented:
        raise SystemExit("No camera trials overlapped the continuous Watch recording")
    output = pd.concat(segmented, ignore_index=True)[SCHEMA]
    quality_frame = pd.DataFrame(quality_rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    args.quality_csv.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output_csv, index=False)
    quality_frame.to_csv(args.quality_csv, index=False)
    if args.mmg_output:
        if not segmented_raw:
            raise SystemExit("No raw accelerometer samples overlapped the prompted trials")
        raw_output = pd.concat(segmented_raw, ignore_index=True)[
            ["trial", "label", "stream", "t", "cm_timestamp", "unix_ns", "x", "y", "z"]
        ]
        args.mmg_output.parent.mkdir(parents=True, exist_ok=True)
        raw_output.to_csv(args.mmg_output, index=False)

    valid_count = int(quality_frame.valid.sum())
    label_counts = output.groupby("label")["trial"].nunique().to_dict()
    print(f"Continuous Watch source trial: {watch_trial_id}")
    print(f"Virtual trials written: {output.trial.nunique()} ({label_counts})")
    print(f"MediaPipe quality pass: {valid_count}/{len(quality_frame)}")
    if args.mmg_output:
        print(
            "Raw accelerometer rate median: "
            f"{quality_frame.raw_accelerometer_sample_rate_hz.median():.1f} Hz"
        )
    print(
        "Palm-normal change median/95th: "
        f"{quality_frame.palm_normal_change_deg.median():.1f}/"
        f"{quality_frame.palm_normal_change_deg.quantile(0.95):.1f} deg"
    )
    print(f"Saved: {args.output_csv}")
    print(f"Saved: {args.quality_csv}")
    if args.mmg_output:
        print(f"Saved: {args.mmg_output}")


if __name__ == "__main__":
    main()
