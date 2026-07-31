#!/usr/bin/env python3
"""Report raw batched-accelerometer and timestamped haptic probe results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--device-motion", type=Path)
    return parser.parse_args()


def report_raw_probe(manifest: list[dict], events: pd.DataFrame, device_motion: pd.DataFrame | None) -> None:
    probes = [row for row in manifest if row.get("kind") == "probe_raw_accelerometer"]
    print("Probe A: high-rate raw accelerometer")
    if not probes:
        print("  NOT RUN")
        return

    probe = probes[-1]
    metrics = probe.get("probe_metrics", {})
    trial_events = events[
        (events["trial"] == int(probe["trial"]))
        & (events["stream"] == "batched_accelerometer")
    ].sort_values("cm_timestamp")
    if len(trial_events) > 1:
        timestamps = trial_events["cm_timestamp"].to_numpy(dtype=float)
        measured_rate = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    else:
        measured_rate = 0.0

    print(f"  supported flag: {metrics.get('accelerometer_supported')}")
    print(f"  authorization: {metrics.get('authorization_status')}")
    print(f"  workout active: {metrics.get('workout_active')}")
    print(f"  runtime error: {metrics.get('runtime_error', 'none')}")
    print(f"  samples: {len(trial_events)}")
    print(f"  actual rate: {measured_rate:.2f} Hz")
    print(f"  batches: {metrics.get('batch_count', 0)}")
    print(f"  mean samples/batch: {metrics.get('mean_samples_per_batch', 0):.1f}")
    print(f"  mean delivery interval: {metrics.get('mean_delivery_interval_s', 0):.3f} s")
    passed = len(trial_events) >= 100 and measured_rate >= 700 and not metrics.get("runtime_error")
    print(f"  GATE: {'PASS' if passed else 'FAIL'}")

    device_probes = [row for row in manifest if row.get("kind") == "probe_device_motion"]
    print("\n  Batched device motion:")
    if not device_probes or device_motion is None:
        print("    NOT RUN or --device-motion not supplied")
    else:
        device_probe = device_probes[-1]
        device_metrics = device_probe.get("probe_metrics", {})
        trial = device_motion[device_motion["trial"] == int(device_probe["trial"])].sort_values("t")
        rate = (len(trial) - 1) / (trial["t"].iloc[-1] - trial["t"].iloc[0]) if len(trial) > 1 else 0
        print(f"    samples: {len(trial)}")
        print(f"    actual rate: {rate:.2f} Hz")
        print(f"    batches: {device_metrics.get('batch_count', 0)}")
        print(f"    mean samples/batch: {device_metrics.get('mean_samples_per_batch', 0):.1f}")
        print(f"    mean delivery interval: {device_metrics.get('mean_delivery_interval_s', 0):.3f} s")


def report_haptics(events: pd.DataFrame) -> None:
    markers = events[events["stream"].str.startswith("haptic_", na=False)]
    print("\nProbe C: Taptic Engine response")
    if markers.empty:
        print("  NOT RUN")
        return

    result_rows = []
    for _, marker in markers.iterrows():
        trial = events[events["trial"] == marker["trial"]]
        stream_name = "batched_accelerometer" if (trial["stream"] == "batched_accelerometer").any() else "accelerometer"
        accelerometer = trial[trial["stream"] == stream_name].sort_values("cm_timestamp")
        timestamp = float(marker["cm_timestamp"])
        pre = accelerometer[
            (accelerometer["cm_timestamp"] >= timestamp - 0.12)
            & (accelerometer["cm_timestamp"] < timestamp)
        ]
        post = accelerometer[
            (accelerometer["cm_timestamp"] >= timestamp)
            & (accelerometer["cm_timestamp"] <= timestamp + 0.6)
        ]
        if post.empty:
            continue
        baseline = pre[["x", "y", "z"]].mean().to_numpy(dtype=float) if not pre.empty else np.zeros(3)
        response = post[["x", "y", "z"]].to_numpy(dtype=float) - baseline
        magnitude = np.linalg.norm(response, axis=1)
        result_rows.append(
            {
                "haptic": marker["stream"].removeprefix("haptic_"),
                "interval_ms": float(marker["x"]) * 1_000,
                "peak_g": float(np.max(magnitude)),
                "rms_g": float(np.sqrt(np.mean(magnitude * magnitude))),
            }
        )

    if not result_rows:
        print("  Markers found, but no accelerometer windows followed them.")
        return
    summary = pd.DataFrame(result_rows).groupby(["haptic", "interval_ms"])[["peak_g", "rms_g"]].agg(["mean", "std"])
    print(summary.round(5).to_string())


def main() -> None:
    args = parse_args()
    manifest = load_jsonl(args.manifest)
    events = pd.read_csv(args.sensor_events)
    device_motion = pd.read_csv(args.device_motion) if args.device_motion else None
    report_raw_probe(manifest, events, device_motion)
    report_haptics(events)


if __name__ == "__main__":
    main()
