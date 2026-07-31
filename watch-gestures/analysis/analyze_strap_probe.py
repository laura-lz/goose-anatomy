#!/usr/bin/env python3
"""Measure relaxed chassis-response shifts caused by watch strap tension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lock_in(values: np.ndarray, times: np.ndarray, frequency: float) -> float:
    centered = values - np.mean(values, axis=0, keepdims=True)
    phase = np.exp(-2j * np.pi * frequency * times)
    amplitudes = 2 * np.abs(np.mean(centered * phase[:, None], axis=0))
    return float(np.linalg.norm(amplitudes))


def extract(events: pd.DataFrame, manifest: list[dict]) -> pd.DataFrame:
    rows = []
    for entry in manifest:
        if entry.get("kind") != "strap_probe":
            continue
        trial = int(entry["trial"])
        experiment = entry.get("experiment", {})
        strap = experiment.get("strap_tension", "unknown")
        accel = events[(events.trial == trial) & (events.stream == "batched_accelerometer")]
        starts = events[(events.trial == trial) & (events.stream == "strap_tone_start")]
        ends = events[(events.trial == trial) & (events.stream == "strap_tone_end")]
        for start in starts.itertuples(index=False):
            matching = ends[(ends.cm_timestamp > start.cm_timestamp) & np.isclose(ends.x, start.x)]
            if matching.empty:
                continue
            end = float(matching.iloc[0].cm_timestamp)
            window = accel[(accel.cm_timestamp >= start.cm_timestamp + 0.20) & (accel.cm_timestamp <= end - 0.08)]
            if len(window) < 150:
                continue
            times = window.cm_timestamp.to_numpy(float)
            times -= times[0]
            values = window[["x", "y", "z"]].to_numpy(float)
            frequency = float(start.x)
            amplitude = lock_in(values, times, frequency)
            noise = np.median(
                [
                    lock_in(values, times, candidate)
                    for candidate in [frequency - 3, frequency + 3, frequency - 7, frequency + 7]
                    if candidate > 1
                ]
            )
            rows.append(
                {
                    "trial": trial,
                    "strap_tension": strap,
                    "frequency_hz": frequency,
                    "response_g": amplitude,
                    "noise_g": noise,
                    "snr_db": 20 * np.log10((amplitude + 1e-12) / (noise + 1e-12)),
                }
            )
    return pd.DataFrame(rows)


def report(frame: pd.DataFrame) -> None:
    print("Trials per strap condition:")
    print(frame.groupby("strap_tension").trial.nunique().to_string())
    print("\nPeak sampled response by trial:")
    peaks = frame.loc[frame.groupby("trial").response_g.idxmax(), ["trial", "strap_tension", "frequency_hz", "response_g", "snr_db"]]
    print(peaks.to_string(index=False))
    print("\nMedian response peak by strap condition:")
    print(peaks.groupby("strap_tension")[["frequency_hz", "response_g"]].median().to_string())
    if frame.strap_tension.nunique() < 3 or frame.groupby("strap_tension").trial.nunique().min() < 2:
        print("\nCollect at least two complete sweeps for loose, medium, and tight before judging the confound.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/strap_probe_results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = extract(pd.read_csv(args.sensor_events), load_jsonl(args.manifest))
    if frame.empty:
        raise SystemExit("No complete strap_probe tone windows found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    report(frame)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
