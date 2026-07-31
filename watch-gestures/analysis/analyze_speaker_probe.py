#!/usr/bin/env python3
"""Gate Watch-speaker mechanical excitation with accelerometer lock-in detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def lock_in_amplitude(values: np.ndarray, timestamps: np.ndarray, frequency: float) -> float:
    centered = values - np.mean(values, axis=0, keepdims=True)
    reference = np.exp(-2j * np.pi * frequency * timestamps)
    axes = 2 * np.abs(np.sum(centered * reference[:, None], axis=0)) / len(timestamps)
    return float(np.linalg.norm(axes))


def analyze(events: pd.DataFrame, manifest: list[dict]) -> pd.DataFrame:
    rows = []
    entries = [entry for entry in manifest if entry.get("kind") == "speaker_probe"]
    if not entries:
        raise SystemExit("No speaker_probe trial found in the manifest")

    for entry in entries:
        trial_id = int(entry["trial"])
        experiment = entry.get("experiment", {})
        output_route = experiment.get("speaker_output_route", "unknown")
        system_output_volume = experiment.get("speaker_system_output_volume", np.nan)
        trial = events[events["trial"] == trial_id]
        acceleration = trial[trial["stream"] == "batched_accelerometer"].sort_values("cm_timestamp")
        starts = trial[trial["stream"] == "speaker_tone_start"].sort_values("cm_timestamp")
        ends = trial[trial["stream"] == "speaker_tone_end"].sort_values("cm_timestamp")
        if acceleration.empty:
            continue

        for _, start in starts.iterrows():
            frequency = float(start["x"])
            candidates = ends[
                (ends["x"] == frequency) & (ends["cm_timestamp"] > start["cm_timestamp"])
            ]
            if candidates.empty:
                continue
            end = candidates.iloc[0]
            window = acceleration[
                (acceleration["cm_timestamp"] >= float(start["cm_timestamp"]) + 0.25)
                & (acceleration["cm_timestamp"] <= float(end["cm_timestamp"]) - 0.10)
            ]
            if len(window) < 200:
                continue
            timestamps = window["cm_timestamp"].to_numpy(dtype=float)
            timestamps -= timestamps[0]
            values = window[["x", "y", "z"]].to_numpy(dtype=float)
            amplitude = lock_in_amplitude(values, timestamps, frequency)
            noise_frequencies = [
                candidate
                for candidate in [frequency - 7, frequency - 3, frequency + 3, frequency + 7]
                if candidate > 1
            ]
            noise = np.median(
                [lock_in_amplitude(values, timestamps, candidate) for candidate in noise_frequencies]
            )
            snr_db = 20 * np.log10(max(amplitude, 1e-12) / max(noise, 1e-12))
            rows.append(
                {
                    "trial": trial_id,
                    "frequency_hz": frequency,
                    "drive_amplitude": float(start["y"]),
                    "output_sample_rate_hz": float(start["z"]),
                    "output_route": output_route,
                    "system_output_volume": system_output_volume,
                    "accelerometer_amplitude_g": amplitude,
                    "local_noise_amplitude_g": noise,
                    "snr_db": snr_db,
                    "window_s": timestamps[-1] - timestamps[0],
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/speaker_probe_response.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = analyze(pd.read_csv(args.sensor_events), load_jsonl(args.manifest))
    if result.empty:
        raise SystemExit("Speaker markers were found, but no complete tone windows were analyzable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False, float_format=lambda value: f"{value:.5f}"))
    routes = sorted(set(result["output_route"].astype(str)))
    print(f"\nOutput route(s): {', '.join(routes)}")
    if any(route.lower() not in {"speaker", "builtin-speaker", "builtinspeaker"} for route in routes):
        print("Warning: verify playback used the Watch's built-in speaker before interpreting the gate.")
    strong = result[result["snr_db"] >= 10]
    print(f"\nFrequencies at >=10 dB SNR: {len(strong)}/{len(result)}")
    if strong.empty:
        print("GATE: FAIL - no clear speaker-to-chassis accelerometer response")
    else:
        print("GATE: PASS CANDIDATE - repeat the strong frequencies before stepped-sine work")
    print(f"Saved response table: {args.output}")


if __name__ == "__main__":
    main()
