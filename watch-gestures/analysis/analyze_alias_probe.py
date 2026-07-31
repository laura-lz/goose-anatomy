#!/usr/bin/env python3
"""Detect deliberate undersampling of above-Nyquist speaker tones."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def predicted_alias(drive_frequency: float, sample_rate: float) -> float:
    return abs((drive_frequency + sample_rate / 2) % sample_rate - sample_rate / 2)


def lock_in(values: np.ndarray, times: np.ndarray, frequency: float) -> float:
    centered = values - np.mean(values, axis=0, keepdims=True)
    phase = np.exp(-2j * np.pi * frequency * times)
    axis_amplitudes = 2 * np.abs(np.mean(centered * phase[:, None], axis=0))
    return float(np.linalg.norm(axis_amplitudes))


def marker_pairs(events: pd.DataFrame, trial: int) -> list[tuple[float, float, float]]:
    markers = events[(events.trial == trial) & events.stream.isin(["alias_tone_start", "alias_tone_end"])]
    starts = markers[markers.stream == "alias_tone_start"].sort_values("cm_timestamp")
    ends = markers[markers.stream == "alias_tone_end"].sort_values("cm_timestamp")
    pairs = []
    for start in starts.itertuples(index=False):
        candidates = ends[(ends.cm_timestamp > start.cm_timestamp) & (np.isclose(ends.x, start.x))]
        if not candidates.empty:
            pairs.append((float(start.x), float(start.cm_timestamp), float(candidates.iloc[0].cm_timestamp)))
    return pairs


def analyze(events: pd.DataFrame, manifest: list[dict]) -> pd.DataFrame:
    rows = []
    for entry in manifest:
        if entry.get("kind") != "alias_probe":
            continue
        trial = int(entry["trial"])
        accel = events[(events.trial == trial) & (events.stream == "batched_accelerometer")]
        if len(accel) < 500:
            continue
        timestamps = accel.cm_timestamp.to_numpy(float)
        positive_steps = np.diff(timestamps)
        positive_steps = positive_steps[positive_steps > 0]
        sample_rate = 1 / np.median(positive_steps)
        experiment = entry.get("experiment", {})
        for drive, start, end in marker_pairs(events, trial):
            window = accel[(accel.cm_timestamp >= start + 0.25) & (accel.cm_timestamp <= end - 0.10)]
            if len(window) < 200:
                continue
            times = window.cm_timestamp.to_numpy(float)
            times -= times[0]
            values = window[["x", "y", "z"]].to_numpy(float)
            alias = predicted_alias(drive, sample_rate)
            amplitude = lock_in(values, times, alias)
            offsets = [1.5, 3.0, 7.0] if alias < 12 else [3.0, 7.0, 11.0]
            noise_frequencies = [
                frequency
                for offset in offsets
                for frequency in (alias - offset, alias + offset)
                if 0.5 < frequency < sample_rate / 2 - 0.5
            ]
            noise = float(np.median([lock_in(values, times, frequency) for frequency in noise_frequencies]))
            snr_db = 20 * np.log10((amplitude + 1e-12) / (noise + 1e-12))
            rows.append(
                {
                    "trial": trial,
                    "drive_frequency_hz": drive,
                    "sample_rate_hz": sample_rate,
                    "predicted_alias_hz": alias,
                    "alias_amplitude_g": amplitude,
                    "local_noise_g": noise,
                    "snr_db": snr_db,
                    "detected_10db": snr_db >= 10,
                    "strap_tension": experiment.get("strap_tension", "unknown"),
                    "speaker_output_route": experiment.get("speaker_output_route", "unknown"),
                    "speaker_system_output_volume": experiment.get("speaker_system_output_volume", np.nan),
                }
            )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/alias_probe_results.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = analyze(pd.read_csv(args.sensor_events), load_jsonl(args.manifest))
    if results.empty:
        raise SystemExit("No complete alias_probe tone windows found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(results[["drive_frequency_hz", "predicted_alias_hz", "alias_amplitude_g", "snr_db", "detected_10db"]].to_string(index=False))
    by_tone = (
        results.groupby("drive_frequency_hz", as_index=False)
        .agg(
            repetitions=("trial", "nunique"),
            predicted_alias_hz=("predicted_alias_hz", "median"),
            median_alias_amplitude_g=("alias_amplitude_g", "median"),
            median_snr_db=("snr_db", "median"),
        )
    )
    by_tone["detected_10db"] = by_tone.median_snr_db >= 10
    reference_amplitude = max(float(by_tone.iloc[0].median_alias_amplitude_g), 1e-12)
    by_tone["amplitude_vs_lowest_drive_db"] = 20 * np.log10(
        (by_tone.median_alias_amplitude_g + 1e-12) / reference_amplitude
    )
    by_tone["valid_midband_target"] = (
        (by_tone.predicted_alias_hz >= 50)
        & (by_tone.predicted_alias_hz <= 350)
    )
    print("\nAggregate by distinct drive tone:")
    print(by_tone.to_string(index=False))
    valid = by_tone[by_tone.valid_midband_target]
    detected = valid[valid.detected_10db]
    detections = len(detected)
    broadband = bool((detected.drive_frequency_hz >= 2_500).any())
    low_control = bool((detected.drive_frequency_hz <= 1_100).any())
    if broadband and low_control:
        print(
            "GATE: BROADBAND PASS CANDIDATE - a >=2500 Hz drive and a low-frequency control "
            "both produce mid-band aliases above 10 dB"
        )
    elif detections >= 2:
        print(
            f"GATE: LIMITED PASS - {detections}/{len(valid)} valid mid-band tones pass, "
            "but no >=2500 Hz broadband result is confirmed"
        )
    elif detections:
        print(f"GATE: WEAK - only {detections}/{len(valid)} valid mid-band tones have median SNR above 10 dB")
    else:
        print("GATE: FAIL - no valid mid-band target has median predicted-alias SNR above 10 dB")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
