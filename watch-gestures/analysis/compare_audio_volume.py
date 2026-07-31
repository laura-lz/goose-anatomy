#!/usr/bin/env python3
"""Verify Watch media-volume changes using paired acoustic captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_audio_probe import analyze_signal, mono_float, playback_window


def companion_path(metadata_path: Path, kind: str) -> Path:
    marker = "_metadata_"
    if marker not in metadata_path.name:
        raise SystemExit(f"Cannot derive {kind} WAV from {metadata_path.name}")
    return metadata_path.with_name(metadata_path.name.replace(marker, f"_{kind}_")).with_suffix(".wav")


def summarize(name: str, metadata_path: Path) -> dict:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_rate, recorded = mono_float(companion_path(metadata_path, "input"))
    reference_rate, reference = mono_float(companion_path(metadata_path, "reference"))
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference sample-rate mismatch for {metadata_path.name}")

    frames = analyze_signal(recorded, reference, input_rate, metadata)
    playback = playback_window(frames, metadata)
    return {
        "condition": name,
        "reported_media_volume": float(metadata.get("system_output_volume", np.nan)),
        "digital_amplitude": float(metadata.get("digital_chirp_peak", np.nan)),
        "band_start_hz": float(metadata.get("start_frequency_hz", np.nan)),
        "band_end_hz": float(metadata.get("end_frequency_hz", np.nan)),
        "in_band_dbfs_like": float(10 * np.log10(playback.in_band_power.median() + 1e-18)),
        "out_band_dbfs_like": float(10 * np.log10(playback.out_of_band_power.median() + 1e-18)),
        "direct_peak": float(playback.peak_magnitude.median()),
        "direct_snr_db": float(playback.snr_db.median()),
        "raw_input_peak": float(playback.input_peak_abs.max()),
        "metadata_file": metadata_path.name,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--low", type=Path, required=True, help="Metadata captured at low media volume")
    parser.add_argument("--high", type=Path, required=True, help="Metadata captured at high media volume")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.DataFrame([summarize("low", args.low), summarize("high", args.high)])
    for column in ("digital_amplitude", "band_start_hz", "band_end_hz"):
        if not np.isclose(frame.iloc[0][column], frame.iloc[1][column]):
            raise SystemExit(f"Paired captures must use the same {column.replace('_', ' ')}")

    received_delta = float(frame.iloc[1].in_band_dbfs_like - frame.iloc[0].in_band_dbfs_like)
    direct_delta = float(20 * np.log10(
        (frame.iloc[1].direct_peak + 1e-18) / (frame.iloc[0].direct_peak + 1e-18)
    ))
    print(frame.to_string(index=False, formatters={
        "reported_media_volume": "{:.2f}".format,
        "digital_amplitude": "{:.2f}".format,
        "in_band_dbfs_like": "{:.2f}".format,
        "out_band_dbfs_like": "{:.2f}".format,
        "direct_peak": "{:.6f}".format,
        "direct_snr_db": "{:.2f}".format,
        "raw_input_peak": "{:.4f}".format,
    }))
    print(f"Received in-band change, high - low: {received_delta:+.2f} dB")
    print(f"Direct correlation-peak change: {direct_delta:+.2f} dB")
    if received_delta >= 3:
        print("VOLUME CHECK: PASS - the high setting produced a measurable output increase")
    elif received_delta <= 1:
        print("VOLUME CHECK: FAIL - no meaningful output increase was measured")
    else:
        print("VOLUME CHECK: INCONCLUSIVE - repeat with a larger slider separation")
    if frame.reported_media_volume.nunique(dropna=False) == 1:
        print("NOTE: watchOS reported the same outputVolume for both captures; treat that field as stale")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        frame.assign(
            received_delta_db=[np.nan, received_delta],
            direct_peak_delta_db=[np.nan, direct_delta],
        ).to_csv(args.output, index=False)
        print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
