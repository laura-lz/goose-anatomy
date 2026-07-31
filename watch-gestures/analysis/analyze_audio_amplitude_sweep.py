#!/usr/bin/env python3
"""Compare Apple Watch acoustic captures across chirp drive amplitudes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_audio_probe import analyze_signal, mono_float, playback_window, unwrap_bins


def companion_path(metadata_path: Path, kind: str, extension: str) -> Path:
    marker = "_metadata_"
    if marker not in metadata_path.name:
        raise SystemExit(f"Cannot derive companions from {metadata_path.name}")
    return metadata_path.with_name(metadata_path.name.replace(marker, f"_{kind}_")).with_suffix(extension)


def summarize(metadata_path: Path) -> dict:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_path = companion_path(metadata_path, "input", ".wav")
    reference_path = companion_path(metadata_path, "reference", ".wav")
    if not input_path.exists() or not reference_path.exists():
        raise SystemExit(f"Missing input/reference companion for {metadata_path.name}")

    input_rate, recorded = mono_float(input_path)
    reference_rate, reference = mono_float(reference_path)
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference sample-rate mismatch for {metadata_path.name}")
    frames = analyze_signal(recorded, reference, input_rate, metadata)
    playback = playback_window(frames, metadata)
    still = playback[(playback.playback_time_s >= 0.2) & (playback.playback_time_s < 2.0)]
    active = playback[playback.playback_time_s >= 2.2]
    still_diff = float(still.differential_energy.median())
    active_diff = float(active.differential_energy.median())
    still_p90 = float(still.differential_energy.quantile(0.9))
    active_p90 = float(active.differential_energy.quantile(0.9))
    frame_length = int(metadata.get("chirp_samples", len(reference)))
    peaks = unwrap_bins(playback.peak_bin.to_numpy(), frame_length)

    return {
        "amplitude": float(metadata.get("digital_chirp_peak", np.nan)),
        "media_volume": float(metadata.get("system_output_volume", np.nan)),
        "player_volume": float(metadata.get("player_volume", np.nan)),
        "mixer_volume": float(metadata.get("mixer_output_volume", np.nan)),
        "band_start_hz": float(metadata.get("start_frequency_hz", np.nan)),
        "band_end_hz": float(metadata.get("end_frequency_hz", np.nan)),
        "median_snr_db": float(playback.snr_db.median()),
        "peak_width_bins": float(playback.peak_width_bins.median()),
        "peak_jitter_bins": float(np.std(peaks[-100:], ddof=1)),
        "out_of_band_dbfs": float(playback.out_of_band_dbfs.median()),
        "out_to_in_band_db": float(playback.out_to_in_band_db.median()),
        "clipped_samples": int(playback.clipped_samples.sum()),
        "input_peak_abs": float(playback.input_peak_abs.max()),
        "median_motion_gain_db": float(20 * np.log10((active_diff + 1e-18) / (still_diff + 1e-18))),
        "p90_motion_gain_db": float(20 * np.log10((active_p90 + 1e-18) / (still_p90 + 1e-18))),
        "playback_onset_frame": int(playback.attrs["onset_frame"]),
        "metadata_file": metadata_path.name,
    }


def mark_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.sort_values("amplitude").reset_index(drop=True)
    minimum_width = float(frame.peak_width_bins.min())
    best_ratio = float(frame.out_to_in_band_db.min())
    frame["clean_candidate"] = (
        (frame.clipped_samples == 0)
        & (frame.input_peak_abs < 0.999)
        & (frame.peak_width_bins <= minimum_width + 1)
        & (frame.out_to_in_band_db <= best_ratio + 3)
    )
    return frame


def plot_sweep(frame: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    amplitude = frame.amplitude
    axes[0, 0].plot(amplitude, frame.median_snr_db, marker="o")
    axes[0, 0].set_ylabel("Direct-path SNR (dB)")
    axes[0, 1].plot(amplitude, frame.out_to_in_band_db, marker="o", label="Out / in")
    axes[0, 1].plot(amplitude, frame.out_of_band_dbfs, marker="s", label="Out absolute")
    axes[0, 1].set_ylabel("Spectral energy (dB)")
    axes[0, 1].legend()
    axes[1, 0].plot(amplitude, frame.peak_width_bins, marker="o", label="Width")
    axes[1, 0].plot(amplitude, frame.peak_jitter_bins, marker="s", label="Jitter")
    axes[1, 0].set_ylabel("Correlation bins")
    axes[1, 0].legend()
    axes[1, 1].plot(amplitude, frame.input_peak_abs, marker="o", label="Input peak FS")
    axes[1, 1].plot(amplitude, frame.clipped_samples, marker="s", label="Clipped samples")
    axes[1, 1].set_ylabel("Receive headroom")
    axes[1, 1].legend()
    for axis in axes.flat:
        axis.set_xlabel("Digital chirp amplitude")
        axis.grid(alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/results/audio_amplitude_sweep.csv"))
    parser.add_argument("--plot", type=Path, default=Path("analysis/results/audio_amplitude_sweep.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = mark_candidates(pd.DataFrame(summarize(path) for path in args.metadata))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    plot_sweep(frame, args.plot)
    print(frame.to_string(index=False, formatters={
        "amplitude": "{:.2f}".format,
        "media_volume": "{:.2f}".format,
        "median_snr_db": "{:.2f}".format,
        "peak_width_bins": "{:.2f}".format,
        "peak_jitter_bins": "{:.2f}".format,
        "out_of_band_dbfs": "{:.2f}".format,
        "out_to_in_band_db": "{:.2f}".format,
        "input_peak_abs": "{:.4f}".format,
    }))
    candidates = frame[frame.clean_candidate]
    if candidates.empty:
        print("No automatically clean amplitude candidate; inspect the curve before continuing")
    else:
        chosen = candidates.loc[candidates.median_snr_db.idxmax()]
        print(f"Candidate amplitude: {chosen.amplitude:.2f} (verify visually before the gate)")
    print(f"Saved: {args.output}")
    print(f"Saved: {args.plot}")


if __name__ == "__main__":
    main()
