#!/usr/bin/env python3
"""Distinguish residual profile translation from cadence-locked echo changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt
from scipy.stats import spearmanr

from analyze_audio_probe import analyze_signal, circular_profile, mono_float, playback_window
from analyze_cadence_gate import (
    HAND_BIN_END,
    HAND_BIN_START,
    companion_path,
    discover_metadata,
    prepare_echo_representations,
    spectral_summary,
    trimmed,
)


def circular_samples(profile: np.ndarray, positions: np.ndarray) -> np.ndarray:
    lower = np.floor(positions).astype(int)
    fraction = positions - lower
    return (
        (1 - fraction) * profile[lower % len(profile)]
        + fraction * profile[(lower + 1) % len(profile)]
    )


def parabolic_peak(magnitude: np.ndarray, index: int) -> float:
    left = magnitude[(index - 1) % len(magnitude)]
    center = magnitude[index]
    right = magnitude[(index + 1) % len(magnitude)]
    denominator = left - 2 * center + right
    if abs(denominator) < 1e-18:
        return float(index)
    correction = 0.5 * (left - right) / denominator
    return float(index + np.clip(correction, -0.5, 0.5))


def fractional_aligned_profiles(
    recorded: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    metadata: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    frame_length = int(metadata.get("chirp_samples", len(reference)))
    frame_count = len(recorded) // frame_length
    low = float(metadata["start_frequency_hz"])
    high = float(metadata["end_frequency_hz"])
    sos = butter(5, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, recorded)
    filtered_reference = sosfiltfilt(sos, reference[:frame_length])
    profiles = np.stack([
        circular_profile(
            filtered[index * frame_length:(index + 1) * frame_length],
            filtered_reference,
        )
        for index in range(frame_count)
    ])

    global_peaks = np.argmax(np.abs(profiles), axis=1)
    baseline_count = min(frame_count, int(round(2 * sample_rate / frame_length)))
    anchor = int(np.bincount(global_peaks[:baseline_count], minlength=frame_length).argmax())
    search = (anchor + np.arange(-8, 9)) % frame_length
    integer_peaks = search[np.argmax(np.abs(profiles[:, search]), axis=1)]
    fractional_peaks = np.asarray([
        parabolic_peak(np.abs(profile), int(peak))
        for profile, peak in zip(profiles, integer_peaks)
    ])
    offsets = np.arange(60)
    aligned = np.stack([
        circular_samples(profile, peak + offsets)
        for profile, peak in zip(profiles, fractional_peaks)
    ])

    metrics = analyze_signal(recorded, reference, sample_rate, metadata)
    playback = playback_window(metrics, metadata)
    onset = int(playback.attrs["onset_frame"])
    count = min(len(playback), len(aligned) - onset)
    frame_rate = sample_rate / frame_length
    return (
        aligned[onset:onset + count],
        integer_peaks[onset:onset + count],
        fractional_peaks[onset:onset + count],
        frame_rate,
    )


def complex_amplitude(values: np.ndarray, sample_rate: float, target: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = values - np.mean(values, axis=0, keepdims=True)
    time = np.arange(len(values)) / sample_rate
    reference = np.exp(-2j * np.pi * target * time)
    return 2 * np.sum(values * reference[:, None], axis=0) / len(values)


def phase_fold(values: np.ndarray, sample_rate: float, target: float, bins: int = 40) -> np.ndarray:
    phase = (np.arange(len(values)) * target / sample_rate) % 1
    folded = np.empty((bins, values.shape[1]))
    for index in range(bins):
        selected = (phase >= index / bins) & (phase < (index + 1) / bins)
        folded[index] = np.mean(values[selected], axis=0)
    return folded


def summarize(metadata_path: Path) -> tuple[dict, np.ndarray]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    target = metadata.get("commanded_cycle_frequency_hz")
    if metadata.get("stage") != "cadence" or target is None:
        raise ValueError("Mechanism analysis requires a moving cadence capture")
    target = float(target)
    input_rate, recorded = mono_float(companion_path(metadata_path, "input", ".wav"))
    reference_rate, reference = mono_float(companion_path(metadata_path, "reference", ".wav"))
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference rate mismatch for {metadata_path.name}")

    aligned, integer_peaks, fractional_peaks, frame_rate = fractional_aligned_profiles(
        recorded, reference, input_rate, metadata
    )
    magnitude = median_filter(np.abs(aligned), size=(3, 1), mode="nearest")
    log_magnitude = np.log10(magnitude + 1e-12)
    normalized = log_magnitude - log_magnitude[:, [0]]
    normalized = trimmed(normalized, frame_rate)
    direct = trimmed(log_magnitude[:, [0]], frame_rate)

    hand = normalized[:, HAND_BIN_START:HAND_BIN_END]
    near = normalized[:, 1:HAND_BIN_START]
    fractional_stats = spectral_summary(hand, frame_rate, target)
    (
        integer_hand,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = prepare_echo_representations(recorded, reference, input_rate, metadata)
    integer_stats = spectral_summary(trimmed(integer_hand, frame_rate), frame_rate, target)

    coefficient = complex_amplitude(normalized, frame_rate, target)
    modulation = np.abs(coefficient)
    mean_profile = np.mean(normalized, axis=0)
    gradient = np.abs(np.gradient(mean_profile))
    correlation, correlation_p = spearmanr(gradient[1:57], modulation[1:57])

    centered_gradient = gradient[1:57] - np.mean(gradient[1:57])
    centered_modulation = modulation[1:57] - np.mean(modulation[1:57])
    slope = np.sum(centered_gradient * centered_modulation) / (
        np.sum(centered_gradient * centered_gradient) + 1e-24
    )
    predicted = np.mean(modulation[1:57]) + slope * centered_gradient
    residual = modulation[1:57] - predicted
    near_residual = residual[:HAND_BIN_START - 1]
    hand_residual = residual[HAND_BIN_START - 1:HAND_BIN_END - 1]

    folded = phase_fold(normalized, frame_rate, target)
    folded_delta = folded - np.mean(folded, axis=0, keepdims=True)
    hand_weights = np.abs(folded_delta[:, HAND_BIN_START:HAND_BIN_END])
    hand_bins = np.arange(HAND_BIN_START, HAND_BIN_END)
    centroids = np.sum(hand_weights * hand_bins[None, :], axis=1) / (
        np.sum(hand_weights, axis=1) + 1e-24
    )
    peak_bins = hand_bins[np.argmax(hand_weights, axis=1)]

    hand_amplitudes = np.sort(modulation[HAND_BIN_START:HAND_BIN_END])[-5:]
    near_amplitudes = np.sort(modulation[1:HAND_BIN_START])[-5:]
    direct_amplitude = float(np.abs(complex_amplitude(direct, frame_rate, target))[0])
    integer_fraction = trimmed(
        (fractional_peaks - integer_peaks)[:, None], frame_rate
    )
    peak_shift_stats = spectral_summary(integer_fraction, frame_rate, target)
    peak_shift_amplitude = float(
        np.abs(complex_amplitude(integer_fraction, frame_rate, target))[0]
    )
    summary = {
        "condition": metadata["cadence_condition"],
        "frequency_hz": target,
        "integer_top5_snr_db": integer_stats["top5_bin_snr_db"],
        "fractional_top5_snr_db": fractional_stats["top5_bin_snr_db"],
        "fractional_minus_integer_snr_db": (
            fractional_stats["top5_bin_snr_db"] - integer_stats["top5_bin_snr_db"]
        ),
        "fractional_peak_rms_bins": float(np.sqrt(np.mean(integer_fraction ** 2))),
        "fractional_peak_cadence_snr_db": peak_shift_stats["max_bin_snr_db"],
        "fractional_peak_cadence_amplitude_bins": peak_shift_amplitude,
        "gradient_modulation_spearman": float(correlation),
        "gradient_modulation_p": float(correlation_p),
        "hand_modulation_depth_db": float(20 * np.median(hand_amplitudes)),
        "near_case_modulation_depth_db": float(20 * np.median(near_amplitudes)),
        "direct_modulation_depth_db": float(20 * direct_amplitude),
        "hand_gradient_residual_top5": float(np.median(np.sort(hand_residual)[-5:])),
        "near_gradient_residual_top5": float(np.median(np.sort(near_residual)[-5:])),
        "dynamic_centroid_span_bins": float(np.max(centroids) - np.min(centroids)),
        "dynamic_peak_span_bins": int(np.max(peak_bins) - np.min(peak_bins)),
        "metadata_file": metadata_path.name,
    }
    return summary, folded_delta


def plot_phase_profiles(results: list[tuple[dict, np.ndarray]], path: Path) -> None:
    figure, axes = plt.subplots(len(results), 1, figsize=(10, 8), constrained_layout=True)
    axes = np.atleast_1d(axes)
    maximum = max(float(np.quantile(np.abs(folded), 0.995)) for _, folded in results)
    for axis, (summary, folded) in zip(axes, results):
        image = axis.imshow(
            folded.T,
            aspect="auto",
            origin="lower",
            extent=(0, 1, 0, folded.shape[1] - 1),
            cmap="RdBu_r",
            vmin=-maximum,
            vmax=maximum,
        )
        axis.axhline(HAND_BIN_START, color="black", linestyle="--", linewidth=1)
        axis.axhline(HAND_BIN_END - 1, color="black", linestyle="--", linewidth=1)
        axis.set_title(f"{summary['frequency_hz']:.1f} Hz, fractionally direct-path aligned")
        axis.set_ylabel("Range bin")
    axes[-1].set_xlabel("Open-close-open cycle phase")
    figure.colorbar(image, ax=axes, label="Mean-centered log echo magnitude")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis/results/cadence_mechanism.csv"),
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("analysis/results/cadence_mechanism.png"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_paths = discover_metadata(args.directory)
    results = []
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("commanded_cycle_frequency_hz") is not None:
            results.append(summarize(metadata_path))
    if not results:
        raise SystemExit("No moving cadence captures found")
    results.sort(key=lambda item: item[0]["frequency_hz"])
    frame = pd.DataFrame(summary for summary, _ in results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    plot_phase_profiles(results, args.plot)
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"Saved: {args.output}")
    print(f"Saved: {args.plot}")


if __name__ == "__main__":
    main()
