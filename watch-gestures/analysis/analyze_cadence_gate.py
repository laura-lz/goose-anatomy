#!/usr/bin/env python3
"""Test whether finger-only motion periodically modulates Watch echo profiles."""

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
from scipy.signal import periodogram

from analyze_audio_probe import extract_aligned_profiles, mono_float, playback_window, analyze_signal


HAND_BIN_START = 14
HAND_BIN_END = 57
TEST_FREQUENCIES = (0.7, 1.0, 1.3)
TRIM_SECONDS = 3.0


def companion_path(metadata_path: Path, kind: str, extension: str) -> Path:
    marker = "_metadata_"
    if marker not in metadata_path.name:
        raise SystemExit(f"Cannot derive companion paths from {metadata_path.name}")
    return metadata_path.with_name(
        metadata_path.name.replace(marker, f"_{kind}_")
    ).with_suffix(extension)


def discover_metadata(directory: Path) -> list[Path]:
    captures: dict[str, Path] = {}
    for path in sorted(directory.glob("audio_gate_cadence*_metadata_*.json")):
        capture_stem = path.name.split("_metadata_", 1)[0]
        captures[capture_stem] = path
    return list(captures.values())


def spectral_summary(values: np.ndarray, sample_rate: float, target: float) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values - np.mean(values, axis=0, keepdims=True)
    time = np.linspace(-1.0, 1.0, len(values))
    slopes = np.sum(time[:, None] * values, axis=0) / np.sum(time * time)
    values = values - time[:, None] * slopes[None, :]
    frequencies, psd = periodogram(
        values,
        fs=sample_rate,
        window="hann",
        detrend=False,
        scaling="spectrum",
        axis=0,
    )
    target_index = int(np.argmin(np.abs(frequencies - target)))
    noise_band = (
        (frequencies >= max(0.2, target - 0.4))
        & (frequencies <= target + 0.4)
        & (np.abs(frequencies - target) >= 0.10)
    )
    if noise_band.sum() < 4:
        raise SystemExit("Capture is too short to estimate cadence spectral noise")
    noise = np.median(psd[noise_band], axis=0) + 1e-24
    bin_snr = 10 * np.log10((psd[target_index] + 1e-24) / noise)
    aggregate = np.median(psd, axis=1)
    aggregate_noise = float(np.median(aggregate[noise_band]) + 1e-24)
    aggregate_snr = 10 * np.log10((float(aggregate[target_index]) + 1e-24) / aggregate_noise)
    strongest = np.argsort(bin_snr)[-min(5, len(bin_snr)):]
    search = (frequencies >= 0.3) & (frequencies <= 3.0)
    peak_frequency = float(frequencies[np.flatnonzero(search)[np.argmax(aggregate[search])]])
    return {
        "aggregate_snr_db": float(aggregate_snr),
        "top5_bin_snr_db": float(np.median(bin_snr[strongest])),
        "max_bin_snr_db": float(np.max(bin_snr)),
        "bins_over_6db": int(np.sum(bin_snr >= 6.0)),
        "peak_frequency_hz": peak_frequency,
    }


def prepare_echo_representations(
    recorded: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    metadata: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, dict[str, float]]:
    metrics = analyze_signal(recorded, reference, sample_rate, metadata)
    playback = playback_window(metrics, metadata)
    onset = int(playback.attrs["onset_frame"])
    aligned, peaks, magnitudes, snrs, widths = extract_aligned_profiles(
        recorded, reference, sample_rate, metadata
    )
    count = min(len(playback), len(aligned) - onset)
    aligned = aligned[onset:onset + count]
    peaks = peaks[onset:onset + count]
    magnitudes = magnitudes[onset:onset + count]

    magnitude_profiles = median_filter(np.abs(aligned), size=(3, 1), mode="nearest")
    normalized = np.log10(magnitude_profiles + 1e-12) - np.log10(
        magnitude_profiles[:, [0]] + 1e-12
    )
    original = normalized[:, HAND_BIN_START:HAND_BIN_END]
    differential = np.diff(original, axis=0, prepend=original[[0]])
    near_case = normalized[:, 1:HAND_BIN_START]
    near_case_differential = np.diff(near_case, axis=0, prepend=near_case[[0]])
    direct_path = np.log10(magnitude_profiles[:, [0]] + 1e-12)
    frame_rate = sample_rate / int(metadata.get("chirp_samples", len(reference)))
    diagnostics = {
        "median_direct_snr_db": float(np.median(snrs[onset:onset + count])),
        "direct_peak_jitter_bins": float(np.std(peaks, ddof=1)) if len(peaks) > 1 else 0.0,
        "median_peak_width_bins": float(np.median(widths[onset:onset + count])),
    }
    return (
        original,
        differential,
        near_case,
        near_case_differential,
        direct_path,
        frame_rate,
        diagnostics,
    )


def trimmed(values: np.ndarray, sample_rate: float) -> np.ndarray:
    trim = int(round(TRIM_SECONDS * sample_rate))
    if len(values) <= 2 * trim + int(10 * sample_rate):
        raise SystemExit("Cadence capture is too short after trimming startup and tail")
    return values[trim:-trim]


def imu_summary(path: Path, target: float) -> dict[str, float]:
    if not path.exists():
        return {
            "imu_sample_rate_hz": np.nan,
            "imu_sample_coverage": np.nan,
            "imu_max_gap_s": np.nan,
            "imu_rotation_snr_db": np.nan,
            "imu_user_accel_snr_db": np.nan,
        }
    frame = pd.read_csv(path)
    if len(frame) < 100 or "t" not in frame:
        return {
            "imu_sample_rate_hz": np.nan,
            "imu_sample_coverage": np.nan,
            "imu_max_gap_s": np.nan,
            "imu_rotation_snr_db": np.nan,
            "imu_user_accel_snr_db": np.nan,
        }
    time = frame.t.to_numpy(dtype=float)
    intervals = np.diff(time)
    sample_period = float(np.median(intervals))
    sample_rate = 1.0 / sample_period
    uniform_time = np.arange(time[0], time[-1] + sample_period / 2, sample_period)
    keep = (
        (uniform_time >= time[0] + TRIM_SECONDS)
        & (uniform_time <= time[-1] - TRIM_SECONDS)
    )
    rotation_raw = frame[["rrx", "rry", "rrz"]].to_numpy(dtype=float)
    acceleration_raw = frame[["uax", "uay", "uaz"]].to_numpy(dtype=float)
    rotation = np.column_stack([
        np.interp(uniform_time, time, rotation_raw[:, axis]) for axis in range(3)
    ])[keep]
    acceleration = np.column_stack([
        np.interp(uniform_time, time, acceleration_raw[:, axis]) for axis in range(3)
    ])[keep]
    rotation_stats = spectral_summary(rotation, sample_rate, target)
    acceleration_stats = spectral_summary(acceleration, sample_rate, target)
    return {
        "imu_sample_rate_hz": sample_rate,
        "imu_sample_coverage": len(time) / len(uniform_time),
        "imu_max_gap_s": float(np.max(intervals)),
        "imu_rotation_snr_db": rotation_stats["max_bin_snr_db"],
        "imu_user_accel_snr_db": acceleration_stats["max_bin_snr_db"],
    }


def analyze_capture(metadata_path: Path) -> list[dict]:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("stage") != "cadence":
        raise SystemExit(f"Not a cadence capture: {metadata_path.name}")
    input_path = companion_path(metadata_path, "input", ".wav")
    reference_path = companion_path(metadata_path, "reference", ".wav")
    imu_path = companion_path(metadata_path, "imu", ".csv")
    for path in (input_path, reference_path):
        if not path.exists():
            raise SystemExit(f"Missing companion file: {path}")

    input_rate, recorded = mono_float(input_path)
    reference_rate, reference = mono_float(reference_path)
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference sample-rate mismatch for {metadata_path.name}")
    (
        original,
        differential,
        near_case,
        near_case_differential,
        direct_path,
        frame_rate,
        diagnostics,
    ) = prepare_echo_representations(recorded, reference, input_rate, metadata)
    original = trimmed(original, frame_rate)
    differential = trimmed(differential, frame_rate)
    near_case = trimmed(near_case, frame_rate)
    near_case_differential = trimmed(near_case_differential, frame_rate)
    direct_path = trimmed(direct_path, frame_rate)
    commanded = metadata.get("commanded_cycle_frequency_hz")
    evaluation_frequencies = TEST_FREQUENCIES if commanded is None else (float(commanded),)
    rows = []
    for target in evaluation_frequencies:
        original_stats = spectral_summary(original, frame_rate, target)
        differential_stats = spectral_summary(differential, frame_rate, target)
        near_case_stats = spectral_summary(near_case, frame_rate, target)
        near_case_differential_stats = spectral_summary(
            near_case_differential, frame_rate, target
        )
        direct_path_stats = spectral_summary(direct_path, frame_rate, target)
        row = {
            "condition": metadata.get("cadence_condition", "unknown"),
            "commanded_frequency_hz": np.nan if commanded is None else float(commanded),
            "evaluation_frequency_hz": target,
            "echo_frame_rate_hz": frame_rate,
            "original_aggregate_snr_db": original_stats["aggregate_snr_db"],
            "original_top5_snr_db": original_stats["top5_bin_snr_db"],
            "original_max_snr_db": original_stats["max_bin_snr_db"],
            "original_bins_over_6db": original_stats["bins_over_6db"],
            "original_peak_frequency_hz": original_stats["peak_frequency_hz"],
            "differential_aggregate_snr_db": differential_stats["aggregate_snr_db"],
            "differential_top5_snr_db": differential_stats["top5_bin_snr_db"],
            "differential_max_snr_db": differential_stats["max_bin_snr_db"],
            "differential_bins_over_6db": differential_stats["bins_over_6db"],
            "differential_peak_frequency_hz": differential_stats["peak_frequency_hz"],
            "near_case_top5_snr_db": max(
                near_case_stats["top5_bin_snr_db"],
                near_case_differential_stats["top5_bin_snr_db"],
            ),
            "direct_path_snr_db": direct_path_stats["max_bin_snr_db"],
            "metadata_file": metadata_path.name,
            **diagnostics,
            **imu_summary(imu_path, target),
        }
        rows.append(row)
    return rows


def classify(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    frame = frame.copy()
    frame["best_echo_top5_snr_db"] = frame[[
        "original_top5_snr_db", "differential_top5_snr_db"
    ]].max(axis=1)
    frame["still_top5_snr_db"] = np.nan
    frame["excess_over_still_db"] = np.nan
    frame["best_imu_snr_db"] = frame[[
        "imu_rotation_snr_db", "imu_user_accel_snr_db"
    ]].max(axis=1)
    frame["still_imu_snr_db"] = np.nan
    frame["imu_excess_over_still_db"] = np.nan
    frame["imu_confounded"] = False
    frame["cadence_detected"] = False
    still = frame[frame.condition == "still"]
    dynamic_indices = frame.index[frame.condition != "still"]
    for index in dynamic_indices:
        target = float(frame.at[index, "evaluation_frequency_hz"])
        matching = still[np.isclose(still.evaluation_frequency_hz, target)]
        baseline = float(matching.best_echo_top5_snr_db.median()) if len(matching) else 0.0
        score = float(frame.at[index, "best_echo_top5_snr_db"])
        imu_baseline = float(matching.best_imu_snr_db.median()) if len(matching) else 0.0
        imu_score = float(frame.at[index, "best_imu_snr_db"])
        bin_count = max(
            int(frame.at[index, "original_bins_over_6db"]),
            int(frame.at[index, "differential_bins_over_6db"]),
        )
        frame.at[index, "still_top5_snr_db"] = baseline
        frame.at[index, "excess_over_still_db"] = score - baseline
        frame.at[index, "still_imu_snr_db"] = imu_baseline
        frame.at[index, "imu_excess_over_still_db"] = imu_score - imu_baseline
        frame.at[index, "imu_confounded"] = (
            imu_score >= 6 and imu_score - imu_baseline >= 3
        )
        frame.at[index, "cadence_detected"] = score >= 6 and score - baseline >= 3 and bin_count >= 3

    dynamic = frame.loc[dynamic_indices]
    detected_frequencies = int(
        dynamic.loc[dynamic.cadence_detected, "evaluation_frequency_hz"].round(3).nunique()
    )
    clean_detected_frequencies = int(
        dynamic.loc[
            dynamic.cadence_detected & ~dynamic.imu_confounded,
            "evaluation_frequency_hz",
        ].round(3).nunique()
    )
    tested_frequencies = int(dynamic.evaluation_frequency_hz.round(3).nunique())
    complete = not still.empty and tested_frequencies == len(TEST_FREQUENCIES)
    imu_measured = bool(dynamic.imu_sample_rate_hz.notna().all())
    if not complete:
        verdict = "INCOMPLETE: RECORD STILL, 0.7 HZ, 1.0 HZ, AND 1.3 HZ"
    elif detected_frequencies >= 2 and not imu_measured:
        verdict = "CADENCE MODULATION DETECTED; IMU CONFOUND WAS NOT MEASURED"
    elif clean_detected_frequencies >= 2:
        verdict = "FINGER-CADENCE ECHO MODULATION SUPPORTED"
    elif detected_frequencies >= 2:
        verdict = "CADENCE MODULATION DETECTED, BUT WATCH MOTION IS A CONFOUND"
    elif detected_frequencies == 1:
        verdict = "ONE CADENCE DETECTED; REPEAT BEFORE INTERPRETING"
    else:
        verdict = "NO REPEATABLE CADENCE-LOCKED MODULATION DETECTED"
    return frame, verdict


def synthetic_frame() -> pd.DataFrame:
    rng = np.random.default_rng(17)
    sample_rate = 80.0
    time = np.arange(int(45 * sample_rate)) / sample_rate
    rows = []
    for condition, target in (("still", None), ("hz070", 0.7), ("hz100", 1.0), ("hz130", 1.3)):
        values = rng.normal(0, 1, (len(time), HAND_BIN_END - HAND_BIN_START))
        if target is not None:
            values[:, 8:16] += 3.5 * np.sin(2 * np.pi * target * time)[:, None]
        evaluations = TEST_FREQUENCIES if target is None else (target,)
        for evaluation in evaluations:
            original = spectral_summary(trimmed(values, sample_rate), sample_rate, evaluation)
            rows.append({
                "condition": condition,
                "commanded_frequency_hz": np.nan if target is None else target,
                "evaluation_frequency_hz": evaluation,
                "echo_frame_rate_hz": sample_rate,
                "original_aggregate_snr_db": original["aggregate_snr_db"],
                "original_top5_snr_db": original["top5_bin_snr_db"],
                "original_max_snr_db": original["max_bin_snr_db"],
                "original_bins_over_6db": original["bins_over_6db"],
                "original_peak_frequency_hz": original["peak_frequency_hz"],
                "differential_aggregate_snr_db": original["aggregate_snr_db"],
                "differential_top5_snr_db": original["top5_bin_snr_db"],
                "differential_max_snr_db": original["max_bin_snr_db"],
                "differential_bins_over_6db": original["bins_over_6db"],
                "differential_peak_frequency_hz": original["peak_frequency_hz"],
                "median_direct_snr_db": 20.0,
                "direct_peak_jitter_bins": 0.2,
                "median_peak_width_bins": 2.0,
                "imu_sample_rate_hz": 100.0,
                "imu_sample_coverage": 1.0,
                "imu_max_gap_s": 0.01,
                "imu_rotation_snr_db": 0.0,
                "imu_user_accel_snr_db": 0.0,
                "metadata_file": "synthetic",
                "near_case_top5_snr_db": 0.0,
                "direct_path_snr_db": 0.0,
            })
    return pd.DataFrame(rows)


def plot_summary(frame: pd.DataFrame, path: Path) -> None:
    dynamic = frame[frame.condition != "still"].sort_values("evaluation_frequency_hz")
    labels = [f"{value:.1f} Hz" for value in dynamic.evaluation_frequency_hz]
    x = np.arange(len(dynamic))
    width = 0.25
    figure, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
    axes[0].bar(x - width, dynamic.original_top5_snr_db, width, label="Original")
    axes[0].bar(x, dynamic.differential_top5_snr_db, width, label="Differential")
    axes[0].bar(x + width, dynamic.still_top5_snr_db.fillna(0), width, label="Still control")
    axes[0].axhline(6, color="black", linestyle="--", linewidth=1)
    axes[0].set_ylabel("Top-bin spectral SNR (dB)")
    axes[0].legend()
    axes[1].bar(x - width / 2, dynamic.imu_rotation_snr_db.fillna(0), width, label="Rotation")
    axes[1].bar(x + width / 2, dynamic.imu_user_accel_snr_db.fillna(0), width, label="User accel")
    axes[1].axhline(6, color="black", linestyle="--", linewidth=1)
    axes[1].set_ylabel("IMU spectral SNR (dB)")
    axes[1].legend()
    for axis in axes:
        axis.set_xticks(x, labels)
        axis.grid(axis="y", alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", type=Path, nargs="+")
    source.add_argument("--directory", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("analysis/results/cadence_gate.csv"))
    parser.add_argument("--plot", type=Path, default=Path("analysis/results/cadence_gate.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.synthetic:
        frame = synthetic_frame()
    else:
        metadata_paths = args.metadata or discover_metadata(args.directory)
        if not metadata_paths:
            raise SystemExit("No cadence metadata files found")
        frame = pd.DataFrame(
            row
            for metadata_path in metadata_paths
            for row in analyze_capture(metadata_path)
        )
    frame, verdict = classify(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    plot_summary(frame, args.plot)
    columns = [
        "condition", "evaluation_frequency_hz", "best_echo_top5_snr_db",
        "excess_over_still_db", "cadence_detected", "imu_rotation_snr_db",
        "imu_user_accel_snr_db", "imu_excess_over_still_db", "imu_confounded",
        "near_case_top5_snr_db", "direct_path_snr_db", "median_direct_snr_db",
        "direct_peak_jitter_bins",
    ]
    print(frame[columns].to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nVerdict: {verdict}")
    print(f"Saved: {args.output}")
    print(f"Saved: {args.plot}")


if __name__ == "__main__":
    main()
