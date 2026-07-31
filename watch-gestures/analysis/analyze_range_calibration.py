#!/usr/bin/env python3
"""Validate the acoustic range axis with stationary known-distance reflectors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.stats import spearmanr

from render_echo_profiles import discover_metadata, process_capture


DISTANCES_CM = (5.0, 10.0, 15.0, 20.0, 30.0)
SEARCH_END_BIN = 120
DEFAULT_SPEAKER_MICROPHONE_SEPARATION_M = 0.04


def predicted_direct_relative_bin(
    distance_cm: float,
    input_rate: float,
    speaker_microphone_separation_m: float,
) -> float:
    """Return echo lag relative to the direct speaker-to-microphone path."""
    distance_m = distance_cm / 100
    reflected_path_m = np.hypot(2 * distance_m, speaker_microphone_separation_m)
    excess_path_m = reflected_path_m - speaker_microphone_separation_m
    return float(excess_path_m * input_rate / 343.0)


def stable_profile(capture, remove_common_mode: bool = True) -> np.ndarray:
    envelope = median_filter(
        np.abs(capture.complex_profile), size=(3, 1), mode="nearest"
    )
    relative_db = 20 * np.log10(envelope + 1e-12)
    relative_db -= relative_db[:, [0]]
    if remove_common_mode:
        relative_db -= np.mean(
            relative_db[:, 3:SEARCH_END_BIN], axis=1, keepdims=True
        )
    trim = min(len(relative_db) // 5, int(round(capture.frame_rate)))
    selected = relative_db[trim:-trim] if trim else relative_db
    return np.median(selected, axis=0)


def collect(directory: Path) -> tuple[dict[float | None, object], dict[float | None, dict]]:
    captures = {}
    metadata_by_distance = {}
    for path in discover_metadata(directory):
        metadata = json.loads(path.read_text(encoding="utf-8"))
        if metadata.get("stage") != "range_calibration":
            continue
        value = metadata.get("range_calibration_distance_cm")
        distance = None if value is None else float(value)
        if distance in captures:
            raise SystemExit(
                f"More than one capture for {distance}; isolate one calibration session"
            )
        print(f"Processing {metadata.get('range_calibration_condition')}...", flush=True)
        captures[distance] = process_capture(path)
        metadata_by_distance[distance] = metadata
    if None not in captures:
        raise SystemExit("Missing no-board calibration capture")
    measured = sorted(distance for distance in captures if distance is not None)
    if len(measured) < 2:
        raise SystemExit("At least two known-distance captures are required")
    return captures, metadata_by_distance


def analyze(captures: dict, metadata_by_distance: dict) -> tuple[pd.DataFrame, dict, dict]:
    baseline = stable_profile(captures[None])
    measured_distances = sorted(distance for distance in captures if distance is not None)
    rows = []
    excess_profiles = {}
    board_profiles = {}
    for distance in measured_distances:
        capture = captures[distance]
        board_profile = stable_profile(capture)
        excess = board_profile - baseline
        smooth = gaussian_filter1d(excess, sigma=2, mode="nearest")
        valid = smooth[3:SEARCH_END_BIN]
        global_bin = int(np.argmax(valid) + 3)
        metadata = metadata_by_distance[distance]
        separation_m = float(
            metadata.get(
                "assumed_speaker_microphone_separation_m",
                DEFAULT_SPEAKER_MICROPHONE_SEPARATION_M,
            )
        )
        input_rate = 343.0 * 1_000 / (2.0 * capture.bin_distance_mm)
        predicted = predicted_direct_relative_bin(
            distance,
            input_rate,
            separation_m,
        )
        nominal_monostatic = distance / 100 / (343.0 / (2.0 * input_rate))
        nominal_resolution_bins = capture.range_resolution_mm / capture.bin_distance_mm
        resolution_bins = float(
            metadata_by_distance[distance].get(
                "correlation_main_lobe_half_width_bins", nominal_resolution_bins
            )
        )
        low = max(3, int(np.floor(predicted - resolution_bins)))
        high = min(SEARCH_END_BIN, int(np.ceil(predicted + resolution_bins)) + 1)
        expected_bin = int(np.argmax(smooth[low:high]) + low)
        predicted_bin = int(round(predicted))
        targeted_low = max(3, predicted_bin - 8)
        targeted_high = min(SEARCH_END_BIN, predicted_bin + 9)
        targeted_peak_bin = int(
            np.argmax(smooth[targeted_low:targeted_high]) + targeted_low
        )
        rows.append({
            "distance_cm": distance,
            "predicted_bin_naive": nominal_monostatic,
            "predicted_bin_bistatic_direct_relative": predicted,
            "assumed_speaker_microphone_separation_m": separation_m,
            "global_peak_bin": global_bin,
            "global_peak_excess_db": float(smooth[global_bin]),
            "expected_window_peak_bin": expected_bin,
            "expected_window_peak_excess_db": float(smooth[expected_bin]),
            "predicted_bin_excess_db": float(smooth[predicted_bin]),
            "targeted_pm8_peak_bin": targeted_peak_bin,
            "targeted_pm8_peak_excess_db": float(smooth[targeted_peak_bin]),
            "raw_direct_path_bin": capture.raw_direct_path_bin,
            "signed_raw_direct_path_bin": (
                (capture.raw_direct_path_bin + capture.complex_profile.shape[1] // 2)
                % capture.complex_profile.shape[1]
                - capture.complex_profile.shape[1] // 2
            ),
            "aligned_direct_path_bin": 0,
            "direct_path_snr_db": capture.direct_snr_db,
            "direct_path_drift_bins": capture.peak_drift_bins,
            "lag_bin_spacing_mm": capture.bin_distance_mm,
            "nominal_bandwidth_resolution_mm": capture.range_resolution_mm,
            "range_resolution_mm": resolution_bins * capture.bin_distance_mm,
            "range_resolution_bins": resolution_bins,
        })
        excess_profiles[distance] = smooth
        board_profiles[distance] = board_profile
    frame = pd.DataFrame(rows)
    targeted_specificity = []
    for row in frame.itertuples():
        target_bin = int(round(row.predicted_bin_bistatic_direct_relative))
        off_condition = max(
            excess_profiles[distance][target_bin]
            for distance in measured_distances
            if distance != row.distance_cm
        )
        targeted_specificity.append(
            float(excess_profiles[row.distance_cm][target_bin] - off_condition)
        )
    frame["predicted_bin_specificity_db"] = targeted_specificity
    distance_m = frame.distance_cm.to_numpy() / 100
    measured = frame.global_peak_bin.to_numpy(dtype=float)
    slope, intercept = np.polyfit(distance_m, measured, 1)
    fitted = slope * distance_m + intercept
    residual = measured - fitted
    total = np.sum((measured - np.mean(measured)) ** 2)
    r_squared = 1 - np.sum(residual * residual) / (total + 1e-18)
    rank_correlation = float(spearmanr(distance_m, measured).statistic)
    expected_slope = 1_000 / float(frame.lag_bin_spacing_mm.iloc[0])
    resolution_bins = float(frame.range_resolution_bins.iloc[0])
    signal_and_geometry_pass = bool(
        rank_correlation >= 0.9
        and r_squared >= 0.8
        and 0.7 <= slope / expected_slope <= 1.3
        and np.max(np.abs(residual)) <= resolution_bins
        and np.median(frame.global_peak_excess_db) >= 3
        and np.max(np.abs(frame.direct_path_drift_bins)) <= resolution_bins
    )
    pass_range = signal_and_geometry_pass and len(measured_distances) >= 3
    pairwise = []
    spacing_mm = float(frame.lag_bin_spacing_mm.iloc[0])
    for index, first in enumerate(measured_distances):
        for second in measured_distances[index + 1:]:
            first_profile = board_profiles[first][3:SEARCH_END_BIN]
            second_profile = board_profiles[second][3:SEARCH_END_BIN]
            first_profile = first_profile - np.mean(first_profile)
            second_profile = second_profile - np.mean(second_profile)
            denominator = np.linalg.norm(first_profile) * np.linalg.norm(second_profile) + 1e-18
            correlation = np.correlate(first_profile, second_profile, mode="full") / denominator
            lags = np.arange(-len(second_profile) + 1, len(first_profile))
            keep = np.abs(lags) <= 90
            best_index = int(np.argmax(correlation[keep]))
            best_lag = int(lags[keep][best_index])
            expected_shift = float((second - first) * 10 / spacing_mm)
            first_excess = excess_profiles[first][3:SEARCH_END_BIN]
            second_excess = excess_profiles[second][3:SEARCH_END_BIN]
            first_excess = first_excess - np.mean(first_excess)
            second_excess = second_excess - np.mean(second_excess)
            excess_denominator = (
                np.linalg.norm(first_excess) * np.linalg.norm(second_excess) + 1e-18
            )
            excess_correlation = (
                np.correlate(first_excess, second_excess, mode="full")
                / excess_denominator
            )
            excess_best_index = int(np.argmax(excess_correlation[keep]))
            excess_best_lag = int(lags[keep][excess_best_index])
            pairwise.append({
                "first_distance_cm": first,
                "second_distance_cm": second,
                "zero_lag_correlation": float(
                    np.dot(first_profile, second_profile) / denominator
                ),
                "best_lag_bins": best_lag,
                "measured_outward_shift_bins": -best_lag,
                "best_lag_correlation": float(correlation[keep][best_index]),
                "expected_shift_bins": expected_shift,
                "shift_ratio": float(-best_lag / expected_shift),
                "excess_profile_outward_shift_bins": -excess_best_lag,
                "excess_profile_best_correlation": float(
                    excess_correlation[keep][excess_best_index]
                ),
                "excess_profile_shift_ratio": float(
                    -excess_best_lag / expected_shift
                ),
            })
    provisional_range = False
    if len(measured_distances) == 2:
        comparison = pairwise[0]
        provisional_range = bool(
            measured[1] > measured[0]
            and 0.7 <= comparison["shift_ratio"] <= 1.3
            and 0.7 <= comparison["excess_profile_shift_ratio"] <= 1.3
            and comparison["best_lag_correlation"] >= 0.5
            and np.median(frame.global_peak_excess_db) >= 3
            and np.max(np.abs(frame.direct_path_drift_bins)) <= resolution_bins
        )
    summary = {
        "verdict": (
            "PASS: RANGE AXIS VALIDATED"
            if pass_range
            else "PROVISIONAL PASS: TWO-POINT RANGE SHIFT DETECTED"
            if provisional_range
            else "FAIL: RANGE AXIS NOT VALIDATED"
        ),
        "slope_bins_per_m": float(slope),
        "expected_slope_bins_per_m": expected_slope,
        "slope_ratio": float(slope / expected_slope),
        "intercept_bins": float(intercept),
        "r_squared": float(r_squared),
        "spearman": rank_correlation,
        "maximum_affine_residual_bins": float(np.max(np.abs(residual))),
        "range_resolution_bins": resolution_bins,
        "common_mode_removed": True,
        "maximum_direct_path_drift_bins": float(
            np.max(np.abs(frame.direct_path_drift_bins))
        ),
        "pairwise_board_profile_alignment": pairwise,
        "measured_distances_cm": measured_distances,
        "missing_planned_distances_cm": [
            distance for distance in DISTANCES_CM if distance not in measured_distances
        ],
    }
    return frame, summary, excess_profiles


def plot(frame: pd.DataFrame, summary: dict, profiles: dict, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    bins = np.arange(SEARCH_END_BIN)
    for row in frame.itertuples():
        axes[0].plot(bins, profiles[row.distance_cm][:SEARCH_END_BIN], label=f"{row.distance_cm:g} cm")
        axes[0].axvline(
            row.predicted_bin_bistatic_direct_relative,
            color="black",
            alpha=0.15,
            linewidth=0.8,
        )
        axes[0].scatter(row.global_peak_bin, row.global_peak_excess_db, s=24)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xlabel("Direct-path-relative lag bin")
    axes[0].set_ylabel("Board minus no-board profile (dB)")
    axes[0].set_title("Common-mode-removed reflector excess profiles")
    axes[0].legend()
    axes[0].grid(alpha=0.2)

    distance_m = frame.distance_cm.to_numpy() / 100
    predicted_line = summary["slope_bins_per_m"] * distance_m + summary["intercept_bins"]
    axes[1].scatter(frame.distance_cm, frame.global_peak_bin, label="measured global peak")
    axes[1].plot(
        frame.distance_cm,
        frame.predicted_bin_bistatic_direct_relative,
        "--",
        label="bistatic direct-relative prediction",
    )
    axes[1].plot(frame.distance_cm, predicted_line, label="measured affine fit")
    axes[1].set_xlabel("Board distance (cm)")
    axes[1].set_ylabel("Direct-relative lag bin")
    axes[1].set_title(
        f"{summary['verdict']} | slope ratio {summary['slope_ratio']:.2f}, "
        f"R2 {summary['r_squared']:.3f}"
    )
    axes[1].legend()
    axes[1].grid(alpha=0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(frame: pd.DataFrame, summary: dict, path: Path) -> None:
    lines = [
        "# Known-reflector range calibration",
        "",
        f"**{summary['verdict']}**",
        "",
        "Measured distances: "
        + ", ".join(f"{distance:g} cm" for distance in summary["measured_distances_cm"])
        + ". Missing from the planned sweep: "
        + (
            ", ".join(
                f"{distance:g} cm"
                for distance in summary["missing_planned_distances_cm"]
            )
            or "none"
        )
        + ".",
        "",
        "Per-frame mean across bins 3-119 was removed before profile comparison.",
        "",
        "| Distance | Nominal monostatic bin | Bistatic direct-relative bin | Global peak | Value at corrected bin | Corrected-bin specificity | Raw direct bin (signed) | Direct drift |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.distance_cm:.0f} cm | {row.predicted_bin_naive:.1f} | "
            f"{row.predicted_bin_bistatic_direct_relative:.1f} | "
            f"{row.global_peak_bin} | {row.predicted_bin_excess_db:.2f} dB | "
            f"{row.predicted_bin_specificity_db:+.2f} dB | "
            f"{row.raw_direct_path_bin} ({row.signed_raw_direct_path_bin:+d}) | "
            f"{row.direct_path_drift_bins:+.2f} bins |"
        )
    lines.extend([
        "",
        f"Measured slope: {summary['slope_bins_per_m']:.2f} bins/m; expected slope: {summary['expected_slope_bins_per_m']:.2f} bins/m; ratio: {summary['slope_ratio']:.3f}.",
        f"Affine intercept: {summary['intercept_bins']:+.2f} bins; R2: {summary['r_squared']:.3f}; Spearman: {summary['spearman']:.3f}; maximum fit residual: {summary['maximum_affine_residual_bins']:.2f} bins.",
        f"Maximum absolute direct-path drift: {summary['maximum_direct_path_drift_bins']:.2f} bins; effective range resolution: {summary['range_resolution_bins']:.2f} bins.",
        "",
        "The direct-path peak is reported in the original circular-correlation index and is moved to bin 0 before reflector analysis. Reflector bins are therefore direct-path-relative.",
        "",
        f"The nominal monostatic prediction is distance / {frame.lag_bin_spacing_mm.iloc[0]:.2f} mm. The corrected prediction uses a {frame.assumed_speaker_microphone_separation_m.iloc[0] * 100:.1f} cm speaker/microphone separation and subtracts the direct path: (sqrt((2d)^2 + s^2) - s) / (c / fs).",
        "",
        f"Lag-bin spacing is {frame.lag_bin_spacing_mm.iloc[0]:.2f} mm. The effective compressed-pulse half-width used by this capture is {summary['range_resolution_bins']:.1f} bins ({frame.range_resolution_mm.iloc[0]:.1f} mm); adjacent bins are oversampled and should not be interpreted as independently resolved reflectors.",
        "",
        "## Pairwise board-profile alignment",
        "",
        "| Distances | Zero-lag correlation | Full-profile shift | Baseline-subtracted shift | Expected shift |",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in summary["pairwise_board_profile_alignment"]:
        lines.append(
            f"| {row['first_distance_cm']:g} vs {row['second_distance_cm']:g} cm | "
            f"{row['zero_lag_correlation']:.3f} | "
            f"{row['measured_outward_shift_bins']:+d} bins | "
            f"{row['excess_profile_outward_shift_bins']:+d} bins | "
            f"{row['expected_shift_bins']:+.1f} bins |"
        )
    lines.extend([
        "",
        "Best measured shift is reported in the outward-positive convention. A nonzero translation near the expected shift supports a range-resolved return; repeated zero shifts argue for a fixed system profile. The distances are nominal, so the largest separations are the most useful comparisons.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/range_calibration"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    captures, metadata = collect(args.directory)
    frame, summary, profiles = analyze(captures, metadata)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output_dir / "range_calibration.csv", index=False)
    plot(frame, summary, profiles, args.output_dir / "range_calibration.png")
    write_report(frame, summary, args.output_dir / "report.md")
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\n" + summary["verdict"])
    for output in (
        args.output_dir / "range_calibration.csv",
        args.output_dir / "range_calibration.png",
        args.output_dir / "report.md",
    ):
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
