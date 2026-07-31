#!/usr/bin/env python3
"""Fit low-frequency free oscillations after timestamped Watch haptic impulses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import butter, periodogram, sosfiltfilt


AXES = ("x", "y", "z")
FREE_START_S = 0.030
FREE_END_S = 0.430


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def damped_sinusoid(t: np.ndarray, amplitude: float, alpha: float, frequency: float, phase: float, offset: float) -> np.ndarray:
    return amplitude * np.exp(-alpha * t) * np.sin(2 * np.pi * frequency * t + phase) + offset


def fit_damped(t: np.ndarray, values: np.ndarray, sample_rate: float) -> dict[str, float]:
    frequencies, power = periodogram(values - np.mean(values), fs=sample_rate)
    band = (frequencies >= 5) & (frequencies <= 45)
    initial_frequency = float(frequencies[band][np.argmax(power[band])])
    initial_amplitude = max(float(np.ptp(values) / 2), 1e-7)
    parameters, _ = curve_fit(
        damped_sinusoid,
        t,
        values,
        p0=[initial_amplitude, 8.0, initial_frequency, 0.0, float(np.mean(values))],
        bounds=([0, 0, 5, -4 * np.pi, -np.inf], [np.inf, 100, 45, 4 * np.pi, np.inf]),
        maxfev=30_000,
    )
    predicted = damped_sinusoid(t, *parameters)
    residual = float(np.sum((values - predicted) ** 2))
    total = float(np.sum((values - np.mean(values)) ** 2))
    r2 = 1 - residual / total if total > 1e-18 else np.nan
    amplitude, alpha, frequency, phase, offset = (float(value) for value in parameters)
    return {
        "amplitude_g": amplitude,
        "alpha_per_s": alpha,
        "frequency_hz": frequency,
        "phase_rad": phase,
        "offset_g": offset,
        "log_decrement": alpha / frequency,
        "r2": r2,
    }


def trial_segments(accelerometer: pd.DataFrame, markers: pd.DataFrame) -> tuple[float, np.ndarray, list[np.ndarray]]:
    timestamps = accelerometer.cm_timestamp.to_numpy(float)
    steps = np.diff(timestamps)
    steps = steps[(steps > 0) & (steps < 0.01)]
    sample_rate = 1 / np.median(steps)
    relative_grid = np.arange(-0.10, 0.501, 1 / sample_rate)
    segments: list[np.ndarray] = []
    source_values = accelerometer[list(AXES)].to_numpy(float)
    for marker in markers.itertuples(index=False):
        relative = timestamps - float(marker.cm_timestamp)
        if relative.min() > -0.08 or relative.max() < 0.48:
            continue
        interpolated = np.column_stack(
            [np.interp(relative_grid, relative, source_values[:, axis]) for axis in range(3)]
        )
        baseline = np.mean(interpolated[(relative_grid >= -0.10) & (relative_grid < -0.01)], axis=0)
        segments.append(interpolated - baseline)
    return sample_rate, relative_grid, segments


def raw_spectrum(segments: list[np.ndarray], grid: np.ndarray, sample_rate: float, haptic: str) -> pd.DataFrame:
    post = (grid >= 0) & (grid <= 0.50)
    spectra = []
    for segment in segments:
        axis_spectra = []
        for axis_index in range(3):
            frequencies, power = periodogram(segment[post, axis_index], fs=sample_rate)
            axis_spectra.append(power)
        spectra.append(np.column_stack(axis_spectra))
    median_power = np.median(np.stack(spectra), axis=0)
    rows = []
    for frequency_index, frequency in enumerate(frequencies):
        for axis_index, axis in enumerate(AXES):
            rows.append(
                {
                    "haptic": haptic,
                    "axis": axis,
                    "frequency_hz": float(frequency),
                    "power_g2_per_hz": float(median_power[frequency_index, axis_index]),
                }
            )
    return pd.DataFrame(rows)


def analyze(events: pd.DataFrame, manifest: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    fit_rows: list[dict] = []
    spectrum_frames: list[pd.DataFrame] = []
    entries = [entry for entry in manifest if entry.get("kind") == "myotonometry_salvage"]
    for entry in entries:
        trial = int(entry["trial"])
        experiment = entry.get("experiment", {})
        haptic = experiment.get("haptic_type", "unknown")
        trial_events = events[events.trial == trial]
        accelerometer = trial_events[trial_events.stream == "batched_accelerometer"].sort_values("cm_timestamp")
        markers = trial_events[trial_events.stream == f"myoton_haptic_{haptic}"].sort_values("cm_timestamp")
        if len(accelerometer) < 500 or markers.empty:
            continue
        sample_rate, grid, segments = trial_segments(accelerometer, markers)
        if len(segments) < 3:
            continue
        spectrum_frames.append(raw_spectrum(segments, grid, sample_rate, haptic))
        free = (grid >= FREE_START_S) & (grid <= FREE_END_S)
        fit_time = grid[free] - FREE_START_S
        sos = butter(4, [5, 45], btype="bandpass", fs=sample_rate, output="sos")
        for axis_index, axis in enumerate(AXES):
            # Exclude the actuator impulse before filtering so filter ringing cannot mimic tissue motion.
            filtered_segments = [sosfiltfilt(sos, segment[free, axis_index]) for segment in segments]
            for repetition, filtered in enumerate(filtered_segments):
                try:
                    fit = fit_damped(fit_time, filtered, sample_rate)
                except (RuntimeError, ValueError):
                    continue
                fit_rows.append(
                    {
                        "trial": trial,
                        "haptic": haptic,
                        "axis": axis,
                        "scope": "individual",
                        "repetition": repetition,
                        "sample_rate_hz": sample_rate,
                        **fit,
                    }
                )
            coherent = np.mean(np.stack(filtered_segments), axis=0)
            try:
                fit = fit_damped(fit_time, coherent, sample_rate)
            except (RuntimeError, ValueError):
                continue
            fit_rows.append(
                {
                    "trial": trial,
                    "haptic": haptic,
                    "axis": axis,
                    "scope": "coherent_average",
                    "repetition": -1,
                    "sample_rate_hz": sample_rate,
                    **fit,
                }
            )
    fits = pd.DataFrame(fit_rows)
    spectra = pd.concat(spectrum_frames, ignore_index=True) if spectrum_frames else pd.DataFrame()
    return fits, spectra


def report(fits: pd.DataFrame, spectra: pd.DataFrame) -> None:
    if fits.empty:
        raise SystemExit("No complete myotonometry trials with timestamped impulses were found")
    rows = []
    for (haptic, axis), group in fits.groupby(["haptic", "axis"]):
        individual = group[group.scope == "individual"]
        coherent = group[group.scope == "coherent_average"].iloc[-1]
        good = individual[individual.r2 >= 0.7]
        rows.append(
            {
                "haptic": haptic,
                "axis": axis,
                "n": len(individual),
                "coherent_f_hz": coherent.frequency_hz,
                "coherent_delta": coherent.log_decrement,
                "coherent_amplitude_g": coherent.amplitude_g,
                "coherent_r2": coherent.r2,
                "individual_median_r2": individual.r2.median(),
                "good_fit_fraction": len(good) / max(1, len(individual)),
                "good_frequency_sd_hz": good.frequency_hz.std() if len(good) > 1 else np.nan,
            }
        )
    summary = pd.DataFrame(rows).sort_values("coherent_r2", ascending=False)
    print("Damped-sinusoid fits (30-430 ms, 5-45 Hz, per axis):")
    print(summary.round(5).to_string(index=False))

    if not spectra.empty:
        diagnostics = []
        for (haptic, axis), group in spectra.groupby(["haptic", "axis"]):
            low = group[(group.frequency_hz >= 5) & (group.frequency_hz <= 45)]
            lra = group[(group.frequency_hz >= 150) & (group.frequency_hz <= 235)]
            diagnostics.append(
                {
                    "haptic": haptic,
                    "axis": axis,
                    "raw_5_45_peak_hz": low.loc[low.power_g2_per_hz.idxmax(), "frequency_hz"],
                    "raw_150_235_peak_hz": lra.loc[lra.power_g2_per_hz.idxmax(), "frequency_hz"],
                    "power_5_45": np.trapz(low.power_g2_per_hz, low.frequency_hz),
                    "power_150_235": np.trapz(lra.power_g2_per_hz, lra.frequency_hz),
                }
            )
        print("\nRaw-spectrum diagnostics before filtering:")
        print(pd.DataFrame(diagnostics).round(7).to_string(index=False))

    alive = summary[
        (summary.coherent_r2 >= 0.7)
        & (summary.good_fit_fraction >= 0.5)
        & (summary.good_frequency_sd_hz <= 5)
    ]
    if alive.empty:
        print("\nPHASE A: FAIL - no repeatable, well-fit 5-45 Hz free oscillation")
    else:
        best = alive.iloc[0]
        print(
            f"\nPHASE A: PASS CANDIDATE - {best.haptic}/{best.axis}, "
            f"f={best.coherent_f_hz:.2f} Hz, delta={best.coherent_delta:.3f}, "
            f"R2={best.coherent_r2:.3f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("captures/myotonometry_fits.csv"))
    parser.add_argument("--spectrum-output", type=Path, default=Path("captures/myotonometry_raw_spectra.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events = pd.read_csv(args.sensor_events)
    fits, spectra = analyze(events, load_jsonl(args.manifest))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fits.to_csv(args.output, index=False)
    spectra.to_csv(args.spectrum_output, index=False)
    report(fits, spectra)
    print(f"Saved fits: {args.output}")
    print(f"Saved raw spectra: {args.spectrum_output}")


if __name__ == "__main__":
    main()
