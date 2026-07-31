#!/usr/bin/env python3
"""Render matched-filter echo profiles without collapsing range or time."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, hilbert, sosfiltfilt

from analyze_audio_probe import mono_float
from analyze_cadence_gate import companion_path


HAND_BIN_START = 14
HAND_BIN_END = 57
SPEED_OF_SOUND_M_S = 343.0


@dataclass
class EchoCapture:
    condition: str
    metadata_file: str
    frame_rate: float
    bin_distance_mm: float
    range_resolution_mm: float
    times: np.ndarray
    real_profile: np.ndarray
    complex_profile: np.ndarray
    direct_snr_db: float
    raw_direct_path_bin: int
    peak_drift_bins: float
    phase_coherence_hand: float
    marker_times: np.ndarray
    marker_note: str


def discover_metadata(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("audio_gate_*_metadata_*.json"))
    # transferFile can leave duplicate exports of one capture. Keep the newest.
    captures: dict[str, Path] = {}
    for path in paths:
        captures[path.name.split("_metadata_", 1)[0]] = path
    return list(captures.values())


def capture_condition(metadata: dict) -> str:
    return str(
        metadata.get("per_finger_condition")
        or metadata.get("cadence_condition")
        or metadata.get("stage")
        or "capture"
    )


def playback_slice(profiles: np.ndarray, frame_rate: float, duration: float) -> slice:
    envelope_peak = np.max(np.abs(hilbert(profiles, axis=1)), axis=1)
    typical = float(np.quantile(envelope_peak, 0.75))
    present = envelope_peak >= max(1e-12, 0.2 * typical)
    sustained = np.convolve(present.astype(int), np.ones(5, dtype=int), mode="valid") >= 5
    onset = int(np.flatnonzero(sustained)[0]) if sustained.any() else 0
    count = min(len(profiles) - onset, int(round(duration * frame_rate)))
    return slice(onset, onset + count)


def parabolic_peak(values: np.ndarray, index: int) -> float:
    left = values[(index - 1) % len(values)]
    center = values[index]
    right = values[(index + 1) % len(values)]
    denominator = left - 2 * center + right
    if abs(denominator) < 1e-18:
        return float(index)
    offset = 0.5 * (left - right) / denominator
    return float(index + np.clip(offset, -0.5, 0.5))


def align_periodic(values: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Evaluate each periodic row at n + peak using the Fourier shift theorem."""
    frequencies = np.fft.fftfreq(values.shape[1])
    spectrum = np.fft.fft(values, axis=1)
    phase = np.exp(2j * np.pi * peaks[:, None] * frequencies[None, :])
    return np.fft.ifft(spectrum * phase, axis=1)


def direct_path_peaks(envelope: np.ndarray, frame_rate: float) -> np.ndarray:
    global_peaks = np.argmax(envelope, axis=1)
    baseline_count = min(len(envelope), max(20, int(round(2 * frame_rate))))
    anchor = int(
        np.bincount(global_peaks[:baseline_count], minlength=envelope.shape[1]).argmax()
    )
    integer_peaks: list[int] = []
    fractional_peaks: list[float] = []
    for profile in envelope:
        recent = integer_peaks[-41:]
        center = int(round(float(np.median(recent)))) if recent else anchor
        search = (center + np.arange(-8, 9)) % envelope.shape[1]
        peak = int(search[np.argmax(profile[search])])
        integer_peaks.append(peak)
        fractional_peaks.append(parabolic_peak(profile, peak))
    return np.asarray(fractional_peaks)


def matched_profiles(frames: np.ndarray, reference: np.ndarray) -> np.ndarray:
    frames = frames - np.mean(frames, axis=1, keepdims=True)
    reference = reference - np.mean(reference)
    energy = np.sum(reference * reference) + 1e-18
    product = np.fft.rfft(frames, axis=1) * np.conj(np.fft.rfft(reference))[None, :]
    return np.fft.irfft(product, n=frames.shape[1], axis=1) / energy


def synchronized_motion_markers(
    metadata_path: Path,
    metadata: dict,
    times: np.ndarray,
    frame_rate: float,
) -> tuple[np.ndarray, str]:
    target = metadata.get("commanded_cycle_frequency_hz")
    if target is None or float(target) <= 0:
        return np.empty(0), "No commanded cadence"
    imu_path = companion_path(metadata_path, "imu", ".csv")
    if not imu_path.exists() or "playback_clock_anchor" not in metadata:
        period = 1 / float(target)
        return np.arange(0, times[-1] + period, period), "Nominal cadence; phase unregistered"

    imu = pd.read_csv(imu_path)
    axes = [column for column in ("rrx", "rry", "rrz") if column in imu]
    if "device_timestamp" not in imu or not axes:
        period = 1 / float(target)
        return np.arange(0, times[-1] + period, period), "Nominal cadence; phase unregistered"
    anchor = float(metadata["playback_clock_anchor"]["uptime_s"])
    query = anchor + times
    values = np.column_stack(
        [np.interp(query, imu.device_timestamp, imu[column]) for column in axes]
    )
    values -= np.mean(values, axis=0, keepdims=True)
    carrier = np.exp(-2j * np.pi * float(target) * times)
    coefficients = 2 * np.mean(values * carrier[:, None], axis=0)
    coefficient = coefficients[int(np.argmax(np.abs(coefficients)))]
    phase = float(np.angle(coefficient))
    period = 1 / float(target)
    first = ((-phase / (2 * np.pi * float(target))) % period)
    markers = np.arange(first, times[-1] + period, period)
    return markers, "IMU-derived cadence phase (dominant rotation axis)"


def process_capture(metadata_path: Path) -> EchoCapture:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    input_rate, recorded = mono_float(companion_path(metadata_path, "input", ".wav"))
    reference_rate, reference = mono_float(companion_path(metadata_path, "reference", ".wav"))
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference rate mismatch: {metadata_path.name}")
    frame_length = int(metadata.get("chirp_samples", len(reference)))
    reference = reference[:frame_length]
    count = len(recorded) // frame_length
    frames = recorded[: count * frame_length].reshape(count, frame_length)
    low = float(metadata["start_frequency_hz"])
    high = min(float(metadata["end_frequency_hz"]), input_rate * 0.48)
    sos = butter(5, [low, high], btype="bandpass", fs=input_rate, output="sos")
    filtered = sosfiltfilt(sos, frames.reshape(-1)).reshape(frames.shape)
    filtered_reference = sosfiltfilt(sos, reference)

    real = matched_profiles(filtered, filtered_reference)
    frame_rate = input_rate / frame_length
    selected = playback_slice(real, frame_rate, float(metadata.get("duration_s", 10)))
    real = real[selected]
    # The legacy pipeline stops at the real correlation and repeatedly applies
    # abs(). Its analytic signal supplies the missing quadrature component.
    complex_profile = hilbert(real, axis=1)
    envelope = np.abs(complex_profile)
    peaks = direct_path_peaks(envelope, frame_rate)
    raw_direct_path_bin = int(round(float(np.median(peaks)))) % frame_length
    aligned_complex = align_periodic(complex_profile, peaks).astype(np.complex64)
    aligned_real = align_periodic(real, peaks).real.astype(np.float32)

    direct = np.abs(aligned_complex[:, 0]) + 1e-18
    noise = np.sqrt(np.mean(np.abs(aligned_complex[:, 70:]) ** 2, axis=1)) + 1e-18
    snr = 20 * np.log10(direct / noise)
    unwrapped_peaks = np.unwrap(peaks * 2 * np.pi / frame_length) * frame_length / (2 * np.pi)
    peak_time = np.arange(len(peaks)) / frame_rate
    peak_slope = np.polyfit(peak_time, unwrapped_peaks, 1)[0]

    relative_phase = np.angle(
        aligned_complex * np.conj(aligned_complex[:, [0]])
    )
    coherence = np.abs(np.mean(np.exp(1j * relative_phase), axis=0))
    times = np.arange(len(real)) / frame_rate
    markers, marker_note = synchronized_motion_markers(
        metadata_path, metadata, times, frame_rate
    )
    bandwidth = high - low
    # Adjacent correlation lags are one input sample apart. Chirp bandwidth,
    # separately, sets the width of the compressed pulse and therefore the
    # effective ability to distinguish two nearby reflectors.
    bin_distance_mm = SPEED_OF_SOUND_M_S / (2 * input_rate) * 1_000
    range_resolution_mm = SPEED_OF_SOUND_M_S / (2 * bandwidth) * 1_000
    return EchoCapture(
        condition=capture_condition(metadata),
        metadata_file=metadata_path.name,
        frame_rate=frame_rate,
        bin_distance_mm=bin_distance_mm,
        range_resolution_mm=range_resolution_mm,
        times=times,
        real_profile=aligned_real,
        complex_profile=aligned_complex,
        direct_snr_db=float(np.median(snr)),
        raw_direct_path_bin=raw_direct_path_bin,
        peak_drift_bins=float(peak_slope * times[-1]),
        phase_coherence_hand=float(np.median(coherence[HAND_BIN_START:HAND_BIN_END])),
        marker_times=markers,
        marker_note=marker_note,
    )


def db(values: np.ndarray) -> np.ndarray:
    return 20 * np.log10(np.abs(values) + 1e-12)


def sampled_values(captures: list[EchoCapture], transform) -> np.ndarray:
    samples = []
    for capture in captures:
        values = transform(capture)
        stride = max(1, values.size // 500_000)
        samples.append(values.ravel()[::stride])
    return np.concatenate(samples)


def add_annotations(axis, capture: EchoCapture, hand_region: bool = False) -> None:
    for marker in capture.marker_times:
        axis.axvline(marker, color="cyan", linewidth=0.35, alpha=0.35)
    if not hand_region:
        axis.axhline(0, color="white", linestyle="--", linewidth=0.8)
        axis.axhline(HAND_BIN_START, color="lime", linestyle=":", linewidth=0.8)
        axis.axhline(HAND_BIN_END - 1, color="lime", linestyle=":", linewidth=0.8)


def plot_magnitude(captures: list[EchoCapture], path: Path) -> dict[str, list[float]]:
    raw_samples = sampled_values(captures, lambda item: db(item.real_profile))
    raw_vmax = float(np.quantile(raw_samples, 0.9995))
    raw_vmin = raw_vmax - 80
    diff_samples = sampled_values(
        captures, lambda item: db(np.diff(item.real_profile, axis=0, prepend=item.real_profile[:1]))
    )
    base_samples = sampled_values(
        captures, lambda item: db(item.real_profile - np.mean(item.real_profile, axis=0, keepdims=True))
    )
    diff_limits = [float(np.quantile(diff_samples, 0.005)), float(np.quantile(diff_samples, 0.995))]
    base_limits = [float(np.quantile(base_samples, 0.005)), float(np.quantile(base_samples, 0.995))]

    figure, axes = plt.subplots(
        len(captures), 4, figsize=(20, max(4, 3.2 * len(captures))), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    images = [None] * 4
    for row, capture in enumerate(captures):
        raw = db(capture.real_profile)
        differential = db(
            np.diff(capture.real_profile, axis=0, prepend=capture.real_profile[:1])
        )
        baseline = db(
            capture.real_profile - np.mean(capture.real_profile, axis=0, keepdims=True)
        )
        extent_full = (capture.times[0], capture.times[-1], 0, raw.shape[1] - 1)
        extent_hand = (
            capture.times[0], capture.times[-1], HAND_BIN_START, HAND_BIN_END - 1
        )
        views = (
            (raw.T, extent_full, raw_vmin, raw_vmax, False),
            (raw[:, HAND_BIN_START:HAND_BIN_END].T, extent_hand, raw_vmin, raw_vmax, True),
            (
                differential[:, HAND_BIN_START:HAND_BIN_END].T,
                extent_hand, diff_limits[0], diff_limits[1], True,
            ),
            (
                baseline[:, HAND_BIN_START:HAND_BIN_END].T,
                extent_hand, base_limits[0], base_limits[1], True,
            ),
        )
        for column, (values, extent, vmin, vmax, hand_region) in enumerate(views):
            images[column] = axes[row, column].imshow(
                values, origin="lower", aspect="auto", extent=extent,
                cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest",
            )
            add_annotations(axes[row, column], capture, hand_region)
            axes[row, column].set_ylabel(f"{capture.condition}\nrange bin")
            if row == len(captures) - 1:
                axes[row, column].set_xlabel("Playback time (s)")
    titles = (
        "Raw matched-filter magnitude: all 600 bins",
        "Raw magnitude: hand bins 14-56",
        "Frame-to-frame differential: hand bins",
        "Session-mean-subtracted: hand bins",
    )
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)
        figure.colorbar(images[column], ax=axes[:, column], label="dB", shrink=0.72)
    figure.suptitle(
        "Legacy real-correlation echo profiles | cyan: IMU cadence phase | green: expected hand range",
        fontsize=13,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return {
        "raw_db": [raw_vmin, raw_vmax],
        "differential_db": diff_limits,
        "baseline_subtracted_db": base_limits,
    }


def plot_phase(captures: list[EchoCapture], path: Path) -> dict[str, float]:
    phase_changes = []
    prepared = []
    for capture in captures:
        hand = capture.complex_profile[:, HAND_BIN_START:HAND_BIN_END]
        direct_relative = np.angle(hand * np.conj(capture.complex_profile[:, [0]]))
        unwrapped = np.unwrap(direct_relative, axis=0)
        unwrapped -= np.median(unwrapped, axis=0, keepdims=True)
        prepared.append((direct_relative, unwrapped))
        phase_changes.append(unwrapped.ravel()[::max(1, unwrapped.size // 200_000)])
    phase_limit = max(2 * np.pi, float(np.quantile(np.abs(np.concatenate(phase_changes)), 0.98)))

    analytic_samples = sampled_values(captures, lambda item: db(item.complex_profile))
    magnitude_max = float(np.quantile(analytic_samples, 0.9995))
    magnitude_min = magnitude_max - 80
    figure, axes = plt.subplots(
        len(captures), 3, figsize=(16, max(4, 3.2 * len(captures))), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    images = [None] * 3
    for row, (capture, (wrapped, unwrapped)) in enumerate(zip(captures, prepared)):
        extent = (capture.times[0], capture.times[-1], HAND_BIN_START, HAND_BIN_END - 1)
        views = (
            (db(capture.complex_profile[:, HAND_BIN_START:HAND_BIN_END]).T, "magma", magnitude_min, magnitude_max),
            (wrapped.T, "twilight", -np.pi, np.pi),
            (unwrapped.T, "RdBu_r", -phase_limit, phase_limit),
        )
        for column, (values, cmap, vmin, vmax) in enumerate(views):
            images[column] = axes[row, column].imshow(
                values, origin="lower", aspect="auto", extent=extent,
                cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
            )
            add_annotations(axes[row, column], capture, True)
            axes[row, column].set_ylabel(f"{capture.condition}\nrange bin")
            if row == len(captures) - 1:
                axes[row, column].set_xlabel("Playback time (s)")
    titles = (
        "Analytic matched-filter envelope",
        "Direct-path-referenced wrapped phase",
        "Direct-path-referenced phase, unwrapped over time",
    )
    labels = ("dB", "radians", "radians")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)
        figure.colorbar(images[column], ax=axes[:, column], label=labels[column], shrink=0.72)
    figure.suptitle("Complex analytic echo profiles | fixed color limits across captures", fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return {"phase_limit_rad": phase_limit}


def common_mode_profile(capture: EchoCapture, full_range: bool = False) -> np.ndarray:
    values = 20 * np.log10(np.abs(capture.complex_profile) + 1e-12)
    values = median_filter(values, size=(3, 1), mode="nearest")
    if not full_range:
        values = values[:, HAND_BIN_START:HAND_BIN_END]
    return values - np.mean(values, axis=1, keepdims=True)


def symmetric_limit(values: list[np.ndarray], quantile: float = 0.995) -> float:
    samples = []
    for value in values:
        stride = max(1, value.size // 200_000)
        samples.append(np.abs(value.ravel()[::stride]))
    return max(1e-6, float(np.quantile(np.concatenate(samples), quantile)))


def plot_common_mode(captures: list[EchoCapture], path: Path) -> dict[str, float]:
    full = [common_mode_profile(capture, full_range=True) for capture in captures]
    hand = [common_mode_profile(capture) for capture in captures]
    differential = [np.diff(value, axis=0, prepend=value[:1]) for value in hand]
    baseline = [value - np.mean(value, axis=0, keepdims=True) for value in hand]
    limits = {
        "full_db": symmetric_limit(full),
        "hand_db": symmetric_limit(hand),
        "differential_db": symmetric_limit(differential),
        "baseline_db": symmetric_limit(baseline),
    }
    figure, axes = plt.subplots(
        len(captures), 4, figsize=(20, max(4, 3.2 * len(captures))), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    images = [None] * 4
    for row, capture in enumerate(captures):
        extent_full = (capture.times[0], capture.times[-1], 0, full[row].shape[1] - 1)
        extent_hand = (capture.times[0], capture.times[-1], HAND_BIN_START, HAND_BIN_END - 1)
        views = (
            (full[row].T, extent_full, limits["full_db"], False),
            (hand[row].T, extent_hand, limits["hand_db"], True),
            (differential[row].T, extent_hand, limits["differential_db"], True),
            (baseline[row].T, extent_hand, limits["baseline_db"], True),
        )
        for column, (values, extent, limit, hand_region) in enumerate(views):
            images[column] = axes[row, column].imshow(
                values, origin="lower", aspect="auto", extent=extent,
                cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest",
            )
            add_annotations(axes[row, column], capture, hand_region)
            axes[row, column].set_ylabel(f"{capture.condition}\nrange bin")
            if row == len(captures) - 1:
                axes[row, column].set_xlabel("Playback time (s)")
    titles = (
        "Full profile: per-frame range mean removed",
        "Hand bins: per-frame range mean removed",
        "Common-mode-removed frame differential",
        "Common mode + session baseline removed",
    )
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)
        figure.colorbar(images[column], ax=axes[:, column], label="relative dB", shrink=0.72)
    figure.suptitle(
        "Three-frame temporal median + sliding fractional direct-path alignment + common-mode removal",
        fontsize=13,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)
    return limits


def mean_cycle(capture: EchoCapture, values: np.ndarray, bins: int = 96) -> np.ndarray:
    cycles = []
    period = 1.0
    for marker in capture.marker_times:
        start = marker - period / 2
        end = marker + period / 2
        if start < capture.times[0] or end > capture.times[-1]:
            continue
        query = np.linspace(start, end, bins, endpoint=False)
        cycles.append(np.stack([
            np.interp(query, capture.times, values[:, column])
            for column in range(values.shape[1])
        ]))
    if not cycles:
        raise ValueError(f"No complete cadence cycles in {capture.condition}")
    return np.mean(cycles, axis=0)


def plot_localization_diagnostics(captures: list[EchoCapture], path: Path) -> None:
    profiles = {capture.condition: common_mode_profile(capture) for capture in captures}
    dynamics = {
        capture.condition: capture
        for capture in captures
        if capture.condition in ("thumb", "index", "pinky")
    }
    cycle_means = {
        condition: mean_cycle(capture, profiles[condition])
        for condition, capture in dynamics.items()
    }
    pairs = (("thumb", "index"), ("thumb", "pinky"), ("index", "pinky"))
    differences = [cycle_means[left] - cycle_means[right] for left, right in pairs]
    difference_limit = symmetric_limit(differences)

    figure, axes = plt.subplots(2, 3, figsize=(17, 9), constrained_layout=True)
    bins = np.arange(HAND_BIN_START, HAND_BIN_END)
    for capture in captures:
        axes[0, 0].plot(bins, np.var(profiles[capture.condition], axis=0), label=capture.condition)
    axes[0, 0].set_title("Temporal variance after common-mode removal")
    axes[0, 0].set_xlabel("Direct-relative range bin")
    axes[0, 0].set_ylabel("Variance (dB squared)")
    axes[0, 0].legend(fontsize=8, ncol=2)
    axes[0, 0].grid(alpha=0.25)

    moving_variance = np.stack([
        np.var(profiles[name], axis=0) for name in ("thumb", "index", "pinky")
    ])
    still_variance = np.stack([
        np.var(profiles[name], axis=0) for name in ("still_start", "still_end")
    ])
    axes[0, 1].plot(bins, np.mean(moving_variance, axis=0), label="moving mean")
    axes[0, 1].plot(bins, np.mean(still_variance, axis=0), label="still mean")
    axes[0, 1].plot(
        bins, np.mean(moving_variance, axis=0) - np.mean(still_variance, axis=0),
        label="moving - still",
    )
    axes[0, 1].axhline(0, color="black", linewidth=0.8)
    axes[0, 1].set_title("Localized motion excess")
    axes[0, 1].set_xlabel("Direct-relative range bin")
    axes[0, 1].set_ylabel("Variance (dB squared)")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    mean_excess = np.mean(moving_variance, axis=0) - np.mean(still_variance, axis=0)
    axes[0, 2].bar(bins, mean_excess)
    axes[0, 2].axhline(0, color="black", linewidth=0.8)
    axes[0, 2].set_title("Moving-minus-still variance by range")
    axes[0, 2].set_xlabel("Direct-relative range bin")
    axes[0, 2].set_ylabel("Variance difference")

    for axis, (left, right), difference in zip(axes[1], pairs, differences):
        image = axis.imshow(
            difference, origin="lower", aspect="auto", extent=(0, 1, HAND_BIN_START, HAND_BIN_END - 1),
            cmap="RdBu_r", vmin=-difference_limit, vmax=difference_limit,
        )
        axis.set_title(f"Mean cadence image: {left} - {right}")
        axis.set_xlabel("IMU-aligned cycle phase")
        axis.set_ylabel("Direct-relative range bin")
        figure.colorbar(image, ax=axis, label="relative dB")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_motion_zoom(captures: list[EchoCapture], path: Path, seconds: float = 12.0) -> None:
    moving = [capture for capture in captures if len(capture.marker_times)]
    if not moving:
        return
    raw_samples = sampled_values(moving, lambda item: db(item.real_profile))
    raw_max = float(np.quantile(raw_samples, 0.9995))
    raw_min = raw_max - 80
    differential_samples = sampled_values(
        moving,
        lambda item: db(np.diff(item.real_profile, axis=0, prepend=item.real_profile[:1])),
    )
    differential_limits = (
        float(np.quantile(differential_samples, 0.005)),
        float(np.quantile(differential_samples, 0.995)),
    )
    phase_values = []
    prepared_phase = []
    for capture in moving:
        hand = capture.complex_profile[:, HAND_BIN_START:HAND_BIN_END]
        relative = np.angle(hand * np.conj(capture.complex_profile[:, [0]]))
        unwrapped = np.unwrap(relative, axis=0)
        # Remove a per-bin linear trend so route-clock drift does not consume
        # the entire color range in a short motion-focused view.
        time = capture.times - np.mean(capture.times)
        denominator = np.sum(time * time) + 1e-18
        slope = np.sum(time[:, None] * unwrapped, axis=0) / denominator
        detrended = unwrapped - time[:, None] * slope[None, :]
        detrended -= np.median(detrended, axis=0, keepdims=True)
        prepared_phase.append(detrended)
        phase_values.append(detrended.ravel()[::max(1, detrended.size // 100_000)])
    phase_limit = max(np.pi, float(np.quantile(np.abs(np.concatenate(phase_values)), 0.95)))

    figure, axes = plt.subplots(
        len(moving), 3, figsize=(17, max(4, 3.2 * len(moving))), constrained_layout=True
    )
    axes = np.atleast_2d(axes)
    images = [None] * 3
    for row, (capture, phase) in enumerate(zip(moving, prepared_phase)):
        selected = capture.times <= seconds
        times = capture.times[selected]
        raw = db(capture.real_profile[selected, HAND_BIN_START:HAND_BIN_END])
        difference = db(
            np.diff(
                capture.real_profile[:, HAND_BIN_START:HAND_BIN_END],
                axis=0,
                prepend=capture.real_profile[:1, HAND_BIN_START:HAND_BIN_END],
            )[selected]
        )
        extent = (times[0], times[-1], HAND_BIN_START, HAND_BIN_END - 1)
        views = (
            (raw.T, "magma", raw_min, raw_max),
            (difference.T, "magma", differential_limits[0], differential_limits[1]),
            (phase[selected].T, "RdBu_r", -phase_limit, phase_limit),
        )
        for column, (values, cmap, vmin, vmax) in enumerate(views):
            images[column] = axes[row, column].imshow(
                values, origin="lower", aspect="auto", extent=extent,
                cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest",
            )
            add_annotations(axes[row, column], capture, True)
            axes[row, column].set_xlim(0, seconds)
            axes[row, column].set_ylabel(f"{capture.condition}\nrange bin")
            if row == len(moving) - 1:
                axes[row, column].set_xlabel("Playback time (s)")
    titles = (
        "Legacy magnitude, first 12 s",
        "Frame differential, first 12 s",
        "Direct-referenced unwrapped phase, detrended",
    )
    labels = ("dB", "dB", "radians")
    for column, title in enumerate(titles):
        axes[0, column].set_title(title)
        figure.colorbar(images[column], ax=axes[:, column], label=labels[column], shrink=0.75)
    figure.suptitle("Motion detail | cyan markers are IMU-derived cadence phase", fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(
    captures: list[EchoCapture],
    magnitude_limits: dict[str, list[float]],
    phase_limits: dict[str, float],
    path: Path,
) -> None:
    lines = [
        "# Echo-profile rendering and phase audit",
        "",
        "## Pipeline status",
        "",
        "The existing pipeline discards quadrature phase. `circular_profile()` uses a real `irfft` correlation; downstream alignment and features repeatedly apply `abs()`. The on-watch `AcousticGateProcessor` likewise computes a real vDSP correlation. The raw input/reference WAV files are therefore required to reconstruct phase.",
        "",
        "This renderer constructs the analytic signal of the real matched-filter output. Its magnitude is the correlation envelope and its angle is the recovered quadrature phase. Phase is referenced to the direct-path bin frame by frame, then unwrapped independently per range bin over time.",
        "",
        "Caution: this is a phase-recovery feasibility analysis, not calibrated displacement. A chirp spans frequency, the output route converts 48 kHz source audio to 44.1 kHz, and low-SNR bins have arbitrary phase. Smooth phase confined to coherent, hand-range bins is meaningful; large unstructured wraps are not.",
        "",
        "## Captures",
        "",
        "| Condition | FPS | Raw direct bin | Aligned direct bin | Lag-bin spacing | Range resolution | Direct SNR | Peak drift | Median hand-bin phase coherence | Marker source |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for capture in captures:
        lines.append(
            f"| {capture.condition} | {capture.frame_rate:.2f} | {capture.raw_direct_path_bin} | 0 | "
            f"{capture.bin_distance_mm:.2f} mm | "
            f"{capture.range_resolution_mm:.2f} mm | {capture.direct_snr_db:.2f} dB | "
            f"{capture.peak_drift_bins:+.2f} bins | "
            f"{capture.phase_coherence_hand:.3f} | {capture.marker_note} |"
        )
    lines.extend([
        "",
        "## Rendering",
        "",
        f"Magnitude limits: `{json.dumps(magnitude_limits, sort_keys=True)}`.",
        f"Phase limits: `{json.dumps(phase_limits, sort_keys=True)}`.",
        "Each view uses one fixed color range across every capture in that view. Raw full-range and raw hand-crop views deliberately share the same limits. Direct path is bin 0 after fractional envelope alignment; expected hand returns are bins 14-56.",
        "The common-mode views first apply a three-frame temporal median, then subtract each frame's mean across the displayed range bins. The final column additionally subtracts the session mean per bin.",
        "",
        "Cadence markers are inferred from the synchronized IMU's dominant rotation axis because the external visual metronome did not save beat timestamps. They identify acoustic/IMU phase consistency but are not independently recorded pose labels.",
        "",
        "## Verdict",
        "",
        "Coherent, time-varying structure is visible beyond the direct path in the expected hand-bin region and survives per-frame range common-mode subtraction. Moving-minus-still variance is range-dependent rather than flat. The channel is therefore not a flat-noise or purely common-mode negative. The present images still do not establish stable finger identity: substantial session drift and phase steps occur in still captures, and each finger label belongs to only one recording.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--metadata", type=Path, nargs="+")
    source.add_argument("--directory", type=Path)
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--output-dir", type=Path, default=Path("analysis/results/echo_profiles"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = args.metadata or discover_metadata(args.directory)
    if args.conditions:
        wanted = set(args.conditions)
        paths = [
            path for path in paths
            if capture_condition(json.loads(path.read_text(encoding="utf-8"))) in wanted
        ]
    if not paths:
        raise SystemExit("No matching acoustic metadata files found")
    captures = []
    for path in paths:
        print(f"Processing {path.name}...", flush=True)
        captures.append(process_capture(path))
    order = {name: index for index, name in enumerate(args.conditions or [])}
    if order:
        captures.sort(key=lambda item: order[item.condition])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    magnitude_path = args.output_dir / "echo_magnitude_views.png"
    phase_path = args.output_dir / "echo_phase_views.png"
    zoom_path = args.output_dir / "echo_motion_zoom.png"
    common_mode_path = args.output_dir / "echo_common_mode_views.png"
    localization_path = args.output_dir / "localization_diagnostics.png"
    report_path = args.output_dir / "report.md"
    magnitude_limits = plot_magnitude(captures, magnitude_path)
    phase_limits = plot_phase(captures, phase_path)
    plot_motion_zoom(captures, zoom_path)
    common_mode_limits = plot_common_mode(captures, common_mode_path)
    magnitude_limits["common_mode"] = common_mode_limits
    plot_localization_diagnostics(captures, localization_path)
    write_report(captures, magnitude_limits, phase_limits, report_path)
    for output in (
        magnitude_path, phase_path, zoom_path, common_mode_path,
        localization_path, report_path,
    ):
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
