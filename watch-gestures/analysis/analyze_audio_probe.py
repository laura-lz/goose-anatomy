#!/usr/bin/env python3
"""Analyze staged Apple Watch full-duplex acoustic-gate captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt


REFLECTION_BIN_START = 14
REFLECTION_BIN_END = 57


def mono_float(path: Path) -> tuple[int, np.ndarray]:
    rate, values = wavfile.read(path)
    if values.ndim > 1:
        values = values[:, 0]
    if np.issubdtype(values.dtype, np.integer):
        values = values.astype(np.float64) / max(abs(np.iinfo(values.dtype).min), np.iinfo(values.dtype).max)
    else:
        values = values.astype(np.float64)
    return rate, values


def circular_profile(frame: np.ndarray, reference: np.ndarray) -> np.ndarray:
    frame = frame - np.mean(frame)
    reference = reference - np.mean(reference)
    energy = np.sum(reference * reference) + 1e-18
    return np.fft.irfft(np.fft.rfft(frame) * np.conj(np.fft.rfft(reference)), n=len(frame)) / energy


def unwrap_bins(peaks: np.ndarray, frame_length: int) -> np.ndarray:
    unwrapped = np.empty_like(peaks, dtype=float)
    unwrapped[0] = peaks[0]
    for index in range(1, len(peaks)):
        candidates = peaks[index] + np.array([-frame_length, 0, frame_length])
        unwrapped[index] = candidates[np.argmin(np.abs(candidates - unwrapped[index - 1]))]
    return unwrapped


def playback_window(frame: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    """Trim recorder startup/tail while preserving the requested playback duration."""
    frame_duration = float(metadata.get("chirp_samples", 600)) / float(metadata.get("input_sample_rate_hz", 48_000))
    duration = float(metadata.get("duration_s", frame.time_s.max()))
    if "in_band_power" in frame:
        baseline_count = min(10, len(frame))
        baseline = max(float(frame.in_band_power.iloc[:baseline_count].median()), 1e-18)
        typical_playback = max(float(frame.in_band_power.quantile(0.75)), baseline)
        in_band_threshold = max(baseline * 100, typical_playback * 1e-4)
        present = (frame.in_band_power >= in_band_threshold) & (frame.snr_db >= 10)
    else:
        magnitude_threshold = 0.2 * float(frame.peak_magnitude.quantile(0.75))
        present = (frame.peak_magnitude >= magnitude_threshold) & (frame.snr_db >= 10)
    sustained = np.convolve(present.to_numpy(dtype=int), np.ones(5, dtype=int), mode="valid") >= 5
    onset = int(np.flatnonzero(sustained)[0]) if sustained.any() else 0
    count = max(1, int(round(duration / frame_duration)))
    playback = frame.iloc[onset : min(len(frame), onset + count)].copy().reset_index(drop=True)
    playback["playback_time_s"] = np.arange(len(playback)) * frame_duration
    playback.attrs["onset_frame"] = onset
    return playback


def capability_report(metadata: dict) -> None:
    targets = metadata.get("requested_sample_rate_sequence_hz")
    if targets is None:
        targets = [metadata.get("requested_sample_rate_hz", "unknown")]
    print("Desired rate sequence: " + ", ".join(f"{value} Hz" for value in targets))
    print("setPreferredSampleRate available on watchOS: " + str(metadata.get("preferred_sample_rate_api_available", False)))
    if metadata.get("sample_rate_request_results"):
        print("Rate request results: " + json.dumps(metadata["sample_rate_request_results"], sort_keys=True))
    print(f"Granted session rate: {metadata.get('session_sample_rate_hz', 'unknown')} Hz")
    print(f"Input rate: {metadata.get('input_sample_rate_hz', 'unknown')} Hz")
    print(f"Output rate: {metadata.get('output_sample_rate_hz', 'unknown')} Hz")
    print(f"Granted mode: {metadata.get('session_mode', 'unknown')}")
    print(f"Measurement offered: {metadata.get('measurement_available', False)}")
    print("Available modes: " + ", ".join(metadata.get("available_modes", [])))
    print(f"Output route: {metadata.get('output_route', 'unknown')}")
    if metadata.get("wrist_side"):
        print(
            "Geometry: "
            f"{metadata.get('wrist_side')} wrist, crown {metadata.get('crown_side', 'unknown')}, "
            f"mount {metadata.get('wrist_mount_side', 'not recorded')}"
        )
    if metadata.get("band_mode"):
        print(f"Band mode: {metadata['band_mode']}")
    if metadata.get("chirp_samples"):
        print(
            f"Synchronized chirp: {metadata['chirp_samples']} input samples / "
            f"{metadata.get('output_chirp_samples', 'unknown')} output samples over "
            f"{metadata.get('chirp_duration_s', 'unknown')} s"
        )
    input_rate = float(metadata.get("input_sample_rate_hz", 0))
    output_rate = float(metadata.get("output_sample_rate_hz", 0))
    route_rate = min(input_rate, output_rate)
    measurement_granted = metadata.get("session_mode") == "AVAudioSessionModeMeasurement"
    if measurement_granted and not metadata.get("measurement_available"):
        print("NOTE: Measurement is active even though availableModes did not advertise it")
    if measurement_granted and route_rate >= 95_000:
        print("CAPABILITY: FULL - faithful EchoForce 20-29 kHz and WatchHand bands are available")
    elif measurement_granted and route_rate >= 47_000:
        print("CAPABILITY: SHIFTED - WatchHand plus shifted-band EchoForce are testable; faithful 20-29 kHz EchoForce is not")
    elif measurement_granted and route_rate >= 42_000:
        print("CAPABILITY: LIMITED - WatchHand is testable; inward sensing must use a narrower sub-21-kHz band")
    elif measurement_granted:
        print("CAPABILITY: PARTIAL - Measurement is active but the route is too slow for the target bands")
    else:
        print("CAPABILITY: FAIL - measurement mode is not offered")


def extract_aligned_profiles(
    recorded: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    metadata: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return direct-path-aligned echo profiles and per-frame peak metrics."""
    frame_length = int(metadata.get("chirp_samples", len(reference)))
    if len(reference) != frame_length:
        reference = reference[:frame_length]
    frame_count = len(recorded) // frame_length
    if frame_count < 40:
        raise SystemExit("Audio input is too short for the acoustic gate")

    low = float(metadata.get("start_frequency_hz", 1_000))
    high = min(float(metadata.get("end_frequency_hz", 3_000)), sample_rate * 0.48)
    sos = butter(5, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    recorded = sosfiltfilt(sos, recorded)
    reference = sosfiltfilt(sos, reference)

    profiles = np.stack(
        [
            circular_profile(recorded[index * frame_length : (index + 1) * frame_length], reference)
            for index in range(frame_count)
        ]
    )
    # Establish the fixed speaker-to-microphone path while the wearer is still,
    # then track that local peak. A moving hand reflection or noise burst can be
    # stronger than the direct path and must not redefine the alignment origin.
    global_peaks = np.argmax(np.abs(profiles), axis=1)
    frame_duration = frame_length / sample_rate
    anchor_count = min(frame_count, max(20, int(round(2.0 / frame_duration))))
    anchor = int(np.bincount(global_peaks[:anchor_count], minlength=frame_length).argmax())
    search_offsets = np.arange(-8, 9)
    search_bins = (anchor + search_offsets) % frame_length
    peaks = search_bins[np.argmax(np.abs(profiles[:, search_bins]), axis=1)]
    magnitudes = np.abs(profiles[np.arange(frame_count), peaks])
    snrs = []
    aligned = []
    peak_widths = []
    for profile, peak in zip(profiles, peaks):
        distances = np.minimum(np.abs(np.arange(frame_length) - peak), frame_length - np.abs(np.arange(frame_length) - peak))
        noise = np.sqrt(np.mean(profile[distances > 8] ** 2))
        snrs.append(20 * np.log10((abs(profile[peak]) + 1e-18) / (noise + 1e-18)))
        aligned.append(np.array([profile[(peak + offset) % frame_length] for offset in range(60)]))
        threshold = abs(profile[peak]) / np.sqrt(2)
        width = 1
        for direction in (-1, 1):
            for offset in range(1, frame_length // 2):
                if abs(profile[(peak + direction * offset) % frame_length]) < threshold:
                    break
                width += 1
        peak_widths.append(width)
    return np.stack(aligned), peaks, magnitudes, np.asarray(snrs), np.asarray(peak_widths)


def raw_frame_quality(
    recorded: np.ndarray,
    frame_length: int,
    sample_rate: int,
    low: float,
    high: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return spectral distortion proxies and clipping diagnostics per frame."""
    frame_count = len(recorded) // frame_length
    frames = recorded[: frame_count * frame_length].reshape(frame_count, frame_length)
    window = np.hanning(frame_length)
    frequencies = np.fft.rfftfreq(frame_length, 1 / sample_rate)
    spectra = np.abs(np.fft.rfft(frames * window, axis=1)) ** 2 / (np.sum(window) ** 2 + 1e-18)
    valid = frequencies >= 20
    in_band = (frequencies >= low) & (frequencies <= high)
    out_band = valid & ~in_band
    in_power = np.sum(spectra[:, in_band], axis=1)
    out_power = np.sum(spectra[:, out_band], axis=1)
    out_dbfs = 10 * np.log10(out_power + 1e-18)
    out_to_in_db = 10 * np.log10((out_power + 1e-18) / (in_power + 1e-18))
    clipping = np.sum(np.abs(frames) >= 0.999, axis=1)
    input_peaks = np.max(np.abs(frames), axis=1)
    return in_power, out_power, out_dbfs, out_to_in_db, clipping, input_peaks


def analyze_signal(
    recorded: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    metadata: dict,
) -> pd.DataFrame:
    frame_length = int(metadata.get("chirp_samples", len(reference)))
    aligned, peaks, magnitudes, snrs, peak_widths = extract_aligned_profiles(
        recorded,
        reference,
        sample_rate,
        metadata,
    )
    frame_count = len(aligned)
    reflection_profiles = aligned[:, REFLECTION_BIN_START:REFLECTION_BIN_END]
    differential = np.sqrt(np.mean(np.diff(reflection_profiles, axis=0) ** 2, axis=1))
    differential = np.concatenate([[0], differential])

    initial_count = min(16, frame_count)
    baseline = np.median(magnitudes[:initial_count]) + 1e-18
    trend_db = 20 * np.log10((magnitudes + 1e-18) / baseline)
    unwrapped = unwrap_bins(peaks, frame_length)
    jitter = pd.Series(unwrapped).rolling(100, min_periods=2).std().fillna(0).to_numpy()
    low = float(metadata.get("start_frequency_hz", 1_000))
    high = min(float(metadata.get("end_frequency_hz", 3_000)), sample_rate * 0.48)
    in_power, out_power, out_dbfs, out_to_in_db, clipping, input_peaks = raw_frame_quality(
        recorded,
        frame_length,
        sample_rate,
        low,
        high,
    )
    times = np.arange(frame_count) * frame_length / sample_rate
    return pd.DataFrame(
        {
            "frame": np.arange(frame_count),
            "time_s": times,
            "peak_bin": peaks,
            "peak_magnitude": magnitudes,
            "snr_db": snrs,
            "peak_width_bins": peak_widths,
            "jitter_bins_rolling100": jitter,
            "peak_trend_db": trend_db,
            "differential_energy": differential,
            "in_band_power": in_power,
            "out_of_band_power": out_power,
            "out_of_band_dbfs": out_dbfs,
            "out_to_in_band_db": out_to_in_db,
            "clipped_samples": clipping,
            "input_peak_abs": input_peaks,
        }
    )


def gate_report(frame: pd.DataFrame, metadata: dict) -> None:
    frame_duration = float(metadata.get("chirp_samples", 600)) / float(metadata.get("input_sample_rate_hz", 48_000))
    playback = playback_window(frame, metadata)
    early = playback[(playback.playback_time_s >= 0.1) & (playback.playback_time_s < 0.8)]
    late_start = max(2.0, float(metadata.get("duration_s", 8.0)) - 2.0)
    late = playback[playback.playback_time_s >= late_start]
    still = playback[(playback.playback_time_s >= 0.2) & (playback.playback_time_s < 2.0)]
    active = playback[playback.playback_time_s >= 2.2]

    early_magnitude = float(early.peak_magnitude.median())
    late_magnitude = float(late.peak_magnitude.median())
    decay_db = 20 * np.log10((late_magnitude + 1e-18) / (early_magnitude + 1e-18))
    still_diff = float(still.differential_energy.median())
    active_diff = float(active.differential_energy.median())
    motion_gain_db = 20 * np.log10((active_diff + 1e-18) / (still_diff + 1e-18))
    still_p90 = float(still.differential_energy.quantile(0.9))
    active_p90 = float(active.differential_energy.quantile(0.9))
    p90_gain_db = 20 * np.log10((active_p90 + 1e-18) / (still_p90 + 1e-18))
    still_magnitude = float(still.peak_magnitude.median())
    active_magnitude = float(active.peak_magnitude.median())
    magnitude_change_db = 20 * np.log10((active_magnitude + 1e-18) / (still_magnitude + 1e-18))
    median_snr = float(playback.snr_db.median())
    median_peak_width = float(playback.peak_width_bins.median())
    median_out_dbfs = float(playback.out_of_band_dbfs.median())
    median_out_to_in = float(playback.out_to_in_band_db.median())
    clipping_count = int(playback.clipped_samples.sum())
    input_peak = float(playback.input_peak_abs.max())
    unwrapped = unwrap_bins(playback.peak_bin.to_numpy(), int(metadata.get("chirp_samples", 600)))
    jitter = float(np.std(unwrapped[-100:], ddof=1))
    early_baseline = float(early.peak_magnitude.median())
    two_second_index = min(len(playback) - 1, max(0, int(round(2 / frame_duration)) - 1))
    two_second_change_db = 20 * np.log10(
        (float(playback.iloc[two_second_index].peak_magnitude) + 1e-18) / (early_baseline + 1e-18)
    )

    print(f"Analyzed playback frames: {len(playback)} (onset at recorded frame {playback.attrs['onset_frame']})")
    print(f"Median direct-path peak bin: {playback.peak_bin.median():.1f}")
    print(f"Median peak magnitude: {playback.peak_magnitude.median():.6f}")
    print(f"Median SNR: {median_snr:.2f} dB")
    print(f"Median direct-path -3 dB width: {median_peak_width:.2f} bins")
    print(f"Median out-of-band energy: {median_out_dbfs:.2f} dBFS-like")
    print(f"Median out/in-band energy ratio: {median_out_to_in:+.2f} dB")
    print(f"Receive clipping: {clipping_count} samples; raw peak {input_peak:.4f} FS")
    print(f"Peak jitter, last 100 frames: {jitter:.2f} bins")
    print(f"Differential reflection bins: {REFLECTION_BIN_START}-{REFLECTION_BIN_END - 1} (direct path excluded)")
    print(f"Peak change at 2 s vs post-onset baseline: {two_second_change_db:+.2f} dB")
    print(f"Early-to-late peak change: {decay_db:+.2f} dB")
    stage = metadata.get("stage")
    action = "grip/release" if stage == "inward" else "finger motion"
    print(f"{action.title()} differential gain over first-2-s still period: {motion_gain_db:+.2f} dB")
    print(f"{action.title()} 90th-percentile differential gain: {p90_gain_db:+.2f} dB")
    print(f"{action.title()} direct-peak magnitude change: {magnitude_change_db:+.2f} dB")

    if median_snr < 10:
        print("GATE: FAIL - no unambiguous direct-path peak")
    elif stage == "audible":
        print("GATE: AUDIBLE PLUMBING PASS")
    elif decay_db < -10 and motion_gain_db >= 3:
        print(f"GATE: DEGRADED PASS - AEC-like decay, but {action} reflections survive")
    elif decay_db < -10:
        print(f"GATE: AT RISK - AEC-like decay and no {action} reflection evidence")
    elif motion_gain_db >= 3:
        print(f"GATE: PASS CANDIDATE - persistent direct path and {action} differential response")
    else:
        print(f"GATE: PLUMBING PASS, RESPONSE UNPROVEN - repeat with deliberate {action}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--input", type=Path, help="Recorded microphone WAV for audible/outward/inward stages")
    parser.add_argument("--reference", type=Path, help="One emitted 600-sample chirp WAV")
    parser.add_argument("--output", type=Path, default=Path("analysis/audio_gate_frames.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    capability_report(metadata)
    if metadata.get("stage") == "capability":
        return
    if args.input is None or args.reference is None:
        raise SystemExit("--input and --reference are required for signal stages")
    input_rate, recorded = mono_float(args.input)
    reference_rate, reference = mono_float(args.reference)
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference sample-rate mismatch: {input_rate} vs {reference_rate}")
    frame = analyze_signal(recorded, reference, input_rate, metadata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    gate_report(frame, metadata)
    print(f"Saved frame metrics: {args.output}")


if __name__ == "__main__":
    main()
