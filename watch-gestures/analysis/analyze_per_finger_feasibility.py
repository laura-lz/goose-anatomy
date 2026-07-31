#!/usr/bin/env python3
"""Run the bounded six-block per-finger acoustic feasibility decision."""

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
from scipy.signal import butter, sosfiltfilt
from scipy.stats import binomtest

from analyze_audio_probe import circular_profile, mono_float
from analyze_cadence_gate import HAND_BIN_END, HAND_BIN_START, companion_path
from analyze_cadence_mechanism import circular_samples, parabolic_peak, phase_fold


CONDITIONS = ("still_start", "all", "thumb", "index", "pinky", "still_end")
DYNAMIC_CONDITIONS = ("all", "thumb", "index", "pinky")
FINGERS = ("thumb", "index", "pinky")
TARGET_HZ = 1.0
TRIM_SECONDS = 3.0
DETECTION_DB = 6.0
MIN_DETECTED_BINS = 3
MIN_SPLIT_MATCHES = 5


@dataclass
class Capture:
    condition: str
    frame_rate: float
    values: np.ndarray
    residual: np.ndarray
    direct: np.ndarray
    attitude: np.ndarray
    peak_shift: np.ndarray
    direct_peak_drift_bins: float
    median_direct_snr_db: float
    frame_clock_valid: bool
    metadata_file: str


def discover_metadata(directory: Path) -> list[Path]:
    captures: dict[str, Path] = {}
    for path in sorted(directory.glob("audio_gate_per_finger*_metadata_*.json")):
        captures[path.name.split("_metadata_", 1)[0]] = path
    return list(captures.values())


def find_playback(raw_profiles: np.ndarray, frame_rate: float, duration: float) -> slice:
    magnitudes = np.max(np.abs(raw_profiles), axis=1)
    typical = float(np.quantile(magnitudes, 0.75))
    present = magnitudes >= max(1e-12, 0.2 * typical)
    sustained = np.convolve(present.astype(int), np.ones(5, dtype=int), mode="valid") >= 5
    onset = int(np.flatnonzero(sustained)[0]) if sustained.any() else 0
    count = min(len(raw_profiles) - onset, int(round(duration * frame_rate)))
    return slice(onset, onset + count)


def aligned_profiles(
    recorded: np.ndarray,
    reference: np.ndarray,
    sample_rate: int,
    metadata: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    frame_length = int(metadata["chirp_samples"])
    reference = reference[:frame_length]
    frame_count = len(recorded) // frame_length
    frames = recorded[:frame_count * frame_length].reshape(frame_count, frame_length)
    low = float(metadata["start_frequency_hz"])
    high = float(metadata["end_frequency_hz"])
    sos = butter(5, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, frames.reshape(-1)).reshape(frame_count, frame_length)
    filtered_reference = sosfiltfilt(sos, reference)
    raw = np.stack([circular_profile(frame, filtered_reference) for frame in filtered])
    frame_rate = sample_rate / frame_length
    playback = find_playback(raw, frame_rate, float(metadata.get("duration_s", 90)))
    raw = raw[playback]

    global_peaks = np.argmax(np.abs(raw), axis=1)
    baseline_count = min(len(raw), max(20, int(round(2 * frame_rate))))
    anchor = int(np.bincount(global_peaks[:baseline_count], minlength=frame_length).argmax())
    integer_peaks: list[int] = []
    fractional_peaks: list[float] = []
    for profile in raw:
        recent = integer_peaks[-41:]
        center = int(round(float(np.median(recent)))) if recent else anchor
        search = (center + np.arange(-8, 9)) % frame_length
        peak = int(search[np.argmax(np.abs(profile[search]))])
        integer_peaks.append(peak)
        fractional_peaks.append(parabolic_peak(np.abs(profile), peak))

    fractional = np.asarray(fractional_peaks)
    aligned = np.stack([
        circular_samples(profile, peak + np.arange(frame_length))
        for profile, peak in zip(raw, fractional)
    ])
    direct = np.abs(aligned[:, 0])
    noise = np.sqrt(np.mean(aligned[:, 9:] ** 2, axis=1))
    snr = 20 * np.log10((direct + 1e-18) / (noise + 1e-18))
    return raw, aligned, snr, fractional, frame_rate


def synchronized_attitude(
    imu_path: Path,
    metadata: dict,
    frame_count: int,
    frame_rate: float,
) -> np.ndarray:
    frame = pd.read_csv(imu_path)
    required = ["device_timestamp", "gravx", "gravy", "gravz"]
    if any(column not in frame for column in required):
        raise SystemExit(f"Missing gravity-referenced IMU columns in {imu_path.name}")
    quaternion_columns = ["qx", "qy", "qz", "qw"]
    if all(column in frame for column in quaternion_columns):
        quaternion = frame[quaternion_columns].to_numpy(dtype=float)
        for index in range(1, len(quaternion)):
            if np.dot(quaternion[index - 1], quaternion[index]) < 0:
                quaternion[index] *= -1
    else:
        quaternion = np.empty((len(frame), 0))
    gravity = frame[["gravx", "gravy", "gravz"]].to_numpy(dtype=float)
    motion = np.column_stack([quaternion, gravity])
    motion_time = frame.device_timestamp.to_numpy(dtype=float)
    anchor = float(metadata["playback_clock_anchor"]["uptime_s"])
    audio_time = anchor + np.arange(frame_count) / frame_rate
    return np.column_stack([
        np.interp(audio_time, motion_time, motion[:, axis])
        for axis in range(motion.shape[1])
    ])


def regress_attitude(values: np.ndarray, attitude: np.ndarray) -> np.ndarray:
    time = np.linspace(-1, 1, len(values))[:, None]
    # qx/qy/qz provide a non-redundant local orientation parameterization for
    # these small movements. Regressing quaternion plus gravity duplicates the
    # same attitude and makes the least-squares system poorly conditioned.
    orientation = attitude[:, :3] if attitude.shape[1] >= 7 else attitude[:, -3:]
    centered = orientation - np.mean(orientation, axis=0, keepdims=True)
    scale = np.std(centered, axis=0, keepdims=True)
    keep = scale[0] > 1e-8
    standardized = centered[:, keep] / scale[:, keep]
    design = np.column_stack([np.ones(len(values)), time, standardized])
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    attitude_prediction = np.einsum("ij,jk->ik", design[:, 2:], coefficients[2:])
    return values - attitude_prediction


def trim(values: np.ndarray, frame_rate: float) -> np.ndarray:
    count = int(round(TRIM_SECONDS * frame_rate))
    return values[count:-count]


def process_capture(metadata_path: Path, profiles_dir: Path) -> Capture:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    condition = metadata.get("per_finger_condition")
    if metadata.get("stage") != "per_finger" or condition not in CONDITIONS:
        raise SystemExit(f"Not a bounded per-finger capture: {metadata_path.name}")
    input_rate, recorded = mono_float(companion_path(metadata_path, "input", ".wav"))
    reference_rate, reference = mono_float(companion_path(metadata_path, "reference", ".wav"))
    if input_rate != reference_rate:
        raise SystemExit(f"Input/reference rate mismatch in {metadata_path.name}")
    raw, aligned, snr, fractional_peaks, frame_rate = aligned_profiles(
        recorded, reference, input_rate, metadata
    )
    frame_length = int(metadata["chirp_samples"])
    unwrapped_peaks = np.unwrap(fractional_peaks * 2 * np.pi / frame_length) * frame_length / (2 * np.pi)
    peak_time = np.arange(len(unwrapped_peaks)) / frame_rate
    peak_slope = np.polyfit(peak_time, unwrapped_peaks, 1)[0]
    direct_peak_drift = float(peak_slope * float(metadata.get("duration_s", 90)))
    peak_shift = fractional_peaks - np.round(fractional_peaks)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        profiles_dir / f"{condition}_raw_profiles.npz",
        raw_correlation=raw.astype(np.float32),
        fractional_direct_peak_shift=peak_shift.astype(np.float32),
        frame_rate_hz=np.asarray(frame_rate),
        metadata_file=np.asarray(metadata_path.name),
    )

    magnitude = median_filter(np.abs(aligned), size=(3, 1), mode="nearest")
    log_magnitude = np.log10(magnitude + 1e-12)
    normalized = log_magnitude - log_magnitude[:, [0]]
    attitude = synchronized_attitude(
        companion_path(metadata_path, "imu", ".csv"), metadata, len(normalized), frame_rate
    )
    values = trim(normalized[:, HAND_BIN_START:HAND_BIN_END], frame_rate)
    attitude = trim(attitude, frame_rate)
    direct = trim(log_magnitude[:, [0]], frame_rate)
    peak_shift = trim(peak_shift[:, None], frame_rate)
    return Capture(
        condition=condition,
        frame_rate=frame_rate,
        values=values,
        residual=regress_attitude(values, attitude),
        direct=direct,
        attitude=attitude,
        peak_shift=peak_shift,
        direct_peak_drift_bins=direct_peak_drift,
        median_direct_snr_db=float(np.median(snr)),
        frame_clock_valid=(
            int(metadata.get("chirp_samples", 0)) == 600
            and abs(frame_rate - 80.0) <= 0.1
            and bool(metadata.get("implicit_output_sample_rate_conversion"))
            and abs(direct_peak_drift) <= 4.0
        ),
        metadata_file=metadata_path.name,
    )


def modulation(values: np.ndarray, frame_rate: float, target: float = TARGET_HZ) -> np.ndarray:
    centered = values - np.mean(values, axis=0, keepdims=True)
    time = np.arange(len(values)) / frame_rate
    carrier = np.exp(-2j * np.pi * target * time)
    return 2 * np.abs(np.sum(centered * carrier[:, None], axis=0)) / len(values)


def split_modulation(capture: Capture, residual: bool = True) -> list[np.ndarray]:
    values = capture.residual if residual else capture.values
    middle = len(values) // 2
    return [
        modulation(values[:middle], capture.frame_rate),
        modulation(values[middle:], capture.frame_rate),
    ]


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator > 0 else 0.0


def excess_pattern(amplitude: np.ndarray, baseline: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(amplitude * amplitude - baseline * baseline, 0))


def evaluate(captures: dict[str, Capture]) -> tuple[pd.DataFrame, dict, dict[str, np.ndarray]]:
    still_raw = np.stack([modulation(captures[name].values, captures[name].frame_rate) for name in ("still_start", "still_end")])
    still_residual = np.stack([modulation(captures[name].residual, captures[name].frame_rate) for name in ("still_start", "still_end")])
    baseline_raw = np.sqrt(np.mean(still_raw ** 2, axis=0)) + 1e-12
    baseline_residual = np.sqrt(np.mean(still_residual ** 2, axis=0)) + 1e-12
    rows = []
    patterns: dict[str, np.ndarray] = {}
    score_vectors: dict[str, np.ndarray] = {}
    for condition in CONDITIONS:
        capture = captures[condition]
        raw_amplitude = modulation(capture.values, capture.frame_rate)
        residual_amplitude = modulation(capture.residual, capture.frame_rate)
        raw_score = 20 * np.log10((raw_amplitude + 1e-12) / baseline_raw)
        residual_score = 20 * np.log10((residual_amplitude + 1e-12) / baseline_residual)
        score_vectors[condition] = residual_score
        pattern = excess_pattern(residual_amplitude, baseline_residual)
        patterns[condition] = pattern
        top = np.sort(residual_score)[-5:]
        detected_bins = int(np.sum(residual_score >= DETECTION_DB))
        attitude_amplitude = modulation(capture.attitude, capture.frame_rate)
        rows.append({
            "condition": condition,
            "frame_rate_hz": capture.frame_rate,
            "frame_clock_valid": capture.frame_clock_valid,
            "median_direct_snr_db": capture.median_direct_snr_db,
            "direct_peak_drift_bins": capture.direct_peak_drift_bins,
            "raw_top5_excess_db": float(np.median(np.sort(raw_score)[-5:])),
            "attitude_residual_top5_excess_db": float(np.median(top)),
            "residual_bins_over_6db": detected_bins,
            "single_finger_detected": condition in FINGERS
                and float(np.median(top)) >= DETECTION_DB
                and detected_bins >= MIN_DETECTED_BINS,
            "attitude_cadence_amplitude": float(np.linalg.norm(attitude_amplitude)),
            "direct_cadence_amplitude_db": float(20 * modulation(capture.direct, capture.frame_rate)[0]),
            "peak_shift_cadence_amplitude_bins": float(modulation(capture.peak_shift, capture.frame_rate)[0]),
            "metadata_file": capture.metadata_file,
        })

    half_patterns: dict[tuple[str, int], np.ndarray] = {}
    for finger in FINGERS:
        for half, amplitude in enumerate(split_modulation(captures[finger])):
            half_patterns[(finger, half)] = excess_pattern(amplitude, baseline_residual)
    predictions = []
    for query_finger in FINGERS:
        for query_half in (0, 1):
            query = half_patterns[(query_finger, query_half)]
            template_half = 1 - query_half
            similarities = {
                finger: cosine(query, half_patterns[(finger, template_half)])
                for finger in FINGERS
            }
            prediction = max(similarities, key=similarities.get)
            predictions.append((query_finger, query_half, prediction, similarities))
    correct = sum(truth == prediction for truth, _, prediction, _ in predictions)
    segment_patterns: dict[str, list[np.ndarray]] = {}
    segment_count = 6
    for finger in FINGERS:
        segment_patterns[finger] = [
            excess_pattern(modulation(segment, captures[finger].frame_rate), baseline_residual)
            for segment in np.array_split(captures[finger].residual, segment_count)
        ]
    segment_confusion = {
        truth: {prediction: 0 for prediction in FINGERS} for truth in FINGERS
    }
    segment_correct = 0
    for truth in FINGERS:
        for segment_index, query in enumerate(segment_patterns[truth]):
            similarities = {}
            for finger in FINGERS:
                templates = [
                    pattern
                    for index, pattern in enumerate(segment_patterns[finger])
                    if not (finger == truth and index == segment_index)
                ]
                similarities[finger] = cosine(query, np.mean(templates, axis=0))
            prediction = max(similarities, key=similarities.get)
            segment_confusion[truth][prediction] += 1
            segment_correct += prediction == truth
    segment_total = segment_count * len(FINGERS)
    segment_p = float(
        binomtest(segment_correct, segment_total, 1 / len(FINGERS), alternative="greater").pvalue
    )
    similarity = np.asarray([
        [cosine(patterns[left], patterns[right]) for right in FINGERS]
        for left in FINGERS
    ])
    finger_rows = pd.DataFrame(rows).set_index("condition").loc[list(FINGERS)]
    all_detected = bool(finger_rows.single_finger_detected.all())
    valid = all(capture.frame_clock_valid for capture in captures.values())
    direct_ok = all(capture.median_direct_snr_db >= 10 for capture in captures.values())
    if not valid:
        verdict = "INVALID: 600-SAMPLE / 80 FPS FRAME CLOCK WAS NOT CONFIRMED"
    elif not direct_ok:
        verdict = "INVALID: DIRECT PATH SNR FELL BELOW 10 DB"
    elif not all_detected:
        verdict = "NO DETECTABLE MODULATION FOR AT LEAST ONE SINGLE FINGER - POSE OUT"
    elif correct >= MIN_SPLIT_MATCHES:
        verdict = "PER-FINGER RANGE STRUCTURE EXISTS - POSE REPLICATION DEFENSIBLE"
    else:
        verdict = "ONLY GLOBAL OR NON-REPRODUCIBLE MODULATION - POSE OUT"
    details = {
        "verdict": verdict,
        "split_half_correct": correct,
        "split_half_total": len(predictions),
        "pairwise_similarity": similarity,
        "predictions": predictions,
        "segment_correct": segment_correct,
        "segment_total": segment_total,
        "segment_p": segment_p,
        "segment_confusion": segment_confusion,
        "baseline_raw": baseline_raw,
        "baseline_residual": baseline_residual,
    }
    return pd.DataFrame(rows), details, score_vectors


def plot_report(
    captures: dict[str, Capture],
    frame: pd.DataFrame,
    details: dict,
    scores: dict[str, np.ndarray],
    path: Path,
) -> None:
    dynamic = list(DYNAMIC_CONDITIONS)
    raw_scores = []
    residual_scores = []
    for condition in dynamic:
        capture = captures[condition]
        raw = modulation(capture.values, capture.frame_rate)
        residual = modulation(capture.residual, capture.frame_rate)
        raw_scores.append(20 * np.log10((raw + 1e-12) / details["baseline_raw"]))
        residual_scores.append(scores[condition])
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    limit = max(6, float(np.quantile(np.abs(np.vstack(raw_scores + residual_scores)), 0.98)))
    for axis, values, title in (
        (axes[0, 0], raw_scores, "Before attitude regression"),
        (axes[0, 1], residual_scores, "After attitude regression"),
    ):
        image = axis.imshow(
            values, aspect="auto", cmap="RdBu_r", vmin=-limit, vmax=limit,
            extent=(HAND_BIN_START, HAND_BIN_END - 1, len(dynamic) - 0.5, -0.5),
        )
        axis.set_yticks(range(len(dynamic)), dynamic)
        axis.set_xlabel("Direct-path-relative range bin")
        axis.set_title(title)
    figure.colorbar(image, ax=axes[0, :], label="1 Hz modulation vs still (dB)")

    similarity = details["pairwise_similarity"]
    image_similarity = axes[1, 0].imshow(similarity, vmin=0, vmax=1, cmap="viridis")
    axes[1, 0].set_xticks(range(len(FINGERS)), FINGERS)
    axes[1, 0].set_yticks(range(len(FINGERS)), FINGERS)
    axes[1, 0].set_title(
        f"Residual cosine; halves {details['split_half_correct']}/6, "
        f"segments {details['segment_correct']}/{details['segment_total']}"
    )
    for row in range(len(FINGERS)):
        for column in range(len(FINGERS)):
            axes[1, 0].text(column, row, f"{similarity[row, column]:.2f}", ha="center", va="center", color="white")
    figure.colorbar(image_similarity, ax=axes[1, 0])

    for condition in CONDITIONS:
        capture = captures[condition]
        gravity = capture.attitude[:, -3:]
        folded = phase_fold(gravity, capture.frame_rate, TARGET_HZ, bins=40)
        delta = folded - np.mean(folded, axis=0, keepdims=True)
        gravity_change = np.linalg.norm(delta, axis=1)
        tilt_degrees = np.degrees(np.arcsin(np.clip(gravity_change, 0, 1)))
        axes[1, 1].plot(np.linspace(0, 1, len(delta)), tilt_degrees, label=condition)
    axes[1, 1].set_title("Gravity-referenced attitude over cadence phase")
    axes[1, 1].set_xlabel("Cycle phase")
    axes[1, 1].set_ylabel("Gravity-vector tilt (degrees)")
    axes[1, 1].legend(fontsize=8, ncol=2)
    figure.suptitle(details["verdict"], fontsize=12, fontweight="bold")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_phase(captures: dict[str, Capture], path: Path) -> None:
    figure, axes = plt.subplots(len(DYNAMIC_CONDITIONS), 1, figsize=(10, 9), constrained_layout=True)
    folds = {
        condition: phase_fold(captures[condition].residual, captures[condition].frame_rate, TARGET_HZ)
        for condition in DYNAMIC_CONDITIONS
    }
    folds = {key: value - np.mean(value, axis=0, keepdims=True) for key, value in folds.items()}
    limit = max(float(np.quantile(np.abs(value), 0.995)) for value in folds.values())
    for axis, condition in zip(axes, DYNAMIC_CONDITIONS):
        image = axis.imshow(
            folds[condition].T, origin="lower", aspect="auto", cmap="RdBu_r",
            vmin=-limit, vmax=limit,
            extent=(0, 1, HAND_BIN_START, HAND_BIN_END - 1),
        )
        axis.set_title(condition)
        axis.set_ylabel("Range bin")
    axes[-1].set_xlabel("Relax-flex-relax cycle phase")
    figure.colorbar(image, ax=axes, label="Attitude-residual log echo")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=180)
    plt.close(figure)


def write_report(frame: pd.DataFrame, details: dict, path: Path) -> None:
    lines = [
        "# Bounded per-finger acoustic feasibility report",
        "",
        f"**Verdict: {details['verdict']}**",
        "",
        f"Split-half finger-pattern matches: {details['split_half_correct']}/{details['split_half_total']} (pass threshold {MIN_SPLIT_MATCHES}/6).",
        f"Supporting six-segment leave-one-out matches: {details['segment_correct']}/{details['segment_total']} (one-sided chance p = {details['segment_p']:.3f}). This does not alter the predeclared split-half verdict.",
        "",
        "| Block | Direct SNR | Peak drift | Raw top-5 | After attitude regression | Bins >= 6 dB |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in frame.itertuples():
        lines.append(
            f"| {row.condition} | {row.median_direct_snr_db:.2f} dB | {row.direct_peak_drift_bins:+.2f} bins | "
            f"{row.raw_top5_excess_db:.2f} dB | {row.attitude_residual_top5_excess_db:.2f} dB | "
            f"{row.residual_bins_over_6db} |"
        )
    lines.extend([
        "",
        "Segment confusion (rows are true labels): `" + json.dumps(details["segment_confusion"], sort_keys=True) + "`",
        "",
        "The decision uses fractional sliding direct-path alignment, a three-frame temporal median filter, direct-path magnitude normalization, and linear removal of synchronized gravity-referenced attitude. Full unaligned matched-filter profiles are retained in the profiles directory; raw WAV and reference files remain the source of truth.",
        "",
        "Attitude regression is a sensitivity analysis, not causal proof: when finger motion and Watch rotation are tightly collinear, regression can remove either mechanism. The split-half test asks whether each finger's residual range-bin pattern reproduces better than the other fingers' patterns.",
        "",
    ])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis/results/per_finger_feasibility.csv"))
    parser.add_argument("--plot", type=Path, default=Path("analysis/results/per_finger_feasibility.png"))
    parser.add_argument("--phase-plot", type=Path, default=Path("analysis/results/per_finger_phase.png"))
    parser.add_argument("--report", type=Path, default=Path("analysis/results/per_finger_feasibility.md"))
    parser.add_argument("--profiles-dir", type=Path, default=Path("analysis/results/per_finger_profiles"))
    parser.add_argument(
        "--validate-clock",
        action="store_true",
        help="Validate one or more captured blocks without requiring the complete session",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata_paths = discover_metadata(args.directory)
    captures: dict[str, Capture] = {}
    for path in metadata_paths:
        metadata = json.loads(path.read_text(encoding="utf-8"))
        condition = metadata.get("per_finger_condition")
        if condition in captures:
            raise SystemExit(f"More than one capture found for {condition}; isolate one session in its own directory")
        captures[condition] = process_capture(path, args.profiles_dir)
    if args.validate_clock:
        if not captures:
            raise SystemExit("No per-finger captures found")
        valid = True
        for condition, capture in captures.items():
            block_valid = capture.frame_clock_valid and capture.median_direct_snr_db >= 10
            valid &= block_valid
            print(
                f"{condition}: {capture.frame_rate:.3f} Hz, "
                f"direct SNR {capture.median_direct_snr_db:.2f} dB, "
                f"peak drift {capture.direct_peak_drift_bins:+.2f} bins, "
                f"{'PASS' if block_valid else 'FAIL'}"
            )
        print("Clock validation: " + ("PASS" if valid else "FAIL"))
        return
    missing = [condition for condition in CONDITIONS if condition not in captures]
    if missing:
        raise SystemExit("Missing blocks: " + ", ".join(missing))
    frame, details, scores = evaluate(captures)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    plot_report(captures, frame, details, scores, args.plot)
    plot_phase(captures, args.phase_plot)
    write_report(frame, details, args.report)
    print(frame.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nVerdict: {details['verdict']}")
    print(f"Split-half finger matches: {details['split_half_correct']}/6")
    for path in (args.output, args.plot, args.phase_plot, args.report, args.profiles_dir):
        print(f"Saved: {path}")


if __name__ == "__main__":
    main()
