#!/usr/bin/env python3
"""Compare Watch .measurement and .default playback using fixed 10 cm recordings.

The external iPhone recording measures relative airborne level in dBFS. It is not
an absolute dBA measurement because the iPhone microphone is not calibrated here.
Optional Watch metadata adds the simultaneous Watch-microphone loopback result.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage, signal
from scipy.io import wavfile


EPSILON = 1e-18


@dataclass
class CaptureMetrics:
    source: str
    mode: str
    file: str
    sample_rate_hz: int
    duration_s: float
    active_start_s: float
    active_end_s: float
    active_duration_s: float
    band_rms_dbfs: float
    quiet_band_rms_dbfs: float
    band_snr_db: float
    broadband_rms_dbfs: float
    peak_dbfs: float
    clipping_fraction: float
    band_18_19_dbfs: float
    band_19_20_dbfs: float
    band_20_21_dbfs: float


@dataclass
class CaptureAnalysis:
    metrics: CaptureMetrics
    times: np.ndarray
    band_envelope_dbfs: np.ndarray
    frequencies: np.ndarray
    spectrum_dbfs_hz: np.ndarray


def read_mono(path: Path) -> tuple[int, np.ndarray]:
    sample_rate, samples = wavfile.read(path)
    original_dtype = samples.dtype
    samples = np.asarray(samples)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    if np.issubdtype(original_dtype, np.integer):
        scale = max(abs(np.iinfo(original_dtype).min), np.iinfo(original_dtype).max)
        samples = samples.astype(np.float64) / scale
    else:
        samples = samples.astype(np.float64)
    samples = np.nan_to_num(samples)
    return int(sample_rate), samples


def frame_rms(samples: np.ndarray, frame_length: int) -> np.ndarray:
    frame_count = len(samples) // frame_length
    if frame_count < 1:
        raise ValueError("Recording is too short")
    frames = samples[: frame_count * frame_length].reshape(frame_count, frame_length)
    return np.sqrt(np.mean(np.square(frames), axis=1) + EPSILON)


def largest_active_region(envelope_db: np.ndarray, frame_seconds: float) -> tuple[int, int, np.ndarray]:
    low = float(np.percentile(envelope_db, 15))
    high = float(np.percentile(envelope_db, 90))
    contrast = high - low
    if contrast < 4.0:
        raise ValueError(
            f"Could not isolate the chirp: band envelope contrast is only {contrast:.1f} dB"
        )
    threshold = low + max(4.0, 0.45 * contrast)
    active = envelope_db >= threshold
    active = ndimage.binary_closing(active, iterations=max(1, round(0.4 / frame_seconds)))
    labels, count = ndimage.label(active)
    if count == 0:
        raise ValueError("Could not find an active chirp region")
    regions = ndimage.find_objects(labels)
    start, end = max(
        ((region[0].start, region[0].stop) for region in regions if region is not None),
        key=lambda bounds: bounds[1] - bounds[0],
    )
    if (end - start) * frame_seconds < 2.0:
        raise ValueError("The detected chirp region is shorter than 2 seconds")
    return start, end, active


def spectral_band_db(
    frequencies: np.ndarray,
    spectrum: np.ndarray,
    low_hz: float,
    high_hz: float,
) -> float:
    selected = (frequencies >= low_hz) & (frequencies < high_hz)
    if not np.any(selected):
        return float("nan")
    bin_width = frequencies[1] - frequencies[0]
    return float(10 * np.log10(np.sum(spectrum[selected]) * bin_width + EPSILON))


def analyze_capture(
    path: Path,
    source: str,
    mode: str,
    continuous: bool = False,
) -> CaptureAnalysis:
    sample_rate, samples = read_mono(path)
    if sample_rate < 44_000:
        raise ValueError(f"{path.name}: {sample_rate} Hz cannot represent the 18-21 kHz test band")

    nyquist = sample_rate / 2
    sos = signal.butter(8, [18_000 / nyquist, 21_000 / nyquist], btype="bandpass", output="sos")
    bandpassed = signal.sosfiltfilt(sos, samples)
    frame_length = max(1, round(sample_rate * 0.10))
    frame_seconds = frame_length / sample_rate
    band_rms = frame_rms(bandpassed, frame_length)
    broadband_rms = frame_rms(samples, frame_length)
    band_envelope_db = 20 * np.log10(band_rms + EPSILON)
    times = (np.arange(len(band_rms)) + 0.5) * frame_seconds
    if continuous:
        edge_frames = max(1, round(0.5 / frame_seconds))
        start_frame = edge_frames
        end_frame = len(band_envelope_db) - edge_frames
        if end_frame <= start_frame:
            raise ValueError(f"{path.name}: continuous capture is too short")
        active_mask = np.zeros_like(band_envelope_db, dtype=bool)
        active_mask[start_frame:end_frame] = True
    else:
        start_frame, end_frame, active_mask = largest_active_region(
            band_envelope_db,
            frame_seconds,
        )

    active_band_db = float(np.median(band_envelope_db[start_frame:end_frame]))
    if continuous:
        quiet_band_db = float("nan")
    else:
        quiet_mask = ~active_mask
        if np.count_nonzero(quiet_mask) < 3:
            quiet_mask = band_envelope_db <= np.percentile(band_envelope_db, 20)
        quiet_band_db = float(np.median(band_envelope_db[quiet_mask]))
    active_broadband_db = float(
        np.median(20 * np.log10(broadband_rms[start_frame:end_frame] + EPSILON))
    )

    start_sample = start_frame * frame_length
    end_sample = min(len(samples), end_frame * frame_length)
    active_samples = samples[start_sample:end_sample]
    nperseg = min(16_384, len(active_samples))
    frequencies, spectrum = signal.welch(
        active_samples,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
    )
    spectrum_db = 10 * np.log10(spectrum + EPSILON)
    metrics = CaptureMetrics(
        source=source,
        mode=mode,
        file=str(path),
        sample_rate_hz=sample_rate,
        duration_s=len(samples) / sample_rate,
        active_start_s=start_sample / sample_rate,
        active_end_s=end_sample / sample_rate,
        active_duration_s=(end_sample - start_sample) / sample_rate,
        band_rms_dbfs=active_band_db,
        quiet_band_rms_dbfs=quiet_band_db,
        band_snr_db=active_band_db - quiet_band_db,
        broadband_rms_dbfs=active_broadband_db,
        peak_dbfs=float(20 * np.log10(np.max(np.abs(active_samples)) + EPSILON)),
        clipping_fraction=float(np.mean(np.abs(active_samples) >= 0.999)),
        band_18_19_dbfs=spectral_band_db(frequencies, spectrum, 18_000, 19_000),
        band_19_20_dbfs=spectral_band_db(frequencies, spectrum, 19_000, 20_000),
        band_20_21_dbfs=spectral_band_db(frequencies, spectrum, 20_000, 21_000),
    )
    return CaptureAnalysis(metrics, times, band_envelope_db, frequencies, spectrum_db)


def watch_input_path(metadata_path: Path) -> Path:
    suffix = "_metadata.json"
    if metadata_path.name.endswith(suffix):
        return metadata_path.with_name(metadata_path.name.removesuffix(suffix) + "_input.wav")
    marker = "_metadata_"
    if marker in metadata_path.name:
        stem, transfer_stamp = metadata_path.name.split(marker, maxsplit=1)
        transfer_stamp = Path(transfer_stamp).stem
        return metadata_path.with_name(f"{stem}_input_{transfer_stamp}.wav")
    raise ValueError(f"Expected a *_metadata*.json file, got {metadata_path.name}")


def validate_watch_metadata(path: Path, expected_mode: str) -> Path:
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if metadata.get("stage") != "output_level":
        raise ValueError(f"{path.name} is not an Output A/B capture")
    requested = metadata.get("requested_session_mode")
    granted = str(metadata.get("session_mode", "")).lower()
    if requested != expected_mode or expected_mode not in granted:
        raise ValueError(
            f"{path.name}: requested={requested!r}, granted={metadata.get('session_mode')!r}; "
            f"expected {expected_mode!r}"
        )
    return watch_input_path(path)


def plot_results(analyses: list[CaptureAnalysis], output: Path) -> None:
    colors = {"measurement": "#2676d9", "default": "#d85535"}
    sources = list(dict.fromkeys(item.metrics.source for item in analyses))
    figure, axes = plt.subplots(len(sources), 2, figsize=(12, 4 * len(sources)), squeeze=False)
    for row, source in enumerate(sources):
        source_items = [item for item in analyses if item.metrics.source == source]
        for item in source_items:
            color = colors[item.metrics.mode]
            axes[row, 0].plot(
                item.times,
                item.band_envelope_dbfs,
                label=item.metrics.mode,
                color=color,
            )
            axes[row, 0].axvspan(
                item.metrics.active_start_s,
                item.metrics.active_end_s,
                color=color,
                alpha=0.08,
            )
            selected = (item.frequencies >= 15_000) & (item.frequencies <= 23_500)
            axes[row, 1].plot(
                item.frequencies[selected] / 1_000,
                item.spectrum_dbfs_hz[selected],
                label=item.metrics.mode,
                color=color,
            )
        axes[row, 0].set(title=f"{source}: 18-21 kHz level", xlabel="Time (s)", ylabel="dBFS")
        axes[row, 1].set(title=f"{source}: active spectrum", xlabel="Frequency (kHz)", ylabel="dBFS/Hz")
        axes[row, 1].axvspan(18, 21, color="#888888", alpha=0.10)
        for axis in axes[row]:
            axis.grid(alpha=0.2)
            axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurement-external", type=Path, required=True)
    parser.add_argument("--default-external", type=Path, required=True)
    parser.add_argument("--measurement-metadata", type=Path)
    parser.add_argument("--default-metadata", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("analysis/results/audio_session_mode_ab"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if bool(args.measurement_metadata) != bool(args.default_metadata):
        raise SystemExit("Provide both Watch metadata files or neither")

    analyses = [
        analyze_capture(args.measurement_external, "iPhone 10 cm", "measurement"),
        analyze_capture(args.default_external, "iPhone 10 cm", "default"),
    ]
    if args.measurement_metadata:
        measurement_input = validate_watch_metadata(args.measurement_metadata, "measurement")
        default_input = validate_watch_metadata(args.default_metadata, "default")
        analyses.extend([
            analyze_capture(
                measurement_input,
                "Watch loopback",
                "measurement",
                continuous=True,
            ),
            analyze_capture(
                default_input,
                "Watch loopback",
                "default",
                continuous=True,
            ),
        ])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame([asdict(item.metrics) for item in analyses])
    metrics.to_csv(args.output_dir / "metrics.csv", index=False)
    plot_results(analyses, args.output_dir / "mode_comparison.png")

    external = metrics[metrics.source == "iPhone 10 cm"].set_index("mode")
    airborne_delta = float(
        external.loc["default", "band_rms_dbfs"]
        - external.loc["measurement", "band_rms_dbfs"]
    )
    report = [
        "# Watch audio-session output A/B",
        "",
        f"- Airborne 18-21 kHz change, default - measurement: **{airborne_delta:+.2f} dB**",
        f"- Measurement external SNR: **{external.loc['measurement', 'band_snr_db']:.1f} dB**",
        f"- Default external SNR: **{external.loc['default', 'band_snr_db']:.1f} dB**",
    ]
    if "Watch loopback" in set(metrics.source):
        loopback = metrics[metrics.source == "Watch loopback"].set_index("mode")
        loopback_delta = float(
            loopback.loc["default", "band_rms_dbfs"]
            - loopback.loc["measurement", "band_rms_dbfs"]
        )
        report.append(
            f"- Watch loopback change, default - measurement: **{loopback_delta:+.2f} dB**"
        )
        report.append(
            f"- Loopback gain beyond airborne gain: **{loopback_delta - airborne_delta:+.2f} dB** "
            "(mode-dependent receive/dynamics processing)"
        )
    subband_deltas = [
        float(external.loc["default", column] - external.loc["measurement", column])
        for column in ("band_18_19_dbfs", "band_19_20_dbfs", "band_20_21_dbfs")
    ]
    report.append(
        "- Airborne sub-band changes (18-19 / 19-20 / 20-21 kHz): "
        + " / ".join(f"**{value:+.2f} dB**" for value in subband_deltas)
    )
    if airborne_delta >= 6:
        verdict = "Default mode substantially increases airborne ultrasonic output."
    elif airborne_delta >= 2:
        verdict = "Default mode modestly increases airborne ultrasonic output."
    elif airborne_delta <= -2:
        verdict = "Measurement mode is unexpectedly louder; repeat once before changing the pipeline."
    else:
        verdict = "The session mode has little effect on airborne ultrasonic output."
    report.extend([
        "",
        f"**Relative verdict:** {verdict}",
        "",
        "**Absolute-level verdict:** not established. These are uncalibrated iPhone dBFS values, "
        "not dBA; comparison with WatchHand's 10 cm SPL figures requires a calibrated microphone "
        "or SPL meter with characterized response through 21 kHz.",
    ])
    (args.output_dir / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    display = metrics[[
        "source",
        "mode",
        "band_rms_dbfs",
        "quiet_band_rms_dbfs",
        "band_snr_db",
        "peak_dbfs",
        "clipping_fraction",
        "active_duration_s",
    ]]
    print(display.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print(f"\nAirborne default - measurement: {airborne_delta:+.2f} dB")
    print(verdict)
    print("Absolute dBA remains unknown without a calibrated 18-21 kHz measurement chain.")
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
