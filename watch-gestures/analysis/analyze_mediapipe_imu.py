#!/usr/bin/env python3
"""Evaluate MediaPipe-labeled Watch IMU trials without using camera data as predictors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt, welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut

try:
    from analyze_watch_gestures import LABELS, load_csv, trial_features
except ModuleNotFoundError:
    from analysis.analyze_watch_gestures import LABELS, load_csv, trial_features


CORE_FEATURES = [
    "dgrav_x", "dgrav_y", "dgrav_z", "dgrav_mag",
    "rrx_peak", "rrx_rms", "rry_peak", "rry_rms", "rrz_peak", "rrz_rms",
    "uax_peak", "uay_peak", "uaz_peak",
]
ORIENTATION_FEATURES = [
    "grav0_x", "grav0_y", "grav0_z",
    "grav_std_x", "grav_std_y", "grav_std_z",
    "rr_mag_peak", "rr_mag_rms", "ua_mag_peak", "ua_mag_rms",
]
MMG_FEATURES_5_45 = [
    "mmg_5_45_relax_rms", "mmg_5_45_pose_rms", "mmg_5_45_pose_rms_x",
    "mmg_5_45_pose_rms_y", "mmg_5_45_pose_rms_z", "mmg_5_45_pose_mpf",
    "mmg_5_45_log_rms_ratio", "mmg_5_45_mpf_delta",
]
MMG_FEATURES_5_100 = [
    "mmg_5_100_relax_rms", "mmg_5_100_pose_rms", "mmg_5_100_pose_rms_x",
    "mmg_5_100_pose_rms_y", "mmg_5_100_pose_rms_z", "mmg_5_100_pose_mpf",
    "mmg_5_100_log_rms_ratio", "mmg_5_100_mpf_delta",
]


def orientation_context(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for trial_id, trial in frame.groupby("trial", sort=True):
        trial = trial.sort_values("t")
        edge = max(1, int(np.ceil(len(trial) * 0.10)))
        gravity = trial[["gravx", "gravy", "gravz"]].to_numpy(dtype=float)
        rotation = trial[["rrx", "rry", "rrz"]].to_numpy(dtype=float)
        acceleration = trial[["uax", "uay", "uaz"]].to_numpy(dtype=float)
        grav0 = gravity[:edge].mean(axis=0)
        grav_std = gravity.std(axis=0)
        rr_mag = np.linalg.norm(rotation, axis=1)
        ua_mag = np.linalg.norm(acceleration, axis=1)
        rows.append({
            "trial": int(trial_id),
            "grav0_x": grav0[0],
            "grav0_y": grav0[1],
            "grav0_z": grav0[2],
            "grav_std_x": grav_std[0],
            "grav_std_y": grav_std[1],
            "grav_std_z": grav_std[2],
            "rr_mag_peak": float(np.max(rr_mag)),
            "rr_mag_rms": float(np.sqrt(np.mean(rr_mag * rr_mag))),
            "ua_mag_peak": float(np.max(ua_mag)),
            "ua_mag_rms": float(np.sqrt(np.mean(ua_mag * ua_mag))),
        })
    return pd.DataFrame(rows)


def uniform_raw_acceleration(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
    frame = frame.sort_values("cm_timestamp")
    timestamps = frame.cm_timestamp.to_numpy(dtype=float)
    values = frame[["x", "y", "z"]].to_numpy(dtype=float)
    sample_rate = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    uniform_timestamps = timestamps[0] + np.arange(len(timestamps)) / sample_rate
    uniform_values = np.column_stack([
        np.interp(uniform_timestamps, timestamps, values[:, axis]) for axis in range(3)
    ])
    source_t = frame.t.to_numpy(dtype=float)
    uniform_t = np.interp(uniform_timestamps, timestamps, source_t)
    return uniform_t, uniform_values, sample_rate


def band_statistics(values: np.ndarray, sample_rate: float, low: float, high: float) -> tuple[np.ndarray, float, float]:
    high = min(high, sample_rate * 0.45)
    if len(values) < 50 or low >= high:
        return np.full(3, np.nan), float("nan"), float("nan")
    sos = butter(4, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    filtered = sosfiltfilt(sos, values, axis=0)
    axis_rms = np.sqrt(np.mean(filtered * filtered, axis=0))
    total_rms = float(np.sqrt(np.mean(np.sum(filtered * filtered, axis=1))))
    frequencies, power = welch(
        filtered,
        fs=sample_rate,
        axis=0,
        nperseg=min(len(filtered), max(64, int(round(sample_rate * 0.5)))),
    )
    power = power.sum(axis=1)
    selected = (frequencies >= low) & (frequencies <= high)
    denominator = float(power[selected].sum())
    mpf = float(np.sum(frequencies[selected] * power[selected]) / denominator) if denominator else np.nan
    return axis_rms, total_rms, mpf


def mmg_features(events: pd.DataFrame, quality: pd.DataFrame) -> pd.DataFrame:
    required = {"trial", "t", "cm_timestamp", "x", "y", "z"}
    missing = sorted(required - set(events.columns))
    if missing:
        raise SystemExit(f"MMG CSV is missing: {', '.join(missing)}")
    quality_by_trial = quality.set_index("trial")
    rows = []
    for trial_id, trial in events.groupby("trial", sort=True):
        if trial_id not in quality_by_trial.index or len(trial) < 300:
            continue
        timing = quality_by_trial.loc[trial_id]
        times, values, sample_rate = uniform_raw_acceleration(trial)
        windows = {
            "relax": values[
                (times >= timing.relax_start_t_s) & (times <= timing.relax_end_t_s)
            ],
            "pose": values[
                (times >= timing.pose_start_t_s) & (times <= timing.pose_end_t_s)
            ],
        }
        row = {"trial": int(trial_id), "raw_sample_rate_hz": sample_rate}
        for band_name, high in (("5_45", 45.0), ("5_100", 100.0)):
            stats = {
                phase: band_statistics(window, sample_rate, 5.0, high)
                for phase, window in windows.items()
            }
            for phase in ("relax", "pose"):
                axes, rms, mpf = stats[phase]
                row[f"mmg_{band_name}_{phase}_rms"] = rms
                row[f"mmg_{band_name}_{phase}_mpf"] = mpf
                for axis, value in zip("xyz", axes):
                    row[f"mmg_{band_name}_{phase}_rms_{axis}"] = value
            row[f"mmg_{band_name}_log_rms_ratio"] = float(
                np.log((stats["pose"][1] + 1e-9) / (stats["relax"][1] + 1e-9))
            )
            row[f"mmg_{band_name}_mpf_delta"] = stats["pose"][2] - stats["relax"][2]
        _, row["motion_relax_rms_0p5_4"], _ = band_statistics(
            windows["relax"], sample_rate, 0.5, 4.0
        )
        _, row["motion_pose_rms_0p5_4"], _ = band_statistics(
            windows["pose"], sample_rate, 0.5, 4.0
        )
        rows.append(row)
    return pd.DataFrame(rows)


def predictions(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    output = np.empty(len(labels), dtype=object)
    importances = np.zeros(features.shape[1], dtype=float)
    splitter = LeaveOneGroupOut()
    splits = list(splitter.split(features, labels, groups))
    if len(splits) < 2:
        raise SystemExit("At least two complete protocol rounds are required for evaluation")
    for train, test in splits:
        model = RandomForestClassifier(
            n_estimators=400,
            random_state=seed,
            class_weight="balanced",
            n_jobs=-1,
            min_samples_leaf=2,
        )
        model.fit(features.iloc[train], labels[train])
        output[test] = model.predict(features.iloc[test])
        importances += model.feature_importances_
    return output.astype(str), importances / len(splits)


def metrics(labels: np.ndarray, predicted: np.ndarray) -> dict:
    present = [label for label in LABELS if label in set(labels)]
    f1_values = f1_score(labels, predicted, labels=present, average=None, zero_division=0)
    f1 = {label: float(value) for label, value in zip(present, f1_values)}
    finger_count = sum(f1.get(label, 0.0) >= 0.90 for label in LABELS if label != "baseline")
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(np.mean(f1_values)),
        "per_label_f1": f1,
        "fingers_f1_ge_0_90": int(finger_count),
        "labels": present,
        "confusion_matrix": confusion_matrix(labels, predicted, labels=present).tolist(),
    }


def shuffled_null(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray,
    repeats: int,
    seed: int,
) -> list[float]:
    rng = np.random.default_rng(seed)
    scores = []
    for repeat in range(repeats):
        shuffled = labels.copy()
        for group in np.unique(groups):
            selected = np.flatnonzero(groups == group)
            shuffled[selected] = rng.permutation(shuffled[selected])
        predicted, _ = predictions(features, shuffled, groups, seed + repeat + 1)
        scores.append(float(accuracy_score(shuffled, predicted)))
    return scores


def orientation_diagnostics(quality: pd.DataFrame, correct: np.ndarray) -> dict:
    result = {
        "palm_normal_change_median_deg": float(quality.palm_normal_change_deg.median()),
        "palm_normal_change_p95_deg": float(quality.palm_normal_change_deg.quantile(0.95)),
        "hand_direction_change_median_deg": float(quality.hand_direction_change_deg.median()),
        "wrist_displacement_median_normalized": float(quality.wrist_displacement_normalized.median()),
    }
    stable = (
        (quality.palm_normal_change_deg <= 15.0)
        & (quality.hand_direction_change_deg <= 15.0)
        & (quality.wrist_displacement_normalized <= 0.35)
    ).fillna(False).to_numpy()
    result["camera_stable_trials"] = int(stable.sum())
    result["camera_unstable_trials"] = int((~stable).sum())
    result["camera_stable_accuracy"] = float(correct[stable].mean()) if stable.any() else None
    result["camera_unstable_accuracy"] = float(correct[~stable].mean()) if (~stable).any() else None
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Segmented device-motion CSV")
    parser.add_argument("--quality", type=Path, required=True, help="MediaPipe trial-quality CSV")
    parser.add_argument("--mmg-csv", type=Path, help="Optional segmented 800 Hz raw-accelerometer CSV")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-invalid", action="store_true")
    parser.add_argument("--null-repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_csv(args.csv)
    quality = pd.read_csv(args.quality)
    required = {
        "trial", "protocol_round", "label", "valid", "palm_normal_change_deg",
        "hand_direction_change_deg", "wrist_displacement_normalized",
    }
    missing = sorted(required - set(quality.columns))
    if missing:
        raise SystemExit(f"Quality CSV is missing: {', '.join(missing)}")
    if not args.include_invalid:
        valid_mask = quality.valid.astype(str).str.lower().isin({"true", "1", "yes"})
        valid_trials = quality.loc[valid_mask, "trial"]
        quality = quality[quality.trial.isin(valid_trials)].copy()
        frame = frame[frame.trial.isin(valid_trials)].copy()
    if frame.empty:
        raise SystemExit("No valid trials remain")

    core = trial_features(frame)
    feature_frame = core.features.copy()
    feature_frame.insert(0, "trial", core.groups)
    feature_frame = feature_frame.merge(orientation_context(frame), on="trial", validate="one_to_one")
    quality = quality.set_index("trial").loc[core.groups].reset_index()
    groups = quality.protocol_round.to_numpy(dtype=int)
    labels = core.labels
    if not np.array_equal(labels, quality.label.astype(str).to_numpy()):
        raise SystemExit("Device-motion and MediaPipe quality labels do not match")

    views = {
        "contract": CORE_FEATURES,
        "orientation_aware": CORE_FEATURES + ORIENTATION_FEATURES,
    }
    mmg_diagnostics = None
    if args.mmg_csv:
        timing_columns = {
            "relax_start_t_s", "relax_end_t_s", "pose_start_t_s", "pose_end_t_s"
        }
        missing_timing = sorted(timing_columns - set(quality.columns))
        if missing_timing:
            raise SystemExit(f"Quality CSV is missing MMG timing: {', '.join(missing_timing)}")
        mmg = mmg_features(pd.read_csv(args.mmg_csv), quality)
        feature_frame = feature_frame.merge(mmg, on="trial", validate="one_to_one")
        if len(feature_frame) != len(labels):
            raise SystemExit("One or more valid trials have no usable raw-accelerometer MMG window")
        retained = (
            feature_frame.mmg_5_45_pose_rms
            / feature_frame.mmg_5_100_pose_rms.replace(0.0, np.nan)
        )
        mmg_diagnostics = {
            "median_raw_sample_rate_hz": float(feature_frame.raw_sample_rate_hz.median()),
            "median_pose_rms_5_45_fraction_of_5_100": float(retained.median()),
            "median_relax_motion_rms_0p5_4_g": float(
                feature_frame.motion_relax_rms_0p5_4.median()
            ),
            "median_pose_motion_rms_0p5_4_g": float(
                feature_frame.motion_pose_rms_0p5_4.median()
            ),
        }
        views["orientation_mmg_5_45"] = (
            CORE_FEATURES + ORIENTATION_FEATURES + MMG_FEATURES_5_45
        )
        views["orientation_mmg_5_100"] = (
            CORE_FEATURES + ORIENTATION_FEATURES + MMG_FEATURES_5_100
        )
    primary_view = list(views)[-1]
    report = {
        "schema": "mediapipe-imu-analysis-v1",
        "trials": len(labels),
        "rounds": int(len(np.unique(groups))),
        "camera_features_used_by_classifier": False,
        "mmg_features_used": bool(args.mmg_csv),
        "mmg_diagnostics": mmg_diagnostics,
        "primary_view": primary_view,
        "views": {},
    }
    prediction_table = quality[["trial", "protocol_trial", "protocol_round", "label"]].copy()

    for name, columns in views.items():
        predicted, importance = predictions(feature_frame[columns], labels, groups, args.seed)
        result = metrics(labels, predicted)
        ranked = sorted(zip(columns, importance), key=lambda item: item[1], reverse=True)
        result["top_feature_importances"] = [
            {"feature": feature, "importance": float(value)} for feature, value in ranked[:10]
        ]
        if name == primary_view:
            null_scores = shuffled_null(
                feature_frame[columns], labels, groups, args.null_repeats, args.seed + 1000
            )
            observed = result["accuracy"]
            result["shuffled_null"] = {
                "repeats": args.null_repeats,
                "mean_accuracy": float(np.mean(null_scores)),
                "p95_accuracy": float(np.quantile(null_scores, 0.95)),
                "maximum_accuracy": float(np.max(null_scores)),
                "empirical_p": float((1 + sum(score >= observed for score in null_scores)) / (1 + len(null_scores))),
            }
            result["camera_orientation_diagnostics"] = orientation_diagnostics(
                quality, labels == predicted
            )
        report["views"][name] = result
        prediction_table[f"predicted_{name}"] = predicted
        prediction_table[f"correct_{name}"] = labels == predicted

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output_dir / "imu_mediapipe_report.json"
    predictions_path = args.output_dir / "imu_mediapipe_predictions.csv"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    prediction_table.to_csv(predictions_path, index=False)

    print(f"Trials/rounds: {report['trials']}/{report['rounds']}")
    for name, result in report["views"].items():
        print(
            f"{name}: accuracy {result['accuracy']:.3f}, macro F1 {result['macro_f1']:.3f}, "
            f"fingers >=0.90 {result['fingers_f1_ge_0_90']}/5"
        )
        print("  " + ", ".join(f"{label} {score:.3f}" for label, score in result["per_label_f1"].items()))
    null = report["views"][primary_view]["shuffled_null"]
    print(
        f"Within-round shuffled null: mean {null['mean_accuracy']:.3f}, "
        f"p95 {null['p95_accuracy']:.3f}, p={null['empirical_p']:.3f}"
    )
    if mmg_diagnostics:
        print(
            f"Raw acceleration: {mmg_diagnostics['median_raw_sample_rate_hz']:.1f} Hz; "
            "median held-pose 5-45/5-100 RMS "
            f"{mmg_diagnostics['median_pose_rms_5_45_fraction_of_5_100']:.3f}"
        )
    print("Camera pose is used for labels and diagnostics only, never as a classifier input.")
    print(f"Saved: {report_path}")
    print(f"Saved: {predictions_path}")


if __name__ == "__main__":
    main()
