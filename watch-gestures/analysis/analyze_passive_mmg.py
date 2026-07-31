#!/usr/bin/env python3
"""Extract passive-MMG RMS/MPF features and regress graded grip force."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bandpass(values: np.ndarray, sample_rate: float, low: float, high: float) -> np.ndarray:
    high = min(high, sample_rate * 0.45)
    if low >= high:
        raise ValueError(f"Invalid band {low}-{high:.1f} Hz at {sample_rate:.1f} Hz")
    sos = butter(4, [low, high], btype="bandpass", fs=sample_rate, output="sos")
    return sosfiltfilt(sos, values, axis=0)


def rms_and_mpf(values: np.ndarray, sample_rate: float, low: float, high: float) -> tuple[float, float]:
    filtered = bandpass(values, sample_rate, low, high)
    rms = float(np.sqrt(np.mean(np.sum(filtered * filtered, axis=1))))
    frequencies, power = welch(
        filtered,
        fs=sample_rate,
        axis=0,
        nperseg=min(len(filtered), max(64, int(round(sample_rate * 2)))),
    )
    power_sum = np.sum(power, axis=1)
    selected = (frequencies >= low) & (frequencies <= min(high, sample_rate * 0.45))
    denominator = float(np.sum(power_sum[selected]))
    mpf = float(np.sum(frequencies[selected] * power_sum[selected]) / denominator) if denominator else np.nan
    return rms, mpf


def uniform_signal(frame: pd.DataFrame) -> tuple[np.ndarray, float]:
    frame = frame.sort_values("cm_timestamp")
    timestamps = frame["cm_timestamp"].to_numpy(dtype=float)
    values = frame[["x", "y", "z"]].to_numpy(dtype=float)
    sample_rate = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0])
    uniform_times = timestamps[0] + np.arange(len(timestamps)) / sample_rate
    uniform = np.column_stack(
        [np.interp(uniform_times, timestamps, values[:, axis]) for axis in range(3)]
    )
    return uniform, sample_rate


def rate_signals(values: np.ndarray, native_rate: float) -> list[tuple[str, np.ndarray, float]]:
    centered = values - np.mean(values, axis=0, keepdims=True)
    outputs = [("native", centered, native_rate)]
    for target in (200, 100):
        down = max(1, int(round(native_rate / target)))
        resampled = resample_poly(centered, 1, down, axis=0)
        outputs.append((str(target), resampled, native_rate / down))
    return outputs


def plan_lookup(path: Path | None) -> dict[int, dict]:
    if path is None:
        return {}
    frame = pd.read_csv(path)
    if "trial" not in frame or "target_percent" not in frame:
        raise SystemExit("Trial plan needs trial and target_percent columns")
    frame = frame[pd.to_numeric(frame["trial"], errors="coerce").notna()].copy()
    frame["trial"] = frame["trial"].astype(int)
    return {int(row.trial): row._asdict() for row in frame.itertuples(index=False)}


def extract_features(
    events: pd.DataFrame,
    manifest: list[dict],
    plan: dict[int, dict],
    trim_fraction: float,
    motion_threshold: float,
    excluded_trials: set[int],
    session_id: str | None,
    effort_overrides: dict[int, str],
    trial_min: int | None,
    trial_max: int | None,
) -> pd.DataFrame:
    rows: list[dict] = []
    entries = [
        entry
        for entry in manifest
        if entry.get("kind") == "passive_mmg"
        and (session_id is None or entry.get("session_id") == session_id)
        and (trial_min is None or int(entry["trial"]) >= trial_min)
        and (trial_max is None or int(entry["trial"]) <= trial_max)
    ]
    if not entries:
        raise SystemExit("No passive_mmg trials found in the manifest")

    for entry in entries:
        trial_id = int(entry["trial"])
        if trial_id in excluded_trials:
            print(f"Excluding trial {trial_id} by request")
            continue
        trial = events[
            (events["trial"] == trial_id) & (events["stream"] == "batched_accelerometer")
        ]
        if len(trial) < 500:
            print(f"Skipping trial {trial_id}: fewer than 500 accelerometer samples")
            continue
        values, native_rate = uniform_signal(trial)
        edge = int(round(len(values) * trim_fraction))
        values = values[edge : len(values) - edge] if edge else values
        if len(values) < 300:
            print(f"Skipping trial {trial_id}: stable window is too short")
            continue

        motion = bandpass(values, native_rate, 0.2, 5.0)
        motion_rms = float(np.sqrt(np.mean(np.sum(motion * motion, axis=1))))
        experiment = entry.get("experiment", {})
        planned = plan.get(trial_id, {})
        actual_force = pd.to_numeric(planned.get("actual_force_kg"), errors="coerce")
        target_percent = pd.to_numeric(
            planned.get("target_percent", experiment.get("target_force_percent_mvc")),
            errors="coerce",
        )
        effort_level = effort_overrides.get(
            trial_id,
            str(experiment.get("effort_level", "")).strip().lower(),
        )
        effort_ordinal = {"relaxed": 0, "regular": 1, "firm": 2}.get(effort_level, np.nan)
        accepted_text = str(planned.get("accepted", "")).strip().lower()
        manual_rejected = accepted_text in {"0", "false", "no", "reject", "rejected"}

        for rate_name, rate_values, sample_rate in rate_signals(values, native_rate):
            common_rms, common_mpf = rms_and_mpf(rate_values, sample_rate, 5.0, 45.0)
            available_high = min(100.0, sample_rate * 0.45)
            available_rms, available_mpf = rms_and_mpf(
                rate_values, sample_rate, 5.0, available_high
            )
            rows.append(
                {
                    "trial": trial_id,
                    "rate": rate_name,
                    "sample_rate_hz": sample_rate,
                    "target_percent_mvc": target_percent,
                    "actual_force_kg": actual_force,
                    "effort_level": effort_level or np.nan,
                    "effort_ordinal": effort_ordinal,
                    "strap_tension": planned.get("strap_tension", experiment.get("strap_tension", "unknown")),
                    "motion_rms_0p2_5_g": motion_rms,
                    "manual_rejected": manual_rejected,
                    "motion_rejected": motion_rms > motion_threshold,
                    "rejected": manual_rejected or motion_rms > motion_threshold,
                    "rms_5_45_g": common_rms,
                    "mpf_5_45_hz": common_mpf,
                    "available_high_hz": available_high,
                    "rms_available_g": available_rms,
                    "mpf_available_hz": available_mpf,
                }
            )
    return pd.DataFrame(rows)


def evaluate(frame: pd.DataFrame) -> None:
    if frame["actual_force_kg"].notna().sum() >= 5:
        force_column, unit = "actual_force_kg", "kg"
    elif frame["target_percent_mvc"].notna().sum() >= 5:
        force_column, unit = "target_percent_mvc", "% MVC target"
    else:
        force_column, unit = "effort_ordinal", "subjective level"
    print(f"Outcome: {force_column} ({unit})")
    print(f"Rejected native trials: {frame[(frame.rate == 'native') & frame.rejected].shape[0]}")

    for rate_name in ["native", "200", "100"]:
        rate = frame[(frame["rate"] == rate_name) & ~frame["rejected"]].dropna(
            subset=[force_column, "rms_available_g", "mpf_available_hz"]
        )
        print(f"\nRate {rate_name}: {len(rate)} accepted trials")
        if len(rate) < 5 or rate[force_column].nunique() < 2:
            print("  Not enough force-labelled trials for regression")
            continue
        y = rate[force_column].to_numpy(dtype=float)
        for feature in ["rms_available_g", "mpf_available_hz", "rms_5_45_g", "mpf_5_45_hz"]:
            values = rate[feature].to_numpy(dtype=float)
            pearson = pearsonr(values, y).statistic
            spearman = spearmanr(values, y).statistic
            print(f"  {feature:18s} Pearson {pearson:+.3f} | Spearman {spearman:+.3f}")

        features = rate[["rms_available_g", "mpf_available_hz"]]
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        predictions = cross_val_predict(model, features, y, cv=LeaveOneOut())
        print(f"  Ridge LOTO R^2: {r2_score(y, predictions):+.3f}")
        print(f"  Ridge LOTO MAE: {mean_absolute_error(y, predictions):.3f} {unit}")
        print(f"  Predicted-rank Spearman: {spearmanr(predictions, y).statistic:+.3f}")

        if force_column == "effort_ordinal" and rate["effort_level"].nunique() >= 2:
            classes = rate["effort_level"].astype(str).to_numpy()
            classifier = RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
            )
            class_predictions = cross_val_predict(
                classifier,
                rate[["rms_available_g", "mpf_available_hz"]],
                classes,
                cv=LeaveOneOut(),
            )
            labels = [name for name in ["relaxed", "regular", "firm"] if name in set(classes)]
            print(f"  Three-class LOTO accuracy: {accuracy_score(classes, class_predictions):.3f}")
            print(f"  Macro F1: {f1_score(classes, class_predictions, labels=labels, average='macro'):.3f}")
            print(f"  Confusion rows=true, columns=predicted ({', '.join(labels)}):")
            print(confusion_matrix(classes, class_predictions, labels=labels))

    native = frame[(frame.rate == "native") & ~frame.rejected].set_index("trial")
    print("\nDownsampling delta in common 5-45 Hz band")
    for rate_name in ["200", "100"]:
        other = frame[(frame.rate == rate_name) & ~frame.rejected].set_index("trial")
        joined = native.join(other, lsuffix="_native", rsuffix="_other", how="inner")
        if joined.empty:
            continue
        rms_error = np.median(
            np.abs(joined["rms_5_45_g_other"] / joined["rms_5_45_g_native"] - 1)
        )
        mpf_error = np.median(
            np.abs(joined["mpf_5_45_hz_other"] - joined["mpf_5_45_hz_native"])
        )
        print(f"  {rate_name} Hz: median RMS error {100*rms_error:.2f}% | MPF error {mpf_error:.2f} Hz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensor-events", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path, default=Path("analysis/mmg_features.csv"))
    parser.add_argument("--trim-fraction", type=float, default=0.15)
    parser.add_argument("--motion-threshold-g", type=float, default=0.03)
    parser.add_argument("--exclude-trials", type=int, nargs="*", default=[])
    parser.add_argument("--session-id")
    parser.add_argument("--trial-min", type=int)
    parser.add_argument("--trial-max", type=int)
    parser.add_argument(
        "--effort-override",
        action="append",
        default=[],
        metavar="TRIAL=LEVEL",
        help="Correct a subjective label without modifying the raw manifest",
    )
    parser.add_argument("--mvc-start-kg", type=float)
    parser.add_argument("--mvc-end-kg", type=float)
    return parser.parse_args()


def parse_effort_overrides(values: list[str]) -> dict[int, str]:
    valid_levels = {"relaxed", "regular", "firm"}
    overrides: dict[int, str] = {}
    for value in values:
        try:
            trial_text, level = value.split("=", 1)
            trial = int(trial_text)
        except ValueError as error:
            raise SystemExit(f"Invalid --effort-override {value!r}; use TRIAL=LEVEL") from error
        level = level.strip().lower()
        if level not in valid_levels:
            raise SystemExit(f"Invalid effort level {level!r}; choose relaxed, regular, or firm")
        overrides[trial] = level
    return overrides


def main() -> None:
    args = parse_args()
    if not 0 <= args.trim_fraction < 0.45:
        raise SystemExit("--trim-fraction must be between 0 and 0.45")
    if args.mvc_start_kg and args.mvc_end_kg:
        drop = 1 - args.mvc_end_kg / args.mvc_start_kg
        print(f"MVC change: {-100*drop:+.1f}%")
        if drop > 0.15:
            print("SESSION REJECT: MVC dropped more than 15%")

    events = pd.read_csv(args.sensor_events)
    features = extract_features(
        events,
        load_jsonl(args.manifest),
        plan_lookup(args.plan),
        args.trim_fraction,
        args.motion_threshold_g,
        set(args.exclude_trials),
        args.session_id,
        parse_effort_overrides(args.effort_override),
        args.trial_min,
        args.trial_max,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    evaluate(features)
    print(f"\nSaved feature table: {args.output}")


if __name__ == "__main__":
    main()
