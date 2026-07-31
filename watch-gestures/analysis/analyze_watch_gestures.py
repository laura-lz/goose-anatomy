#!/usr/bin/env python3
"""Analyze watch finger-motion CSVs with leave-one-trial-out CV."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut


SCHEMA = ["trial", "label", "t", "gravx", "gravy", "gravz", "rrx", "rry", "rrz", "uax", "uay", "uaz"]
LABELS = ["baseline", "thumb", "index", "middle", "ring", "pinky"]


@dataclass
class Dataset:
    features: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray


def load_csv(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [name for name in SCHEMA if name not in frame.columns]
    if missing:
        raise SystemExit(f"CSV is missing required columns: {', '.join(missing)}")
    return frame[SCHEMA].copy()


def exclude_sync_trials(frame: pd.DataFrame, manifest_path: Path) -> pd.DataFrame:
    sync_trials: set[int] = set()
    with manifest_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as error:
                raise SystemExit(f"Invalid JSON on {manifest_path}:{line_number}: {error}") from error
            if entry.get("kind") == "sync":
                sync_trials.add(int(entry["trial"]))

    if sync_trials:
        print(f"Excluding {len(sync_trials)} camera-sync trial(s): {sorted(sync_trials)}")
        frame = frame[~frame["trial"].isin(sync_trials)].copy()
    return frame


def trial_features(frame: pd.DataFrame) -> Dataset:
    rows: list[dict[str, float | int | str]] = []

    for trial_id, trial in frame.groupby("trial", sort=True):
        trial = trial.sort_values("t")
        n = len(trial)
        if n < 10:
            continue

        edge = max(1, int(np.ceil(n * 0.10)))
        first = trial.iloc[:edge]
        last = trial.iloc[-edge:]

        dgrav = last[["gravx", "gravy", "gravz"]].mean().to_numpy() - first[["gravx", "gravy", "gravz"]].mean().to_numpy()
        rr = trial[["rrx", "rry", "rrz"]]
        ua = trial[["uax", "uay", "uaz"]]

        row: dict[str, float | int | str] = {
            "trial": int(trial_id),
            "label": str(trial["label"].iloc[0]),
            "dgrav_x": dgrav[0],
            "dgrav_y": dgrav[1],
            "dgrav_z": dgrav[2],
            "dgrav_mag": float(np.linalg.norm(dgrav)),
        }

        for axis in "xyz":
            values = rr[f"rr{axis}"].to_numpy()
            row[f"rr{axis}_peak"] = float(np.max(np.abs(values)))
            row[f"rr{axis}_rms"] = float(np.sqrt(np.mean(values * values)))

        for axis in "xyz":
            row[f"ua{axis}_peak"] = float(np.max(np.abs(ua[f'ua{axis}'].to_numpy())))

        rows.append(row)

    if not rows:
        raise SystemExit("No usable trials found; each trial needs at least 10 samples.")

    feature_frame = pd.DataFrame(rows)
    y = feature_frame.pop("label").to_numpy()
    groups = feature_frame.pop("trial").to_numpy()
    return Dataset(feature_frame, y, groups)


def synthetic_csv(trials_per_label: int = 30, sample_rate: int = 200, duration_s: float = 0.75, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prototypes = {
        "baseline": np.array([0.000, 0.000, 0.000]),
        "thumb": np.array([0.026, -0.006, 0.002]),
        "index": np.array([0.006, 0.024, -0.004]),
        "middle": np.array([-0.018, 0.015, 0.004]),
        "ring": np.array([-0.024, -0.010, 0.003]),
        "pinky": np.array([0.012, -0.025, -0.004]),
    }
    transient_axes = {
        "baseline": np.array([0.02, 0.02, 0.02]),
        "thumb": np.array([0.55, 0.18, 0.16]),
        "index": np.array([0.16, 0.58, 0.18]),
        "middle": np.array([0.25, 0.38, 0.34]),
        "ring": np.array([0.36, 0.24, 0.50]),
        "pinky": np.array([0.48, 0.30, 0.22]),
    }

    rows = []
    trial_id = 1
    n = int(sample_rate * duration_s)
    t = np.arange(n) / sample_rate
    hold = 1.0 / (1.0 + np.exp(-(t - 0.18) / 0.025))
    pulse = np.exp(-0.5 * ((t - 0.16) / 0.035) ** 2)

    for label in LABELS:
        for _ in range(trials_per_label):
            dgrav = prototypes[label] + rng.normal(0, 0.003, size=3)
            base_grav = np.array([0.0, 0.0, -1.0]) + rng.normal(0, 0.002, size=3)
            sign = rng.choice([-1.0, 1.0], size=3)
            rr_amp = transient_axes[label] * sign + rng.normal(0, 0.025, size=3)
            ua_amp = 0.08 * sign + rng.normal(0, 0.01, size=3)

            for i, ti in enumerate(t):
                grav = base_grav + hold[i] * dgrav + rng.normal(0, 0.0015, size=3)
                rr = pulse[i] * rr_amp + rng.normal(0, 0.025, size=3)
                ua = pulse[i] * ua_amp + rng.normal(0, 0.006, size=3)
                rows.append([trial_id, label, ti, *grav, *rr, *ua])
            trial_id += 1

    return pd.DataFrame(rows, columns=SCHEMA)


def evaluate(dataset: Dataset, plot_path: Path | None = None) -> None:
    logo = LeaveOneGroupOut()
    y_true: list[str] = []
    y_pred: list[str] = []
    importances = np.zeros(dataset.features.shape[1])

    for train_idx, test_idx in logo.split(dataset.features, dataset.labels, dataset.groups):
        model = RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )
        model.fit(dataset.features.iloc[train_idx], dataset.labels[train_idx])
        pred = model.predict(dataset.features.iloc[test_idx])
        y_true.extend(dataset.labels[test_idx])
        y_pred.extend(pred)
        importances += model.feature_importances_

    importances /= logo.get_n_splits(groups=dataset.groups)
    labels = [label for label in LABELS if label in set(y_true)]

    print(f"Trials: {len(dataset.groups)}")
    print(f"Overall accuracy: {accuracy_score(y_true, y_pred):.3f}")
    print("\nPer-label F1:")
    f1s = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for label, score in zip(labels, f1s):
        print(f"  {label:8s} {score:.3f}")
    finger_scores = [
        score for label, score in zip(labels, f1s)
        if label != "baseline"
    ]
    separable_fingers = sum(score >= 0.90 for score in finger_scores)
    print(f"\nFingers with F1 >= 0.90: {separable_fingers}/{len(finger_scores)}")
    print(f"M1 within-user gate: {'PASS' if separable_fingers >= 4 else 'NOT YET'}")

    print("\nConfusion matrix:")
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    print(pd.DataFrame(matrix, index=labels, columns=labels).to_string())

    print("\nTop feature importances:")
    ranked = sorted(zip(dataset.features.columns, importances), key=lambda item: item[1], reverse=True)
    for name, value in ranked[:10]:
        print(f"  {name:12s} {value:.4f}")

    print("\nClassification report:")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    if plot_path:
        plot_dgrav(dataset, plot_path)


def plot_dgrav(dataset: Dataset, path: Path) -> None:
    frame = dataset.features.copy()
    frame["label"] = dataset.labels
    means = frame.groupby("label")[["dgrav_x", "dgrav_y", "dgrav_z"]].mean()

    width, height = 760, 560
    cx, cy = width / 2, height / 2
    max_abs = float(np.max(np.abs(means[["dgrav_x", "dgrav_y"]].to_numpy()))) or 1.0
    scale = min(width, height) * 0.38 / max_abs
    colors = {
        "baseline": "#555555",
        "thumb": "#d1495b",
        "index": "#0077b6",
        "middle": "#2a9d8f",
        "ring": "#f77f00",
        "pinky": "#7b2cbf",
    }

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="560" viewBox="0 0 760 560">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="30" y="38" font-family="Helvetica, Arial, sans-serif" font-size="22" fill="#222">Mean dgrav vectors by label</text>',
        f'<line x1="40" y1="{cy:.1f}" x2="720" y2="{cy:.1f}" stroke="#ddd"/>',
        f'<line x1="{cx:.1f}" y1="70" x2="{cx:.1f}" y2="520" stroke="#ddd"/>',
        '<text x="700" y="300" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#666">x</text>',
        '<text x="395" y="85" font-family="Helvetica, Arial, sans-serif" font-size="13" fill="#666">y</text>',
    ]

    for label, row in means.iterrows():
        x = cx + row.dgrav_x * scale
        y = cy - row.dgrav_y * scale
        color = colors.get(str(label), "#222222")
        z = float(row.dgrav_z)
        lines.extend(
            [
                f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{x:.1f}" y2="{y:.1f}" stroke="{color}" stroke-width="3"/>',
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{color}"/>',
                f'<text x="{x + 8:.1f}" y="{y - 8:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="14" fill="{color}">{label} z={z:+.4f}</text>',
            ]
        )

    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved dgrav plot: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--csv", type=Path, help="CSV exported from the watch app")
    source.add_argument("--synthetic", action="store_true", help="Run on fake separable IMU trials")
    parser.add_argument("--plot", type=Path, help="Optional SVG output path for mean dgrav vector plot")
    parser.add_argument("--manifest", type=Path, help="Optional timing JSONL; sync trials are excluded")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = synthetic_csv() if args.synthetic else load_csv(args.csv)
    if args.manifest:
        if args.synthetic:
            raise SystemExit("--manifest can only be used with --csv")
        frame = exclude_sync_trials(frame, args.manifest)
    evaluate(trial_features(frame), args.plot)


if __name__ == "__main__":
    main()
