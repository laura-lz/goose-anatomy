#!/usr/bin/env python3
"""Compare static-pose separability with transition information in the 100 Hz baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    return parser.parse_args()


def manifest_kinds(path: Path) -> dict[int, str]:
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            result[int(row["trial"])] = str(row.get("kind", "data"))
    return result


def trial_rows(frame: pd.DataFrame, kinds: dict[int, str]) -> pd.DataFrame:
    rows = []
    for trial_id, trial in frame.groupby("trial"):
        trial = trial.sort_values("t")
        trim = max(1, int(len(trial) * 0.15))
        center = trial.iloc[trim:-trim] if len(trial) > trim * 2 else trial
        gravity = center[["gravx", "gravy", "gravz"]].to_numpy(dtype=float)
        gyro = np.linalg.norm(center[["rrx", "rry", "rrz"]].to_numpy(dtype=float), axis=1)
        accel = np.linalg.norm(center[["uax", "uay", "uaz"]].to_numpy(dtype=float), axis=1)
        rows.append(
            {
                "trial": int(trial_id),
                "kind": kinds.get(int(trial_id), "data"),
                "label": str(trial["label"].iloc[0]),
                "gravx_mean": gravity[:, 0].mean(),
                "gravy_mean": gravity[:, 1].mean(),
                "gravz_mean": gravity[:, 2].mean(),
                "grav_std": np.linalg.norm(np.std(gravity, axis=0)),
                "gyro_rms": np.sqrt(np.mean(gyro * gyro)),
                "gyro_peak": np.max(gyro),
                "accel_rms": np.sqrt(np.mean(accel * accel)),
                "accel_peak": np.max(accel),
            }
        )
    return pd.DataFrame(rows)


def static_classification(rows: pd.DataFrame) -> None:
    static = rows[rows["kind"] == "static_pose"]
    labels = sorted(static["label"].unique())
    print("Static-pose observability")
    if len(static) < 4 or len(labels) < 2:
        print("  Need at least two labels and four static-pose trials.")
        return

    columns = ["gravx_mean", "gravy_mean", "gravz_mean", "grav_std", "gyro_rms", "accel_rms"]
    x = static[columns]
    y = static["label"].to_numpy()
    groups = static["trial"].to_numpy()
    predictions = []
    truths = []
    logo = LeaveOneGroupOut()
    for train, test in logo.split(x, y, groups):
        model = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1)
        model.fit(x.iloc[train], y[train])
        predictions.extend(model.predict(x.iloc[test]))
        truths.extend(y[test])
    print(f"  trials: {len(static)}")
    print(f"  accuracy: {accuracy_score(truths, predictions):.3f}")
    print(pd.DataFrame(confusion_matrix(truths, predictions, labels=labels), index=labels, columns=labels).to_string())


def transition_report(rows: pd.DataFrame) -> None:
    static = rows[rows["kind"] == "static_pose"]
    transitions = rows[rows["kind"] == "transition"]
    print("\nTransition information")
    if static.empty or transitions.empty:
        print("  Need both static_pose and transition trials.")
        return
    for feature in ("gyro_rms", "gyro_peak", "accel_rms", "accel_peak"):
        static_value = float(static[feature].median())
        transition_value = float(transitions[feature].median())
        ratio = transition_value / max(static_value, 1e-12)
        print(f"  {feature:11s}: static {static_value:.5f}, transition {transition_value:.5f}, ratio {ratio:.1f}x")


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.csv)
    rows = trial_rows(frame, manifest_kinds(args.manifest))
    static_classification(rows)
    transition_report(rows)


if __name__ == "__main__":
    main()
