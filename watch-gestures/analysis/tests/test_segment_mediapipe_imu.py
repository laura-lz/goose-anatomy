from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEGMENTER = ROOT / "analysis" / "segment_mediapipe_imu.py"
ANALYZER = ROOT / "analysis" / "analyze_mediapipe_imu.py"
SCHEMA = [
    "trial", "label", "t", "gravx", "gravy", "gravz",
    "rrx", "rry", "rrz", "uax", "uay", "uaz",
]
LABELS = ["baseline", "thumb", "index", "middle", "ring", "pinky"]


class SegmentMediaPipeIMUTest(unittest.TestCase):
    def test_segments_continuous_watch_trial(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rate = 100.0
            duration = 44.0
            times = np.arange(int(rate * duration)) / rate
            watch = pd.DataFrame({
                "trial": 7,
                "label": "baseline",
                "t": times,
                "gravx": np.zeros_like(times),
                "gravy": np.zeros_like(times),
                "gravz": -np.ones_like(times),
                "rrx": np.zeros_like(times),
                "rry": np.zeros_like(times),
                "rrz": np.zeros_like(times),
                "uax": np.zeros_like(times),
                "uay": np.zeros_like(times),
                "uaz": np.zeros_like(times),
            })[SCHEMA]
            watch_path = root / "watch.csv"
            watch.to_csv(watch_path, index=False)

            manifest = {
                "trial": 7,
                "label": "baseline",
                "kind": "transition",
                "sample_count": len(watch),
                "first_motion_timestamp_s": 100.0,
                "clock_anchor": {"uptime_s": 100.0, "wall_unix_ns": 1_000_000_000_000},
            }
            manifest_path = root / "manifest.jsonl"
            manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

            raw_rate = 800.0
            raw_times = np.arange(int(raw_rate * duration)) / raw_rate
            raw_events = pd.DataFrame({
                "trial": 7,
                "label": "baseline",
                "stream": "batched_accelerometer",
                "t": raw_times,
                "cm_timestamp": 100.0 + raw_times,
                "unix_ns": ((1_000.0 + raw_times) * 1e9).astype(np.int64),
                "x": 0.01 * np.sin(2 * np.pi * 18 * raw_times),
                "y": 0.008 * np.sin(2 * np.pi * 23 * raw_times),
                "z": 1.0 + 0.006 * np.sin(2 * np.pi * 31 * raw_times),
            })
            events_path = root / "sensor_events.csv"
            raw_events.to_csv(events_path, index=False)

            camera_rows = []
            frame = 0
            protocol_labels = LABELS * 2
            for trial, label in enumerate(protocol_labels, 1):
                trial_start = 1.0 + (trial - 1) * 3.25
                for phase, start, end in (
                    ("relax", trial_start, trial_start + 1.0),
                    ("pose", trial_start + 1.0, trial_start + 2.5),
                    ("recover", trial_start + 2.5, trial_start + 3.25),
                ):
                    for timestamp in np.arange(start, end, 0.1):
                        flex = {finger: 0.05 for finger in LABELS[1:]}
                        if phase == "pose" and label != "baseline":
                            flex[label] = 0.35
                        landmarks = [
                            {"x": 0.35 + joint * 0.008, "y": 0.65 - joint * 0.006, "z": joint * -0.002}
                            for joint in range(21)
                        ]
                        camera_rows.append({
                            "schema": "camera-hand-landmarks-v1",
                            "frame": frame,
                            "unix_ns": int((1_000.0 + timestamp) * 1e9),
                            "protocol": "mediapipe_imu_v1",
                            "protocol_state": "running",
                            "protocol_trial": trial,
                            "protocol_round": 1 + (trial - 1) // len(LABELS),
                            "commanded_label": label,
                            "protocol_phase": phase,
                            "hands": [{"flex": flex, "landmarks": landmarks}],
                        })
                        frame += 1
            camera_path = root / "camera.jsonl"
            camera_path.write_text(
                "".join(json.dumps(row) + "\n" for row in camera_rows),
                encoding="utf-8",
            )

            output_path = root / "segmented.csv"
            quality_path = root / "quality.csv"
            mmg_path = root / "segmented_mmg.csv"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SEGMENTER),
                    "--watch-csv", str(watch_path),
                    "--manifest", str(manifest_path),
                    "--camera-jsonl", str(camera_path),
                    "--sensor-events", str(events_path),
                    "--mmg-output", str(mmg_path),
                    "--output-csv", str(output_path),
                    "--quality-csv", str(quality_path),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            segmented = pd.read_csv(output_path)
            quality = pd.read_csv(quality_path)
            mmg = pd.read_csv(mmg_path)
            self.assertEqual(segmented.trial.nunique(), 12, result.stdout)
            self.assertEqual(set(segmented.label), set(LABELS))
            self.assertTrue((segmented.groupby("label").trial.nunique() == 2).all())
            self.assertTrue((segmented.groupby("trial").size() >= 100).all())
            self.assertEqual(int(quality.valid.sum()), 12)
            self.assertTrue((quality.camera_detection_fraction == 1.0).all())
            self.assertTrue((quality.raw_accelerometer_sample_rate_hz > 790).all())
            self.assertEqual(mmg.trial.nunique(), 12)
            self.assertTrue((mmg.groupby("trial").size() >= 1_000).all())

            analysis_dir = root / "results"
            analyzed = subprocess.run(
                [
                    sys.executable,
                    str(ANALYZER),
                    "--csv", str(output_path),
                    "--quality", str(quality_path),
                    "--mmg-csv", str(mmg_path),
                    "--output-dir", str(analysis_dir),
                    "--null-repeats", "2",
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads((analysis_dir / "imu_mediapipe_report.json").read_text())
            predictions = pd.read_csv(analysis_dir / "imu_mediapipe_predictions.csv")
            self.assertEqual(report["trials"], 12, analyzed.stdout)
            self.assertEqual(report["rounds"], 2)
            self.assertFalse(report["camera_features_used_by_classifier"])
            self.assertTrue(report["mmg_features_used"])
            self.assertEqual(report["primary_view"], "orientation_mmg_5_100")
            self.assertGreater(report["mmg_diagnostics"]["median_raw_sample_rate_hz"], 790)
            self.assertGreater(
                report["mmg_diagnostics"]["median_pose_rms_5_45_fraction_of_5_100"],
                0.0,
            )
            self.assertEqual(len(predictions), 12)


if __name__ == "__main__":
    unittest.main()
