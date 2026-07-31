#!/usr/bin/env python3
"""Copy watch exports into a camera session directory and estimate synchronization."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True, help="Camera session directory")
    parser.add_argument("--device-motion", type=Path, required=True, help="Exported watch_gesture_trials CSV")
    parser.add_argument("--sensor-events", type=Path, required=True, help="Exported watch_sensor_events CSV")
    parser.add_argument("--manifest", type=Path, required=True, help="Exported watch trial manifest JSONL")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.session.is_dir():
        raise SystemExit(f"Session directory does not exist: {args.session}")

    destinations = {
        args.device_motion: args.session / "watch_device_motion.csv",
        args.sensor_events: args.session / "watch_sensor_events.csv",
        args.manifest: args.session / "watch_trial_manifest.jsonl",
    }
    for source, destination in destinations.items():
        if not source.is_file():
            raise SystemExit(f"Missing input: {source}")
        shutil.copy2(source, destination)
        print(f"Copied: {destination}")

    camera_jsonl = args.session / "camera.jsonl"
    if not camera_jsonl.exists():
        raise SystemExit(f"Missing continuous camera timeline: {camera_jsonl}")

    aligner = Path(__file__).with_name("align_camera_watch.py")
    command = [
        sys.executable,
        str(aligner),
        "--csv",
        str(destinations[args.device_motion]),
        "--manifest",
        str(destinations[args.manifest]),
        "--camera-jsonl",
        str(camera_jsonl),
        "--output",
        str(args.session / "sync.json"),
    ]
    subprocess.run(command, check=True)

    metadata_path = args.session / "device_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata["watch_exports"] = {destination.name: source.name for source, destination in destinations.items()}
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Session assembled: {args.session}")


if __name__ == "__main__":
    main()
