#!/usr/bin/env python3
"""Record continuous or per-trial hand-landmark video beside watch IMU capture."""

from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


LABEL_KEYS = {
    ord("b"): "baseline",
    ord("t"): "thumb",
    ord("i"): "index",
    ord("m"): "middle",
    ord("r"): "ring",
    ord("p"): "pinky",
}
FINGER_JOINTS = {
    "thumb": (1, 2, 3),
    "index": (5, 6, 7),
    "middle": (9, 10, 11),
    "ring": (13, 14, 15),
    "pinky": (17, 18, 19),
}
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def measure_camera_fps(camera: cv2.VideoCapture, sample_frames: int = 30) -> float:
    timestamps = []
    for index in range(sample_frames + 5):
        ok, _ = camera.read()
        if not ok:
            raise RuntimeError("Camera stopped while measuring frame rate")
        if index >= 5:
            timestamps.append(time.monotonic_ns())
    intervals = np.diff(timestamps) / 1e9
    return float(1.0 / np.median(intervals))


def joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    ba = a - b
    bc = c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator <= 1e-9:
        return 180.0
    cosine = float(np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def flex_scores(landmarks: list) -> dict[str, float]:
    points = np.array([[point.x, point.y, point.z] for point in landmarks], dtype=float)
    return {
        finger: round((180.0 - joint_angle(points[a], points[b], points[c])) / 180.0, 4)
        for finger, (a, b, c) in FINGER_JOINTS.items()
    }


def draw_hand(frame: np.ndarray, landmarks: list) -> None:
    height, width = frame.shape[:2]
    points = [(int(point.x * width), int(point.y * height)) for point in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (60, 220, 120), 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(frame, point, 4, (30, 90, 240), -1, cv2.LINE_AA)


class FrameWriter:
    def __init__(self, output_dir: Path, stem: str, fps: float, frame_size: tuple[int, int]):
        self.video_path = output_dir / f"{stem}.mp4"
        self.landmarks_path = output_dir / f"{stem}.jsonl"
        self.relative_csv_path = output_dir / "landmarks_wrist_relative.csv"
        self.video = cv2.VideoWriter(
            str(self.video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            frame_size,
        )
        if not self.video.isOpened():
            raise RuntimeError(f"Could not create video at {self.video_path}")
        self.landmarks_file = self.landmarks_path.open("w", encoding="utf-8")
        self.relative_csv_file = self.relative_csv_path.open("w", encoding="utf-8", newline="")
        self.relative_csv = csv.writer(self.relative_csv_file)
        relative_columns = [f"joint_{joint}_{axis}" for joint in range(1, 21) for axis in "xyz"]
        self.relative_csv.writerow(
            ["frame", "t", "monotonic_ns", "unix_ns", "detected", "handedness", *relative_columns]
        )
        self.started_monotonic_ns = time.monotonic_ns()
        self.frame_index = 0

    def write(
        self,
        frame: np.ndarray,
        result,
        captured_monotonic_ns: int,
        captured_unix_ns: int,
        metadata: dict,
    ) -> None:
        self.video.write(frame)
        hands = []
        relative_row: list[float | int | str] = [
            self.frame_index,
            (captured_monotonic_ns - self.started_monotonic_ns) / 1e9,
            captured_monotonic_ns,
            captured_unix_ns,
        ]
        for index, landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[index][0] if index < len(result.handedness) else None
            wrist = landmarks[0]
            relative_landmarks = [
                {
                    "joint": joint,
                    "x": round(point.x - wrist.x, 6),
                    "y": round(point.y - wrist.y, 6),
                    "z": round(point.z - wrist.z, 6),
                }
                for joint, point in enumerate(landmarks[1:], 1)
            ]
            hands.append(
                {
                    "handedness": handedness.category_name if handedness else None,
                    "handedness_score": round(float(handedness.score), 4) if handedness else None,
                    "flex": flex_scores(landmarks),
                    "landmarks": [
                        {"x": round(point.x, 6), "y": round(point.y, 6), "z": round(point.z, 6)}
                        for point in landmarks
                    ],
                    "wrist_relative_landmarks": relative_landmarks,
                }
            )
            if index == 0:
                relative_row.extend([1, handedness.category_name if handedness else ""])
                for point in relative_landmarks:
                    relative_row.extend([point["x"], point["y"], point["z"]])

        if not hands:
            relative_row.extend([0, "", *([""] * 60)])
        self.relative_csv.writerow(relative_row)
        row = {
            "schema": "camera-hand-landmarks-v1",
            "frame": self.frame_index,
            "t": (captured_monotonic_ns - self.started_monotonic_ns) / 1e9,
            "monotonic_ns": captured_monotonic_ns,
            "unix_ns": captured_unix_ns,
            "hands": hands,
            **metadata,
        }
        self.landmarks_file.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.frame_index += 1

    def close(self) -> None:
        self.video.release()
        self.landmarks_file.close()
        self.relative_csv_file.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index (default: 0)")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Record one uninterrupted session; use watch sync trials for alignment",
    )
    parser.add_argument("--label", choices=sorted(set(LABEL_KEYS.values())), default="baseline")
    parser.add_argument("--start-trial", type=int, default=1)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", type=Path, default=Path("analysis/models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path, help="Output directory; defaults to captures/<timestamp>")
    parser.add_argument("--watch-model", default="Apple Watch SE (2nd gen)")
    parser.add_argument("--watchos", default="26.6")
    parser.add_argument("--wrist", choices=("left", "right", "unspecified"), default="unspecified")
    parser.add_argument("--strap", default="unspecified", help="Strap type/tightness description")
    parser.add_argument("--condition", choices=("on-wrist", "on-table"), default="on-wrist")
    parser.add_argument("--mount-notes", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise SystemExit(
            f"Missing MediaPipe model: {args.model}\n"
            f"Download it with:\n  mkdir -p {args.model.parent} && "
            f"curl -L {MODEL_URL} -o {args.model}"
        )

    output_dir = args.output or Path("captures") / datetime.now().strftime("session_%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    camera = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    if not camera.isOpened():
        raise SystemExit("Could not open camera. Check macOS Privacy & Security > Camera permission.")

    actual_width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
    reported_fps = camera.get(cv2.CAP_PROP_FPS) or args.fps
    measured_fps = measure_camera_fps(camera)
    session_started_monotonic_ns = time.monotonic_ns()
    session_started_unix_ns = time.time_ns()

    metadata = {
        "schema": "watch-hand-session-metadata-v1",
        "session_id": output_dir.name,
        "started_unix_ns": session_started_unix_ns,
        "started_monotonic_ns": session_started_monotonic_ns,
        "watch": {
            "model": args.watch_model,
            "watchos_build": args.watchos,
            "wrist": args.wrist,
            "strap": args.strap,
            "condition": args.condition,
            "mount_notes": args.mount_notes,
        },
        "camera": {
            "index": args.camera,
            "width": actual_width,
            "height": actual_height,
            "requested_fps": args.fps,
            "reported_fps": reported_fps,
            "measured_fps": measured_fps,
            "view": "palm-facing",
        },
        "mac": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
    }
    (output_dir / "device_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    trial = args.start_trial
    label = args.label
    writer: FrameWriter | None = None
    app_started_ns = time.monotonic_ns()
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    if args.continuous:
        writer = FrameWriter(
            output_dir,
            "camera",
            measured_fps,
            (actual_width, actual_height),
        )

    print(f"Camera ground truth: {output_dir}")
    print(
        f"Camera mode: {actual_width}x{actual_height} at measured {measured_fps:.1f} fps "
        f"(AVFoundation reported {reported_fps:.1f})"
    )
    if args.continuous:
        print("Continuous recording started. Key: q=save and quit")
    else:
        print("Keys: space=start/stop, b/t/i/m/r/p=label, q=quit")

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Camera stopped returning frames")

                captured_monotonic_ns = time.monotonic_ns()
                captured_unix_ns = time.time_ns()
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                timestamp_ms = (captured_monotonic_ns - app_started_ns) // 1_000_000
                result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)

                preview = frame.copy()
                for landmarks in result.hand_landmarks:
                    draw_hand(preview, landmarks)

                state = "CONTINUOUS REC" if args.continuous else ("RECORDING" if writer else "READY")
                color = (30, 60, 230) if writer else (60, 210, 90)
                state_detail = state if args.continuous else f"{state}  trial {trial}  {label}"
                cv2.putText(preview, state_detail, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
                help_text = "q save + quit" if args.continuous else "space start/stop | b t i m r p label | q quit"
                cv2.putText(preview, help_text, (24, actual_height - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 2, cv2.LINE_AA)

                if result.hand_landmarks:
                    scores = flex_scores(result.hand_landmarks[0])
                    score_text = "  ".join(f"{name[0]}:{score:.2f}" for name, score in scores.items())
                    cv2.putText(preview, score_text, (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 220, 80), 2, cv2.LINE_AA)
                else:
                    cv2.putText(preview, "NO HAND DETECTED", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (30, 60, 230), 2, cv2.LINE_AA)

                if writer:
                    metadata = {"session_id": session_id} if args.continuous else {"trial": trial, "label": label}
                    writer.write(preview, result, captured_monotonic_ns, captured_unix_ns, metadata)

                cv2.imshow("Watch Gestures - Camera Ground Truth", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if args.continuous:
                    continue
                if key in LABEL_KEYS and writer is None:
                    label = LABEL_KEYS[key]
                elif key == ord(" "):
                    if writer:
                        writer.close()
                        print(f"Saved trial {trial}: {writer.video_path.name}, {writer.landmarks_path.name}")
                        writer = None
                        trial += 1
                    else:
                        writer = FrameWriter(
                            output_dir,
                            f"trial_{trial:04d}_{label}",
                            measured_fps,
                            (actual_width, actual_height),
                        )
                        print(f"Recording trial {trial} ({label})")
    except KeyboardInterrupt:
        print("\nStopped camera ground truth recorder.")
    finally:
        if writer:
            writer.close()
            print(f"Saved: {writer.video_path}")
            print(f"Saved: {writer.landmarks_path}")
            print(f"Saved: {writer.relative_csv_path}")
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
