#!/usr/bin/env python3
"""Run a continuous, prompted MediaPipe session for Watch IMU labeling."""

from __future__ import annotations

import argparse
import bisect
import json
import platform
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp

try:
    from capture_hand_ground_truth import (
        MODEL_URL,
        FrameWriter,
        draw_hand,
        flex_scores,
        measure_camera_fps,
    )
except ModuleNotFoundError:
    from analysis.capture_hand_ground_truth import (
        MODEL_URL,
        FrameWriter,
        draw_hand,
        flex_scores,
        measure_camera_fps,
    )


LABELS = ["baseline", "thumb", "index", "middle", "ring", "pinky"]


@dataclass(frozen=True)
class ProtocolStep:
    kind: str
    start_s: float
    end_s: float
    trial: int | None
    round: int | None
    label: str | None
    phase: str


def make_schedule(
    rounds: int,
    seed: int,
    relax_s: float,
    pose_s: float,
    recover_s: float,
    break_every: int,
    break_s: float,
) -> list[ProtocolStep]:
    rng = random.Random(seed)
    schedule: list[ProtocolStep] = []
    cursor = 0.0
    trial = 1
    previous_label: str | None = None

    def append(kind: str, duration: float, round_number: int | None, label: str | None, phase: str) -> None:
        nonlocal cursor
        schedule.append(
            ProtocolStep(
                kind=kind,
                start_s=cursor,
                end_s=cursor + duration,
                trial=trial if kind == "trial" else None,
                round=round_number,
                label=label,
                phase=phase,
            )
        )
        cursor += duration

    for round_number in range(1, rounds + 1):
        order = LABELS.copy()
        for _ in range(100):
            rng.shuffle(order)
            if order[0] != previous_label:
                break
        for label in order:
            append("trial", relax_s, round_number, label, "relax")
            append("trial", pose_s, round_number, label, "pose")
            append("trial", recover_s, round_number, label, "recover")
            previous_label = label
            trial += 1
        if round_number < rounds and break_every > 0 and round_number % break_every == 0:
            append("break", break_s, round_number, None, "break")
    return schedule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=25, help="Six trials per round (default: 25)")
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--relax-seconds", type=float, default=1.0)
    parser.add_argument("--pose-seconds", type=float, default=1.5)
    parser.add_argument("--recover-seconds", type=float, default=0.75)
    parser.add_argument("--break-every", type=int, default=5)
    parser.add_argument("--break-seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=float, default=60.0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--model", type=Path, default=Path("analysis/models/hand_landmarker.task"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--wrist", choices=("left", "right"), default="left")
    parser.add_argument("--strap", default="snug")
    parser.add_argument("--mount-notes", default="")
    return parser.parse_args()


def step_prompt(step: ProtocolStep) -> tuple[str, str]:
    if step.kind == "break":
        return "BREAK", "Keep the Watch on"
    label = (step.label or "").upper()
    if step.phase == "relax":
        return "RELAX", f"Next: {label}"
    if step.phase == "recover":
        return "RELAX", "Return gently"
    if step.label == "baseline":
        return "STAY RELAXED", "Do not move"
    return f"FLEX {label}", "Move only that finger and hold"


def put_centered(
    frame,
    text: str,
    y: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int = 3,
) -> None:
    size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0]
    x = max(12, (frame.shape[1] - size[0]) // 2)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def main() -> None:
    args = parse_args()
    if args.rounds < 1:
        raise SystemExit("--rounds must be positive")
    if not args.model.exists():
        raise SystemExit(
            f"Missing MediaPipe model: {args.model}\n"
            f"Download it with:\n  mkdir -p {args.model.parent} && "
            f"curl -L {MODEL_URL} -o {args.model}"
        )

    output_dir = args.output or Path("captures") / datetime.now().strftime("imu_mediapipe_%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)
    schedule = make_schedule(
        rounds=args.rounds,
        seed=args.seed,
        relax_s=args.relax_seconds,
        pose_s=args.pose_seconds,
        recover_s=args.recover_seconds,
        break_every=args.break_every,
        break_s=args.break_seconds,
    )
    schedule_payload = {
        "schema": "mediapipe-imu-protocol-v1",
        "rounds": args.rounds,
        "trials": args.rounds * len(LABELS),
        "seed": args.seed,
        "duration_s": schedule[-1].end_s,
        "labels": LABELS,
        "steps": [asdict(step) for step in schedule],
    }
    (output_dir / "protocol_schedule.json").write_text(
        json.dumps(schedule_payload, indent=2) + "\n",
        encoding="utf-8",
    )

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
    metadata = {
        "schema": "watch-hand-session-metadata-v1",
        "session_id": output_dir.name,
        "started_unix_ns": time.time_ns(),
        "started_monotonic_ns": time.monotonic_ns(),
        "protocol": schedule_payload,
        "watch": {
            "model": "Apple Watch SE (2nd gen)",
            "wrist": args.wrist,
            "strap": args.strap,
            "condition": "on-wrist",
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
    (output_dir / "device_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    writer = FrameWriter(output_dir, "camera", measured_fps, (actual_width, actual_height))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    window_name = "Watch IMU + MediaPipe"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    app_started_ns = time.monotonic_ns()
    protocol_started_ns: int | None = None
    pause_started_ns: int | None = None
    paused_total_ns = 0
    state = "waiting"
    step_ends = [step.end_s for step in schedule]

    print(f"MediaPipe IMU protocol: {output_dir}")
    print(f"Measured camera rate: {measured_fps:.1f} fps")
    print("Start one Watch IMU + MMG trial, then press SPACE. SPACE pauses; Q saves and quits.")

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
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    timestamp_ms,
                )
                preview = frame.copy()
                for landmarks in result.hand_landmarks:
                    draw_hand(preview, landmarks)

                elapsed_s = 0.0
                current_step: ProtocolStep | None = None
                if protocol_started_ns is not None:
                    effective_now = pause_started_ns if pause_started_ns is not None else captured_monotonic_ns
                    elapsed_s = max(
                        0.0,
                        (effective_now - protocol_started_ns - paused_total_ns) / 1e9,
                    )
                    step_index = bisect.bisect_right(step_ends, elapsed_s)
                    if step_index >= len(schedule):
                        state = "complete"
                    else:
                        current_step = schedule[step_index]

                overlay = preview.copy()
                cv2.rectangle(overlay, (0, 0), (actual_width, 150), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.62, preview, 0.38, 0, preview)

                if state == "waiting":
                    title, subtitle = "READY", "Start Watch recording, then press SPACE"
                    color = (80, 220, 120)
                elif state == "paused":
                    title, subtitle = "PAUSED", "Press SPACE to continue"
                    color = (60, 200, 255)
                elif state == "complete":
                    title, subtitle = "PROTOCOL COMPLETE", "Wait 2 s, stop Watch, record end sync, then press Q"
                    color = (80, 220, 120)
                elif current_step is not None:
                    title, subtitle = step_prompt(current_step)
                    color = (60, 220, 255) if current_step.phase == "pose" else (100, 220, 120)
                else:
                    title, subtitle, color = "WAIT", "", (240, 240, 240)

                put_centered(preview, title, 70, 1.45, color, 4)
                put_centered(preview, subtitle, 118, 0.72, (245, 245, 245), 2)
                if current_step and current_step.trial:
                    progress_text = (
                        f"Trial {current_step.trial}/{args.rounds * len(LABELS)}  "
                        f"Round {current_step.round}/{args.rounds}"
                    )
                else:
                    progress_text = f"{elapsed_s:.1f}/{schedule[-1].end_s:.1f} s"
                cv2.putText(
                    preview,
                    progress_text,
                    (18, actual_height - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (245, 245, 245),
                    2,
                    cv2.LINE_AA,
                )

                detected_scores = None
                if result.hand_landmarks:
                    detected_scores = flex_scores(result.hand_landmarks[0])
                    score_text = "  ".join(
                        f"{finger[0].upper()} {score:.2f}"
                        for finger, score in detected_scores.items()
                    )
                    cv2.putText(
                        preview,
                        score_text,
                        (18, actual_height - 52),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (255, 220, 80),
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    put_centered(preview, "HAND NOT VISIBLE", actual_height - 60, 0.8, (50, 60, 240), 3)

                frame_metadata = {
                    "protocol": "mediapipe_imu_v1",
                    "protocol_state": state,
                    "protocol_elapsed_s": round(elapsed_s, 6),
                    "protocol_trial": current_step.trial if current_step else None,
                    "protocol_round": current_step.round if current_step else None,
                    "commanded_label": current_step.label if current_step else None,
                    "protocol_phase": "paused" if state == "paused" else (
                        current_step.phase if current_step else state
                    ),
                    "phase_elapsed_s": round(elapsed_s - current_step.start_s, 6)
                    if current_step else None,
                    "detected_flex": detected_scores,
                }
                writer.write(
                    preview,
                    result,
                    captured_monotonic_ns,
                    captured_unix_ns,
                    frame_metadata,
                )
                cv2.imshow(window_name, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord(" ") and state != "complete":
                    if state == "waiting":
                        protocol_started_ns = captured_monotonic_ns
                        state = "running"
                    elif state == "running":
                        pause_started_ns = captured_monotonic_ns
                        state = "paused"
                    elif state == "paused" and pause_started_ns is not None:
                        paused_total_ns += captured_monotonic_ns - pause_started_ns
                        pause_started_ns = None
                        state = "running"
    except KeyboardInterrupt:
        print("\nStopped MediaPipe IMU protocol.")
    finally:
        writer.close()
        camera.release()
        cv2.destroyAllWindows()
        print(f"Saved: {writer.video_path}")
        print(f"Saved: {writer.landmarks_path}")
        print(f"Saved: {output_dir / 'protocol_schedule.json'}")


if __name__ == "__main__":
    main()
