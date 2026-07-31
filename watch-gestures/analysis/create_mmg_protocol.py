#!/usr/bin/env python3
"""Create a randomized passive-MMG force protocol and session metadata."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path


LEVELS = [0, 20, 40, 60, 75]


def randomized_levels(repetitions: int, seed: int) -> list[int]:
    values = LEVELS * repetitions
    rng = random.Random(seed)
    best = values[:]
    best_repeats = len(values)
    for _ in range(10_000):
        candidate = values[:]
        rng.shuffle(candidate)
        repeats = sum(left == right for left, right in zip(candidate, candidate[1:]))
        if repeats < best_repeats:
            best = candidate
            best_repeats = repeats
        if repeats == 0:
            return candidate
    return best


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mvc-start-kg", type=float, required=True)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strap", choices=["loose", "medium", "tight"], default="medium")
    parser.add_argument("--posture", default="forearm rigidly supported; neutral wrist")
    parser.add_argument("--watch-model", default="Apple Watch SE (2nd generation)")
    parser.add_argument("--watchos", default="26.6")
    parser.add_argument("--output", type=Path, default=Path("captures/mmg_protocol.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mvc_start_kg <= 0:
        raise SystemExit("--mvc-start-kg must be positive")
    if args.repetitions < 1:
        raise SystemExit("--repetitions must be at least 1")

    order = randomized_levels(args.repetitions, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "order",
                "trial",
                "target_percent",
                "target_force_kg",
                "actual_force_kg",
                "accepted",
                "notes",
            ],
        )
        writer.writeheader()
        for index, percent in enumerate(order, 1):
            writer.writerow(
                {
                    "order": index,
                    "trial": "",
                    "target_percent": percent,
                    "target_force_kg": f"{args.mvc_start_kg * percent / 100:.3f}",
                    "actual_force_kg": "",
                    "accepted": "",
                    "notes": "",
                }
            )

    metadata = {
        "schema": "passive-mmg-protocol-v1",
        "levels_percent_mvc": LEVELS,
        "repetitions_per_level": args.repetitions,
        "trial_order_seed": args.seed,
        "mvc_start_kg": args.mvc_start_kg,
        "mvc_end_kg": None,
        "strap_tension": args.strap,
        "arm_posture": args.posture,
        "rest_between_trials_s": 20,
        "watch_model": args.watch_model,
        "watchos": args.watchos,
        "note": "Fill trial and actual_force_kg during collection; reject session if MVC drops more than 15%.",
    }
    metadata_path = args.output.with_suffix(".metadata.json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(order)}-trial protocol: {args.output}")
    print(f"Saved session metadata: {metadata_path}")
    print("Order:", " ".join(str(value) for value in order))


if __name__ == "__main__":
    main()
