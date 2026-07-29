"""Standalone ISL gesture dataset collector.

Opens the webcam, detects one hand via MediaPipe, and lets you save
labeled landmark rows to a CSV by pressing SPACE. Press a letter/number
key sequence to set the current label (see instructions printed on
start), or just edit CURRENT_LABEL interactively via the 'l' key.

Usage:
    python scripts/collect_data.py --label Hello --output data/landmarks.csv

Controls:
    SPACE -> capture current frame's landmarks under the active label
    n     -> type a new label at the terminal prompt
    q     -> quit
"""

from __future__ import annotations

import argparse
import csv
import os
from typing import List, Optional

import cv2
import mediapipe as mp

NUM_LANDMARKS = 21


def flatten_landmarks(hand_landmarks) -> List[float]:
    """Flatten MediaPipe's 21 (x, y, z) landmarks into a 63-length list."""
    features: List[float] = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return features


def ensure_csv_header(path: str) -> None:
    """Create the CSV with a header row if it doesn't already exist."""
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    header = []
    for i in range(1, NUM_LANDMARKS + 1):
        header.extend([f"x{i}", f"y{i}", f"z{i}"])
    header.append("label")
    with open(path, "w", newline="") as f:
        csv.writer(f).writerow(header)


def append_row(path: str, features: List[float], label: str) -> None:
    with open(path, "a", newline="") as f:
        csv.writer(f).writerow([*features, label])


def main(initial_label: Optional[str], output_path: str, camera_index: int) -> None:
    ensure_csv_header(output_path)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera at index {camera_index}. "
            "Check that a webcam is connected and not in use by another app."
        )

    current_label = initial_label or "unlabeled"
    saved_count = 0

    print("=" * 60)
    print("SignVox Dataset Collector")
    print(f"Output CSV: {output_path}")
    print(f"Current label: {current_label}")
    print("Controls: SPACE = save sample | n = new label | q = quit")
    print("=" * 60)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Warning: failed to read frame from camera.")
                continue

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            current_features: Optional[List[float]] = None
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
                current_features = flatten_landmarks(hand_landmarks)
                status_text, status_color = "Hand detected", (0, 200, 0)
            else:
                status_text, status_color = "No hand detected", (0, 0, 200)

            cv2.putText(frame, f"Label: {current_label}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            cv2.putText(frame, status_text, (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            cv2.putText(frame, f"Saved: {saved_count}", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            cv2.imshow("SignVox - Dataset Collector", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == ord("n"):
                new_label = input("Enter new label: ").strip()
                if new_label:
                    current_label = new_label
                    print(f"Label set to: {current_label}")
            elif key == ord(" "):
                if current_features is not None:
                    append_row(output_path, current_features, current_label)
                    saved_count += 1
                    print(f"Saved sample #{saved_count} for label '{current_label}'")
                else:
                    print("No hand detected -- sample not saved.")

    cap.release()
    cv2.destroyAllWindows()
    print(f"Done. Total samples saved this session: {saved_count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect ISL gesture landmark data.")
    parser.add_argument("--label", type=str, default=None, help="Initial gesture label.")
    parser.add_argument(
        "--output", type=str, default="data/landmarks.csv", help="Output CSV path."
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera device index.")
    args = parser.parse_args()

    main(args.label, args.output, args.camera)
