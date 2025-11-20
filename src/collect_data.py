import cv2
import os
import numpy as np
import mediapipe as mp
from datetime import datetime
from app.utils import extract_landmarks

# Configuration

DATA_DIR = "data"
SEQUENCE_LENGTH = 32
LABEL = "Stop"        # change this per sign


# Landmark setup
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils


def ensure_label_dir(label):
    path = os.path.join(DATA_DIR, label)
    os.makedirs(path, exist_ok=True)
    return path


def main():
    print(f"\n=== ASL DATA COLLECTION ===")
    print(f"Label: {LABEL}")
    print("Controls:")
    print("    r = start recording")
    print("    s = stop & save sample")
    print("    q = quit\n")

    save_path = ensure_label_dir(LABEL)
    print("Webcam on")
    cap = cv2.VideoCapture(0)
    holistic = mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    recording = False
    frames = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(rgb)

        # Draw landmarks for user feedback
        mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        mp_drawing.draw_landmarks(frame, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        mp_drawing.draw_landmarks(frame, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS)
        # Optional: do not draw face landmarks to reduce clutter
        # mp_drawing.draw_landmarks(frame, results.face_landmarks, mp_holistic.FACEMESH_CONTOURS)

        if recording:
            lm = extract_landmarks(results)
            frames.append(lm)

            cv2.putText(frame, "RECORDING...", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
            cv2.putText(frame, f"{len(frames)} frames", (30, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.imshow("Collect Data", frame)
        key = cv2.waitKey(1) & 0xFF

        # Start recording
        if key == ord("r"):
            print(">>> Recording started")
            frames = []
            recording = True

        # Stop & save
        elif key == ord("s") and recording:
            recording = False
            if len(frames) < SEQUENCE_LENGTH:
                print(f"!!! Too short ({len(frames)} frames). Discarded.")
            else:
                # Trim or pad
                arr = np.array(frames)
                if len(arr) > SEQUENCE_LENGTH:
                    arr = arr[:SEQUENCE_LENGTH]
                elif len(arr) < SEQUENCE_LENGTH:
                    pad = SEQUENCE_LENGTH - len(arr)
                    arr = np.vstack([arr, np.zeros((pad, arr.shape[1]))])

                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = os.path.join(save_path, f"{LABEL}_{timestamp}.npy")
                np.save(filename, arr)

                print(f">>> Saved sample: {filename}")

        # Quit
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    holistic.close()


if __name__ == "__main__":
    main()
