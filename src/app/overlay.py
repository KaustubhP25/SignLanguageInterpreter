import cv2
import mediapipe as mp

def draw_overlay(frame, prediction, confidence, sentence, drawing, results, cfg):
    """
    Draw landmarks, prediction info, and sentence on a frame.

    Args:
        frame: OpenCV BGR frame
        prediction: predicted class index (int)
        confidence: softmax confidence (float)
        sentence: current sentence string
        drawing: mp.solutions.drawing_utils
        results: MediaPipe holistic results
        cfg: config object (for colors/fonts if needed)
    Returns:
        frame: frame with overlays
    """

    # ------------------------
    # Draw pose landmarks
    # ------------------------
    if results.pose_landmarks:
        drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp.solutions.holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            connection_drawing_spec=drawing.DrawingSpec(color=(0, 200, 0), thickness=2)
        )

    # ------------------------
    # Draw left hand
    # ------------------------
    if results.left_hand_landmarks:
        drawing.draw_landmarks(
            frame,
            results.left_hand_landmarks,
            mp.solutions.holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2),
            connection_drawing_spec=drawing.DrawingSpec(color=(200, 0, 0), thickness=2)
        )

    # ------------------------
    # Draw right hand
    # ------------------------
    if results.right_hand_landmarks:
        drawing.draw_landmarks(
            frame,
            results.right_hand_landmarks,
            mp.solutions.holistic.HAND_CONNECTIONS,
            landmark_drawing_spec=drawing.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
            connection_drawing_spec=drawing.DrawingSpec(color=(0, 0, 200), thickness=2)
        )

    # ------------------------
    # Draw limited face landmarks (example 7 key points)
    # ------------------------
    if results.face_landmarks:
        key_indices = [10, 152, 234, 454, 127, 356, 9]  # example indices
        for idx in key_indices:
            landmark = results.face_landmarks.landmark[idx]
            h, w, _ = frame.shape
            cx, cy = int(landmark.x * w), int(landmark.y * h)
            cv2.circle(frame, (cx, cy), 2, (255, 255, 0), -1)

    # ------------------------
    # Overlay prediction & confidence at top
    # ------------------------
    h, w, _ = frame.shape
    cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
    text = f"Pred: {prediction} | Conf: {confidence:.2f}"
    cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # ------------------------
    # Overlay sentence at bottom
    # ------------------------
    cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 0), -1)
    if sentence is not None:
        text_to_display = str(sentence)
        cv2.putText(frame, text_to_display, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return frame
