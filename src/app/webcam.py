import cv2
import numpy as np
import mediapipe as mp
from utils import normalize_landmarks


class Webcam:
    def __init__(self, camera_index=0, width=640, height=480):
        self.cap = cv2.VideoCapture(camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        self.mp_holistic = mp.solutions.holistic
        self.holistic = self.mp_holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.mp_drawing = mp.solutions.drawing_utils
        self.draw_style = mp.solutions.drawing_styles

    def read_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return None
        return cv2.flip(frame, 1)  # mirror view for UX

    def get_landmark_vector(self, frame):
        """Extract pose, hands, face landmarks → flattened vector"""

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb)

        # Raw landmark structures for drawing
        drawing_data = {
            "pose": results.pose_landmarks,
            "left": results.left_hand_landmarks,
            "right": results.right_hand_landmarks,
            "face": results.face_landmarks
        }

        # If nothing detected, return None
        if (results.pose_landmarks is None and
            results.left_hand_landmarks is None and
            results.right_hand_landmarks is None):
            return None, drawing_data

        # Collect all landmarks (pose + hands + face)
        all_points = []

        def collect(landmarks):
            if landmarks:
                for lm in landmarks.landmark:
                    all_points.extend([lm.x, lm.y, lm.z])
            else:
                # Pad missing body parts with zeros
                pass

        collect(results.pose_landmarks)
        collect(results.left_hand_landmarks)
        collect(results.right_hand_landmarks)

        # OPTIONAL: include face landmarks (468*3)
        # You can remove this to reduce computation.
        if results.face_landmarks:
            for lm in results.face_landmarks.landmark:
                all_points.extend([lm.x, lm.y, lm.z])

        # Convert list → numpy array
        landmark_vec = np.array(all_points, dtype=np.float32)

        # Normalize the vector
        landmark_vec = normalize_landmarks(landmark_vec)

        return landmark_vec, drawing_data

    def release(self):
        self.cap.release()
