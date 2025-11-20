import torch
import cv2
import numpy as np
import mediapipe as mp
from utils import extract_landmarks

SEQUENCE_LENGTH = 32

class InferenceEngine:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.model.eval()
        self.sequence_buffer = []

        # MediaPipe Holistic
        self.holistic = mp.solutions.holistic.Holistic(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def predict(self, frame):
        
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.holistic.process(rgb)  # <-- save results

        lm = extract_landmarks(results)

        # Sequence buffer & padding (same as before)
        self.sequence_buffer.append(lm)
        if len(self.sequence_buffer) > SEQUENCE_LENGTH:
            self.sequence_buffer.pop(0)

        seq = np.array(self.sequence_buffer)
        if len(seq) < SEQUENCE_LENGTH:
            pad = SEQUENCE_LENGTH - len(seq)
            seq = np.vstack([np.zeros((pad, seq.shape[1])), seq])

        x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
        x = x.transpose(1, 2).to(self.device)


        with torch.no_grad():
            logits = self.model(x)
            pred = torch.argmax(logits, dim=1).item()
            conf = torch.softmax(logits, dim=1)[0, pred].item()

        return pred, conf, results  # <-- return results here

    def close(self):
        self.holistic.close()
