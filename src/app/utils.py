import numpy as np
import os
import json
from scipy.signal import butter, filtfilt

# ---------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------
# 1. Low-pass filtering for numerical signals
# 2. Saving/loading numpy-based feature arrays
# 3. JSON helpers
# 4. Normalization utilities
# ---------------------------------------------------------

# Butterworth Low-Pass Filter

def low_pass_filter(data, cutoff=3.0, fs=30.0, order=3):
    """
    Apply a low-pass butterworth filter.
    data: numpy array
    cutoff: cutoff frequency
    fs: sampling rate (frames per second)
    order: filter order
    """
    if len(data) < 5:
        return data

    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

# Normalization utilities

def normalize_vector(vec):
    vec = np.asarray(vec, dtype=np.float32)
    if np.linalg.norm(vec) == 0:
        return vec
    return vec / np.linalg.norm(vec)

# Save / load numpy features
def save_features(path, features):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, features)


def load_features(path):
    if not os.path.exists(path):
        return None
    return np.load(path, allow_pickle=True)

# Save / load JSON

def save_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(data, f, indent=4)


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, 'r') as f:
        return json.load(f)

def normalize_landmarks(vec):
    """
    Normalize flattened landmark vector:
    - reshape into (n_landmarks, 3)
    - center using shoulder midpoint
    - scale using shoulder distance
    - flatten back to 1D

    Assumes MediaPipe Holistic order:
        pose(33) + LH(21) + RH(21) + face(468)
    pose indices for shoulders:
        left shoulder = 11
        right shoulder = 12
    """
    # reshape (N*3,) → (N, 3)
    arr = vec.reshape(-1, 3)

    # indices 11, 12 are shoulders in MediaPipe Holistic
    left_shoulder = arr[11]
    right_shoulder = arr[12]

    center = (left_shoulder + right_shoulder) / 2.0
    arr = arr - center

    dist = np.linalg.norm(left_shoulder - right_shoulder)
    if dist < 1e-6:
        dist = 1.0

    arr = arr / dist

    return arr.flatten().astype(np.float32)

def preprocess_frame(frame):
    """
    Converts a raw RGB frame into a feature vector of shape (seq_len, features)
    - frame: np.ndarray of shape (H, W, 3)
    Returns:
    - x: np.ndarray of shape (seq_len, features)
    """

    # --- Example: flatten the frame (temporary, replace with pose/keypoints) ---
    # Suppose we want seq_len = 32 (timesteps)
    seq_len = 32
    H, W, C = frame.shape
    features = 1629  # must match input_dim in ASLModel

    # Placeholder: flatten and tile/resize to match features
    x = frame.astype(np.float32).reshape(-1)       # flatten
    if x.shape[0] < features * seq_len:
        # pad with zeros
        x = np.pad(x, (0, features * seq_len - x.shape[0]))
    else:
        x = x[:features * seq_len]

    # reshape to (seq_len, features)
    x = x.reshape(seq_len, features)
    return x


# Key face points (indices from MediaPipe 468-point face mesh)
FACE_IDX = [
    10,   # forehead
    152,  # chin
    33,   # left eye corner
    263,  # right eye corner
    61,   # left mouth corner
    291,  # right mouth corner
    1     # nose tip
]

def extract_landmarks(results):
    """
    Returns a flat landmark vector:
    shoulders(2x3) + left hand(21x3) + right hand(21x3) + 7 key face points
    total dims = 2*3 + 21*3 + 21*3 + 7*3 = 153
    """
    def _get_xyv(landmarks, indices):
        if landmarks:
            return np.array([[landmarks.landmark[i].x,
                              landmarks.landmark[i].y,
                              landmarks.landmark[i].z] for i in indices]).flatten()
        else:
            return np.zeros(len(indices) * 3)

    # Shoulders (pose landmarks 11 = left, 12 = right)
    pose = _get_xyv(results.pose_landmarks, [11, 12])
    left_hand = _get_xyv(results.left_hand_landmarks, list(range(21)))
    right_hand = _get_xyv(results.right_hand_landmarks, list(range(21)))
    face = _get_xyv(results.face_landmarks, FACE_IDX)

    return np.concatenate([pose, left_hand, right_hand, face])

import numpy as np
import torch

def debug_shapes(seq_buffer, lm, x_tensor):
    """
    seq_buffer: list of np.arrays of shape (features,)
    lm: current landmarks np.array
    x_tensor: torch.Tensor ready for model input
    """
    print("=== DEBUG SHAPES ===")
    print(f"Current landmarks (lm) shape: {lm.shape}")  # e.g., (153,)
    print(f"Sequence buffer length: {len(seq_buffer)}")
    if len(seq_buffer) > 0:
        print(f"Sequence buffer entry shape: {seq_buffer[-1].shape}")  # last frame shape
    print(f"Stacked sequence shape: {np.array(seq_buffer).shape}")     # (seq_len, features)
    print(f"Input tensor before transpose: {x_tensor.shape}")           # (1, seq_len, features)
    print(f"Input tensor after transpose: {x_tensor.transpose(1, 2).shape}")  # (1, features, seq_len)
    print("===================")
