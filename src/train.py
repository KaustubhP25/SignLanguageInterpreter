# train.py

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn, optim
from pathlib import Path
from app.models.asl_model import ASLModel
from app.config import Config
# -----------------------------
# Configuration
# -----------------------------
cfg = Config()
DATA_DIR = Path("data")
SEQ_LEN = 30
LABELS = cfg.LABELS
NUM_CLASSES = len(LABELS)

# -----------------------------
# Dataset
# -----------------------------
class ASLDataset(Dataset):
    def __init__(self, data_dir):
        self.samples = []
        self.class_to_idx = {label: i for i, label in enumerate(LABELS)}
        for cls in LABELS:
            cls_dir = data_dir / cls
            if not cls_dir.exists():
                continue
            for f in os.listdir(cls_dir):
                if f.endswith(".npy"):
                    self.samples.append((cls, cls_dir / f))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cls, fpath = self.samples[idx]
        x = np.load(fpath).astype(np.float32)  # shape: (seq_len, features)
        y = self.class_to_idx[cls]
        return torch.tensor(x), torch.tensor(y)


# Training
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ASLDataset(DATA_DIR)
    dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

    model = ASLModel(input_dim=153, num_classes=NUM_CLASSES, tcn_channels=[128, 256])
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(40):
        for X, y in dataloader:
            # Ensure correct shape for TCN: (batch, features, seq_len)
            X = X.to(device).transpose(1, 2)  # (B, 153, SEQ_LEN)
            y = y.to(device)

            optimizer.zero_grad()
            out = model(X)  # (B, NUM_CLASSES)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}: loss={loss.item():.4f}")

    torch.save(model.state_dict(), "app/models/asl_model.pth")
    print("Model saved as asl_model.pth")

if __name__ == "__main__":
    train()
