import torch
import torch.nn as nn
import torch.nn.functional as F

class TemporalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size-1)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size-1)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)

        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.drop(out)

        out = self.conv2(out)
        out = self.relu(out)
        out = self.drop(out)

        res = x if self.downsample is None else self.downsample(x)
        out = out[:, :, :res.size(2)]
        return self.relu(out + res)

class TCN(nn.Module):
    def __init__(self, input_dim, num_channels=[128, 128], kernel_size=3, dropout=0.2):
        super().__init__()
        layers = []
        in_ch = input_dim
        for out_ch in num_channels:
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, dropout))
            in_ch = out_ch
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

class ASLModel(nn.Module):
    def __init__(self, input_dim=153, num_classes=6, tcn_channels=[128, 128]):
        super().__init__()
        self.tcn = TCN(input_dim, num_channels=tcn_channels)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(tcn_channels[-1], num_classes)

    def forward(self, x):
        tcn_out = self.tcn(x)                  # (batch, channels, seq_len)
        pooled = self.global_pool(tcn_out)     # (batch, channels, 1)
        pooled = pooled.squeeze(-1)            # (batch, channels)
        out = self.classifier(pooled)          # (batch, num_classes)
        return out
