import torch
import torch.nn as nn

# CNN feature extractor
class CNNFeature(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.features(x)

# CNN + LSTM final model
class CNN_LSTM(nn.Module):
    def __init__(self, feature_dim=256, hidden_dim=128, seq_len=16):
        super().__init__()
        self.cnn = CNNFeature()

        self.fc = nn.Linear(128 * 32 * 32, feature_dim)

        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.out = nn.Linear(hidden_dim, 2)  # good/bad

    def forward(self, x):  # x: (B, T, C, H, W)
        B, T, C, H, W = x.size()

        features = []
        for t in range(T):
            f = self.cnn(x[:, t])  # (B, 128, 32, 32)
            f = f.view(f.size(0), -1)
            f = self.fc(f)         # (B, 256)
            features.append(f)

        feature_seq = torch.stack(features, dim=1)  # (B, T, 256)

        lstm_out, _ = self.lstm(feature_seq)
        last_output = lstm_out[:, -1]  # 마지막 프레임 기반 분류

        return self.out(last_output)
