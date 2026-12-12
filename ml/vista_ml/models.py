"""Distinct spatial/recurrent and spatiotemporal architectures."""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class CNNLSTM(nn.Module):
    def __init__(self, hidden_size=128, layers=1, dropout=0.3, pretrained=False):
        super().__init__()
        backbone = mobilenet_v3_small(
            weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        )
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.temporal = nn.LSTM(
            576,
            hidden_size,
            layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def freeze_backbone(self, freeze=True):
        for parameter in self.features.parameters():
            parameter.requires_grad_(not freeze)

    def forward(self, x):
        return self.forward_features(self.extract_features(x))

    def extract_features(self, x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise ValueError("Expected [B,T,3,H,W]")
        batch, frames, channels, height, width = x.shape
        features = self.pool(self.features(x.reshape(-1, channels, height, width)))
        return features.reshape(batch, frames, -1)

    def forward_features(self, features):
        sequence, _ = self.temporal(features)
        return self.head(sequence[:, -1]).squeeze(-1)


class R3D18(nn.Module):
    """Residual 3D backbone and binary transfer head; not the compact C3D."""

    def __init__(self):
        super().__init__()
        from torchvision.models.video import r3d_18

        self.backbone = r3d_18(weights=None)
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
        )

    def extract_features(self, x):
        if x.ndim != 5 or x.shape[2] != 3:
            raise ValueError("Expected [B,T,3,H,W]")
        return self.backbone(x.transpose(1, 2))

    def forward_features(self, features):
        return self.head(features).squeeze(-1)

    def forward(self, x):
        return self.forward_features(self.extract_features(x))


class CNNLSTMRegularized(CNNLSTM):
    """Small recurrent head with train-only feature normalization and temporal pooling."""

    def __init__(self):
        super().__init__(hidden_size=32, dropout=0.5)
        self.register_buffer("feature_mean", torch.zeros(576))
        self.register_buffer("feature_std", torch.ones(576))
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(64, 1))
        self.freeze_backbone(True)

    def forward_features(self, features):
        sequence, _ = self.temporal((features - self.feature_mean) / self.feature_std)
        return self.head(
            torch.cat([sequence.mean(dim=1), sequence[:, -1]], dim=1)
        ).squeeze(-1)


class R3DLinear(R3D18):
    """Frozen residual 3D representation and standardized L2 logistic head."""

    def __init__(self):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(512))
        self.register_buffer("feature_std", torch.ones(512))
        self.head = nn.Linear(512, 1)

    def forward_features(self, features):
        return self.head((features - self.feature_mean) / self.feature_std).squeeze(-1)


class C3D(nn.Module):
    """Compact C3D variant for the available 4 GiB device, trained from scratch."""

    def __init__(self, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(128, 128, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, x):
        if x.ndim != 5 or x.shape[2] != 3 or x.shape[1] < 4:
            raise ValueError("Expected [B,T>=4,3,H,W]")
        return self.head(self.features(x.transpose(1, 2))).squeeze(-1)


def build_model(architecture: str, **kwargs):
    if architecture == "cnn_lstm":
        return CNNLSTM(**kwargs)
    if architecture == "c3d":
        return C3D(**kwargs)
    if architecture == "r3d_18":
        return R3D18(**kwargs)
    if architecture == "cnn_lstm_regularized":
        return CNNLSTMRegularized(**kwargs)
    if architecture == "r3d_linear":
        return R3DLinear(**kwargs)
    raise ValueError(f"Unknown architecture: {architecture}")


def seed_everything(seed=42):
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
