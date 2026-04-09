from __future__ import annotations

from .constants import PIANO_KEY_COUNT

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover - dependency may not be installed yet
    torch = None
    nn = None


BaseModule = nn.Module if nn is not None else object


def require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError(
            "torch is not installed. Install project dependencies before running Stage 2 training."
        )


class Stage2Cnn(BaseModule):
    def __init__(self, output_dim: int = PIANO_KEY_COUNT) -> None:
        require_torch()
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(256, output_dim),
        )

    def forward(self, inputs: "torch.Tensor") -> "torch.Tensor":
        features = self.backbone(inputs)
        return self.head(features)


class Stage2CrnnMultiTask(BaseModule):
    def __init__(
        self,
        output_dim: int = PIANO_KEY_COUNT,
        hidden_size: int = 192,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        require_torch()
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2, 1)),
        )
        self.temporal = nn.GRU(
            input_size=128,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.active_head = nn.Linear(hidden_size * 2, output_dim)
        self.onset_head = nn.Linear(hidden_size * 2, output_dim)

    def forward(self, inputs: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
        features = self.cnn(inputs)
        features = features.mean(dim=2)
        features = features.transpose(1, 2)
        encoded, _ = self.temporal(features)
        encoded = self.dropout(encoded)
        active_logits = self.active_head(encoded)
        onset_logits = self.onset_head(encoded)
        return active_logits, onset_logits
