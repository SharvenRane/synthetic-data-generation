"""A small CNN and training loop used to check that the synthetic factors are
learnable.

The classifier here is intentionally tiny.  Its job is not to be a strong model
but to confirm that a chosen generative factor carries enough signal for a
model to recover it well above chance on held out images.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class TinyClassifier(nn.Module):
    """Two convolution blocks followed by an adaptive pool and a linear head.

    The pooled spatial map is kept at 4x4 rather than collapsed to a single
    vector.  Color and texture are recoverable from channel statistics alone,
    but shape depends on spatial arrangement, so retaining a small spatial grid
    before the head lets the same architecture learn all three target factors.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        width: int = 16,
        pool: int = 4,
    ):
        super().__init__()
        self.pool = pool
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(width, width * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(pool),
        )
        self.head = nn.Linear(width * 2 * pool * pool, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = torch.flatten(z, 1)
        return self.head(z)


def _to_loader(
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    x = torch.from_numpy(np.asarray(images, dtype=np.float32))
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)


def train_classifier(
    images: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 0,
    device: str = "cpu",
) -> TinyClassifier:
    """Train :class:`TinyClassifier` on the given images and labels."""
    torch.manual_seed(seed)
    model = TinyClassifier(num_classes=num_classes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = _to_loader(images, labels, batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad()
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def evaluate(
    model: TinyClassifier,
    images: np.ndarray,
    labels: np.ndarray,
    batch_size: int = 64,
    device: str = "cpu",
) -> Tuple[float, np.ndarray]:
    """Return accuracy and the predicted labels on the given data."""
    model.eval()
    loader = _to_loader(images, labels, batch_size, shuffle=False)
    preds = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.append(logits.argmax(dim=1).cpu().numpy())
    pred = np.concatenate(preds) if preds else np.array([], dtype=np.int64)
    acc = float((pred == np.asarray(labels)).mean()) if pred.size else 0.0
    return acc, pred
