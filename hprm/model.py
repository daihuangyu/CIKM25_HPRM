"""CNN and similarity preprocessing from the H-PRM experiments."""

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.nn import functional as F


class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1)
        self.conv5 = nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(128 * 7 * 3, 128)
        self.fc2 = nn.Linear(128, 2)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        x = F.max_pool2d(F.relu(self.conv4(x)), 2)
        x = F.relu(self.conv5(x)).flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def similarity(asr, hotword):
    """Return a normalized similarity matrix with ASR tokens along rows."""
    if asr.ndim != 2 or hotword.ndim != 2 or asr.shape[1] != hotword.shape[1]:
        raise ValueError("Expected two token-by-feature matrices with equal feature dimensions")
    cosines = F.cosine_similarity(asr[:, None, :], hotword[None, :, :], dim=2)
    return ((cosines + 1) / 2).clamp(0, 1)


def similarity_image(matrix, *, stretch=False):
    """Scale and center-pad a score matrix to the CNN's 120 by 60 input."""
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Expected a nonempty, finite similarity matrix")
    height, width = matrix.shape
    image = Image.fromarray((np.clip(matrix, 0, 1) * 255).astype(np.uint8))
    scale = min(120 / height, 60 / width)
    size = (60, 120) if stretch else (
        max(1, int(width * scale)), max(1, int(height * scale))
    )
    image = image.resize(size, Image.Resampling.BILINEAR)
    pad_w, pad_h = 60 - size[0], 120 - size[1]
    return ImageOps.expand(
        image, (pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2)
    )


def image_tensor(image):
    return torch.from_numpy(np.array(image)).unsqueeze(0).float() / 255


def load_model(path, device):
    model = SimpleCNN()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint))
    return model.to(device).eval()
