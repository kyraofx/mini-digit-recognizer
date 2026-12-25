"""The CNN: two convolution blocks that find shapes, then a classifier that picks a digit."""

import torch
from torch import nn

# MNIST's average pixel value and spread (0-1 scale). Every input is normalized with these,
# in training and in the app, so the model always sees numbers on the same scale.
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        # Input: 1 x 28 x 28 (one grayscale channel)
        self.features = nn.Sequential(
            # Block 1: 32 small 3x3 filters slide over the image -> 32 maps of edges and strokes
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # -> 32 x 28 x 28
            nn.ReLU(),
            nn.MaxPool2d(2),  # keep the strongest signal in each 2x2 -> 32 x 14 x 14
            # Block 2: 64 filters combine those strokes into curves, loops, corners
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # -> 64 x 14 x 14
            nn.ReLU(),
            nn.MaxPool2d(2),  # -> 64 x 7 x 7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),  # 64 * 7 * 7 = 3136 numbers in a row
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # randomly switch off 30% during training so it can't memorize
            nn.Linear(128, 10),  # one score per digit 0-9
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def pick_device() -> torch.device:
    """Use the Mac GPU (MPS) if there is one, otherwise the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
