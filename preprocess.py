"""Turn a drawing into something that looks like MNIST.

MNIST digits are white on black, fit in a 20x20 box, and sit in the middle of a 28x28 frame
by their center of mass. A drawing from the page is none of those, so the model would be
guessing on data it never saw (distribution shift). These steps make the drawing match.
"""

import math

import numpy as np
from PIL import Image

INK_THRESHOLD = 30  # pixels brighter than this (0-255, after inverting) count as ink


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Any drawing (grayscale, RGB or RGBA) -> one 0-255 channel, dark ink on light paper."""
    image = np.asarray(image)
    if image.ndim == 2:
        return image.astype(np.float32)
    rgb = image[..., :3].astype(np.float32)
    gray = rgb.mean(axis=2)
    if image.shape[2] == 4:
        # Transparent pixels are empty paper: put the drawing on white.
        alpha = image[..., 3].astype(np.float32) / 255
        gray = gray * alpha + 255 * (1 - alpha)
    return gray


def to_mnist(image: np.ndarray) -> np.ndarray | None:
    """Return a 28x28 float array (0-1, white digit on black), or None if nothing is drawn."""
    gray = to_grayscale(image)

    # 1. MNIST is white on black. If the paper is light, flip it.
    if np.median(gray) > 127:
        gray = 255 - gray

    # 2. Find where the ink is. No ink = empty canvas.
    ink = gray > INK_THRESHOLD
    if not ink.any():
        return None
    rows = np.where(ink.any(axis=1))[0]
    cols = np.where(ink.any(axis=0))[0]
    digit = gray[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # 3. Shrink so the longer side is 20 pixels, keeping the shape (a 1 stays thin).
    height, width = digit.shape
    scale = 20 / max(height, width)
    new_size = (max(1, math.floor(width * scale + 0.5)), max(1, math.floor(height * scale + 0.5)))
    small = Image.fromarray(digit.astype(np.uint8)).resize(new_size, Image.LANCZOS)
    small = np.asarray(small, dtype=np.float32)

    # 4. Put it in a 28x28 black frame, centered by its center of mass (like MNIST).
    canvas = np.zeros((28, 28), dtype=np.float32)
    top = (28 - small.shape[0]) // 2
    left = (28 - small.shape[1]) // 2
    canvas[top:top + small.shape[0], left:left + small.shape[1]] = small
    canvas = shift_to_center_of_mass(canvas)

    return np.clip(canvas / 255, 0, 1)


def shift_to_center_of_mass(canvas: np.ndarray) -> np.ndarray:
    total = canvas.sum()
    if total == 0:
        return canvas
    ys, xs = np.indices(canvas.shape)
    center_y = (ys * canvas).sum() / total
    center_x = (xs * canvas).sum() / total
    # Round halves up (like JavaScript's Math.round) so the web page matches exactly.
    dy = math.floor(13.5 - center_y + 0.5)
    dx = math.floor(13.5 - center_x + 0.5)
    shifted = np.zeros_like(canvas)
    src_y = slice(max(0, -dy), min(28, 28 - dy))
    dst_y = slice(max(0, dy), min(28, 28 + dy))
    src_x = slice(max(0, -dx), min(28, 28 - dx))
    dst_x = slice(max(0, dx), min(28, 28 + dx))
    shifted[dst_y, dst_x] = canvas[src_y, src_x]
    return shifted
