from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from model import MNIST_MEAN, MNIST_STD, DigitCNN
from preprocess import to_mnist

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "digit_cnn.pt"
DATA_DIR = ROOT / "data"


def blank_canvas(size=280):
    return np.full((size, size), 255, dtype=np.uint8)  # white paper


# --- model ---

def test_model_gives_ten_scores_per_image():
    model = DigitCNN()
    scores = model(torch.zeros(4, 1, 28, 28))
    assert scores.shape == (4, 10)


# --- preprocessing ---

def test_empty_canvas_returns_none():
    assert to_mnist(blank_canvas()) is None


def test_output_is_28x28_between_0_and_1():
    canvas = blank_canvas()
    canvas[100:180, 130:150] = 0  # a black "1"
    digit = to_mnist(canvas)
    assert digit.shape == (28, 28)
    assert 0 <= digit.min() and digit.max() <= 1


def test_dark_ink_on_light_paper_becomes_white_on_black():
    canvas = blank_canvas()
    canvas[100:180, 130:150] = 0
    digit = to_mnist(canvas)
    assert digit[0, 0] == 0          # corner is black background
    assert digit.max() > 0.9         # stroke is bright


def test_off_center_drawing_gets_centered():
    canvas = blank_canvas()
    canvas[10:60, 10:60] = 0  # a blob in the top-left corner
    digit = to_mnist(canvas)
    ys, xs = np.indices(digit.shape)
    center_y = (ys * digit).sum() / digit.sum()
    center_x = (xs * digit).sum() / digit.sum()
    assert abs(center_y - 13.5) <= 1 and abs(center_x - 13.5) <= 1


def test_digit_fits_in_20_pixels():
    canvas = blank_canvas()
    canvas[20:260, 120:160] = 0  # tall thin stroke
    digit = to_mnist(canvas)
    rows = np.where((digit > 0.1).any(axis=1))[0]
    assert rows[-1] - rows[0] + 1 <= 21


def test_transparent_rgba_canvas_works():
    rgba = np.zeros((280, 280, 4), dtype=np.uint8)  # fully transparent = empty
    assert to_mnist(rgba) is None
    rgba[100:180, 130:150] = [0, 0, 0, 255]  # opaque black stroke
    assert to_mnist(rgba) is not None


# --- the whole pipeline on "drawings" made from real test digits ---

@pytest.mark.skipif(not MODEL_PATH.exists() or not (DATA_DIR / "MNIST").exists(),
                    reason="needs a trained model and the MNIST data (run train.py)")
def test_pipeline_reads_fake_drawings_of_every_digit():
    """Turn MNIST test digits into what the page would send: 280x280, dark on white,
    off-center, much bigger. Then check preprocessing + model still read them."""
    from torchvision import datasets

    test_set = datasets.MNIST(str(DATA_DIR), train=False, download=False)
    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    rng = np.random.default_rng(0)
    correct = total = 0
    seen_digits = set()
    for i in range(500):
        image, label = test_set[i]
        big = image.resize((200, 200), Image.LANCZOS)
        canvas = Image.new("L", (280, 280), 0)
        canvas.paste(big, (int(rng.integers(0, 81)), int(rng.integers(0, 81))))
        drawing = 255 - np.asarray(canvas)  # dark ink on white paper

        digit = to_mnist(drawing)
        x = ((torch.from_numpy(digit).float() - MNIST_MEAN) / MNIST_STD).reshape(1, 1, 28, 28)
        with torch.no_grad():
            guess = model(x).argmax(dim=1).item()
        correct += guess == label
        total += 1
        seen_digits.add(label)

    assert seen_digits == set(range(10))
    assert correct / total >= 0.97, f"only {correct}/{total} right"
