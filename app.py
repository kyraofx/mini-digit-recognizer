"""Draw a digit, the model guesses it.

Run: python app.py   then open the address it prints (http://127.0.0.1:7860).
Needs models/digit_cnn.pt (run train.py first if it's missing).
"""

from pathlib import Path

import gradio as gr
import numpy as np
import torch

from model import MNIST_MEAN, MNIST_STD, DigitCNN
from preprocess import to_mnist

MODEL_PATH = Path("models/digit_cnn.pt")


def load_model() -> DigitCNN:
    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained model at {MODEL_PATH}. Run: python train.py")
    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()  # dropout off
    return model


model = load_model()


@torch.no_grad()
def predict(drawing):
    """Gradio gives a dict (background, layers, composite). Return guesses + what the model saw."""
    if drawing is None:
        return {}, None
    image = drawing["composite"] if isinstance(drawing, dict) else drawing
    if image is None:
        return {}, None

    digit = to_mnist(image)
    if digit is None:  # empty canvas
        return {}, None

    tensor = torch.from_numpy(digit).float()
    tensor = ((tensor - MNIST_MEAN) / MNIST_STD).reshape(1, 1, 28, 28)
    probabilities = torch.softmax(model(tensor), dim=1)[0]

    guesses = {str(d): float(probabilities[d]) for d in range(10)}
    # Blow the 28x28 up so you can see it: this is exactly what the model got.
    seen = (np.kron(digit, np.ones((8, 8))) * 255).astype(np.uint8)
    return guesses, seen


with gr.Blocks(title="Digit Recognizer") as demo:
    gr.Markdown("# Digit Recognizer\nDraw one digit (0-9), big and in the middle. Clear the canvas between digits.")
    with gr.Row():
        canvas = gr.Sketchpad(
            canvas_size=(280, 280),
            brush=gr.Brush(default_size=18, colors=["#000000"], color_mode="fixed"),
            type="numpy",
            layers=False,
            label="Draw here",
        )
        with gr.Column():
            guesses = gr.Label(num_top_classes=3, label="Model's guess")
            seen = gr.Image(label="What the model sees (28x28)", height=224, width=224)
    canvas.change(predict, inputs=canvas, outputs=[guesses, seen])


if __name__ == "__main__":
    demo.launch()
