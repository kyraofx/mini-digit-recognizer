"""Export the trained PyTorch model to ONNX so a browser can run it.

Run: python export_onnx.py
Writes docs/digit_cnn.onnx (the web page in docs/ loads it), then checks that
ONNX Runtime gives the same answers as PyTorch on real test digits.
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torchvision import datasets, transforms

from model import MNIST_MEAN, MNIST_STD, DigitCNN

MODEL_PATH = Path("models/digit_cnn.pt")
ONNX_PATH = Path("docs/digit_cnn.onnx")


def main():
    model = DigitCNN()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    # ONNX records the model by running one example input through it.
    example = torch.zeros(1, 1, 28, 28)
    ONNX_PATH.parent.mkdir(exist_ok=True)
    torch.onnx.export(
        model,
        (example,),
        str(ONNX_PATH),
        input_names=["image"],
        output_names=["scores"],
        dynamo=False,          # classic exporter: one self-contained file
        opset_version=17,
    )
    print(f"Wrote {ONNX_PATH} ({ONNX_PATH.stat().st_size / 1e6:.1f} MB)")

    # Check: same guesses from PyTorch and ONNX Runtime on 1,000 test digits.
    test_set = datasets.MNIST(
        "data", train=False, download=True,
        transform=transforms.Compose([transforms.ToTensor(), transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))]),
    )
    images = torch.stack([test_set[i][0] for i in range(1000)])
    session = ort.InferenceSession(str(ONNX_PATH))
    max_diff, same = 0.0, 0
    with torch.no_grad():
        for img in images:
            x = img.unsqueeze(0)
            torch_scores = model(x).numpy()
            onnx_scores = session.run(None, {"image": x.numpy()})[0]
            max_diff = max(max_diff, float(np.abs(torch_scores - onnx_scores).max()))
            same += int(torch_scores.argmax() == onnx_scores.argmax())
    print(f"Same guess on {same}/1000 test digits; largest score difference {max_diff:.2e}")


if __name__ == "__main__":
    main()
