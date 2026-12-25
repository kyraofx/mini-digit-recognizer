# Digit Recognizer

A convolutional neural network, written in PyTorch and trained on MNIST, that reads digits you draw. The live page runs the model in your browser.

*Part of [Workshop](https://github.com/kyraofx/workshop) — a collection of hands-on technical learning projects.*

**Category:** Deep Learning  
**Learning Focus:** CNNs, the PyTorch training loop, and shipping a model to the browser with ONNX  
**Created:** December, 2026  
**Status:** Completed  
**Availability:** [Live Demo](https://kyraofx.github.io/mini-digit-recognizer/)

## Overview

My first hands-on deep-learning project. I wanted to see what happens inside a training loop instead of calling a library that hides it. The model learns from 60,000 handwritten digits. A drawing page shows the model's top guesses, plus the 28×28 image the model actually receives. Locally it's a Gradio app; the live version exports the model to ONNX and runs it in the browser, so it's free to host and needs no server.

## Features

- CNN that reaches ~99% accuracy on the MNIST test set
- Draw-a-digit page with the model's top three guesses
- Live version that runs entirely in the browser (no server)
- Preview of the 28×28 image the model sees
- Preprocessing that makes drawings match MNIST
- Saved picture of the test digits the model got wrong
- Dataset explorer that prints the raw pixels

## Technologies

- Python
- PyTorch and torchvision
- Gradio
- ONNX and ONNX Runtime Web
- JavaScript, HTML, and CSS
- NumPy and Pillow
- pytest
- GitHub Pages

## How It Works

1. **Data:** MNIST has 70,000 grayscale images, 28×28 pixels each, every one labeled 0–9. 60,000 are for training and 10,000 for testing.
2. **Model:** two convolution blocks find strokes, then curves and loops. A small classifier turns those into 10 scores, one per digit.
3. **Training:** for each batch the model guesses, the loss measures how wrong it was, backpropagation works out each weight's share of the error, and the Adam optimizer adjusts the weights. Training digits get small random turns and shifts so the model copes with messy handwriting.
4. **Testing:** after each epoch the model is scored on the 10,000 test images, which it never trains on.
5. **Preprocessing:** MNIST digits are white on black, fit in a 20×20 box, and sit in the center of a 28×28 frame. A drawing is none of those, so the app flips the colors, crops to the ink, scales it to 20 pixels, and centers it before the model sees it. Without this step, accuracy on drawings drops even though the test score stays high (distribution shift).
6. **Guess:** the model's scores become probabilities, and the page shows the top three.
7. **Shipping:** `export_onnx.py` saves the trained model as an ONNX file. The live page loads it with ONNX Runtime Web and runs it on the visitor's device. The preprocessing is rewritten in JavaScript, and a test checks it matches the Python version.

## Project Structure

- `explore.py` — Prints the dataset: counts per digit and one image as raw numbers
- `model.py` — The CNN, the normalization values, and device selection (Mac GPU, CUDA, or CPU)
- `train.py` — Training loop, test scoring, saved weights, and the mistakes picture
- `preprocess.py` — Turns a drawing into an MNIST-style 28×28 image
- `app.py` — The Gradio drawing page (local)
- `export_onnx.py` — Exports the model to ONNX and checks it gives the same answers as PyTorch
- `docs/` — The live page: `index.html`, `preprocess.js`, and `digit_cnn.onnx` (served by GitHub Pages)
- `models/digit_cnn.pt` — Trained weights, so the app runs without training
- `tests/test_digits.py` — Model, preprocessing, and full-pipeline tests
- `tests/test_web.py` — Checks the JavaScript preprocessing matches the Python version

## How to Run

Try the [live demo](https://kyraofx.github.io/mini-digit-recognizer/), or run it locally:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py            # open http://127.0.0.1:7860
```

To retrain (downloads MNIST, about 50 MB, then 5 epochs in about 30 seconds on an Apple-silicon GPU):

```bash
python explore.py
python train.py
python export_onnx.py    # refresh the model the live page uses
```

## Testing & Results

| Check | Result |
|---|---|
| Test accuracy after 5 epochs | 98.89% (111 wrong of 10,000); best epoch 99.04% |
| Most common mistake | 2 read as 7 |
| 500 test digits redrawn big, off-center, dark on white, through the app | 496 correct |
| Hand-drawn digits 0–9 on the page | Read correctly in my own testing |
| Same 500 drawings through the browser version (JavaScript preprocessing + ONNX) | 496 correct |
| ONNX vs PyTorch on 1,000 test digits | Same guess on all 1,000 |
| Empty canvas | No guess |
| Preprocessing: color flip, centering, 20-pixel fit, transparent canvas | Pass |

`pytest` runs 12 tests. The full-pipeline test needs the MNIST data and is skipped until `train.py` has run; the web tests need Node.js.

**Limitations:** it reads one digit at a time and expects it drawn large. It was trained only on MNIST-style digits, so unusual handwriting styles can still fool it.

---

### About Workshop

Workshop is my personal collection of small technical projects created to explore technologies through hands-on learning and experimentation.

Projects are intentionally limited in scope. They may be deployed, run locally, remain experimental, or be unfinished. They are not intended for production use or active maintenance.
