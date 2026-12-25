"""Train the CNN on MNIST, test it, save the weights and the digits it got wrong.

Run: python train.py            (5 epochs)
     python train.py --epochs 2
"""

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from model import MNIST_MEAN, MNIST_STD, DigitCNN, pick_device

MODEL_PATH = Path("models/digit_cnn.pt")
MISTAKES_PATH = Path("mistakes.png")
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
SEED = 0

normalize = transforms.Normalize((MNIST_MEAN,), (MNIST_STD,))

# Training images get small random shifts, turns and size changes ("augmentation").
# Drawings on the page are never as neat as MNIST, so the model practices on messier digits.
train_transform = transforms.Compose([
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ToTensor(),  # PIL image 0-255 -> tensor 0-1, shape 1 x 28 x 28
    normalize,
])
# Test images stay untouched: we want an honest score.
test_transform = transforms.Compose([transforms.ToTensor(), normalize])


def train_one_epoch(model, loader, loss_fn, optimizer, device) -> float:
    model.train()  # dropout on
    total_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        scores = model(images)            # 1. forward: guess
        loss = loss_fn(scores, labels)    # 2. how wrong was the guess?
        optimizer.zero_grad()             # 3. clear last batch's gradients
        loss.backward()                   # 4. backpropagation: blame each weight
        optimizer.step()                  # 5. nudge the weights
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


@torch.no_grad()  # no learning during testing
def evaluate(model, loader, device):
    model.eval()  # dropout off
    correct = 0
    wrong_images, wrong_guesses, wrong_labels = [], [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        guesses = model(images).argmax(dim=1)
        correct += (guesses == labels).sum().item()
        missed = guesses != labels
        wrong_images.append(images[missed].cpu())
        wrong_guesses.append(guesses[missed].cpu())
        wrong_labels.append(labels[missed].cpu())
    accuracy = correct / len(loader.dataset)
    return accuracy, torch.cat(wrong_images), torch.cat(wrong_guesses), torch.cat(wrong_labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = pick_device()
    print(f"Device: {device}")

    train_set = datasets.MNIST("data", train=True, download=True, transform=train_transform)
    test_set = datasets.MNIST("data", train=False, download=True, transform=test_transform)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=1000)

    model = DigitCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model has {n_params:,} weights to learn")

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        accuracy, *_ = evaluate(model, test_loader, device)
        print(f"Epoch {epoch}: loss {loss:.4f}, test accuracy {accuracy:.2%} ({time.time() - start:.0f}s)")

    accuracy, wrong, guesses, labels = evaluate(model, test_loader, device)
    print(f"\nFinal test accuracy: {accuracy:.2%} — wrong on {len(wrong)} of {len(test_set)} test images")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"Saved weights to {MODEL_PATH}")

    # Save up to 64 mistakes as one picture, and list what it guessed for each.
    if len(wrong):
        shown = wrong[:64] * MNIST_STD + MNIST_MEAN  # undo normalization so they look normal
        save_image(shown, MISTAKES_PATH, nrow=8, padding=2)
        pairs = [f"{int(t)}->{int(g)}" for t, g in zip(labels[:64], guesses[:64])]
        print(f"Saved {len(shown)} mistakes to {MISTAKES_PATH} (read left to right, top to bottom; true->guess):")
        for row in range(0, len(pairs), 8):
            print("  " + "  ".join(pairs[row:row + 8]))


if __name__ == "__main__":
    main()
