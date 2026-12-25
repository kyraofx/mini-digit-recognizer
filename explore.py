"""Look at MNIST before any model touches it.

Downloads the dataset (about 50 MB, once) into data/ and prints:
- how many images there are and their shape
- how many of each digit
- one image as raw numbers, then as a picture made of characters
"""

from collections import Counter

import numpy as np
from torchvision import datasets

train = datasets.MNIST("data", train=True, download=True)
test = datasets.MNIST("data", train=False, download=True)

print(f"Training images: {len(train)}")
print(f"Test images:     {len(test)}")

image, label = train[0]  # a PIL image and an int
pixels = np.array(image).flatten().tolist()
print(f"Image size: {image.size} = {len(pixels)} pixels, values 0-255")
print(f"Label of the first image: {label}")

counts = Counter(int(y) for y in train.targets)
print("Images per digit:", dict(sorted(counts.items())))

print("\nThe first image as numbers (rows 4-23, every pixel):")
for row in range(4, 24):
    print(" ".join(f"{pixels[row * 28 + col]:3d}" for col in range(28)))

print("\nThe same image, drawn with characters:")
shades = " .:-=+*#%@"
for row in range(28):
    line = ""
    for col in range(28):
        value = pixels[row * 28 + col]
        line += shades[value * (len(shades) - 1) // 255] * 2
    print(line)
