// Turn a drawing into an MNIST-style 28x28 image: the JavaScript twin of preprocess.py.
// Pure math, no browser APIs, so the same file runs in the page and in Node for testing.

const INK_THRESHOLD = 30; // 0-255, after inverting: brighter than this counts as ink
const MNIST_MEAN = 0.1307;
const MNIST_STD = 0.3081;

// rgba: Uint8ClampedArray (width*height*4) from canvas getImageData. Returns Float32Array(784)
// with values 0-1 (white digit on black), or null if nothing is drawn.
function toMnist(rgba, width, height) {
  // 1. Grayscale, transparent = white paper.
  const gray = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const r = rgba[i * 4], g = rgba[i * 4 + 1], b = rgba[i * 4 + 2], a = rgba[i * 4 + 3] / 255;
    gray[i] = ((r + g + b) / 3) * a + 255 * (1 - a);
  }

  // 2. MNIST is white on black: flip if the paper is light.
  if (median(gray) > 127) {
    for (let i = 0; i < gray.length; i++) gray[i] = 255 - gray[i];
  }

  // 3. Find the ink.
  let top = height, bottom = -1, left = width, right = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      if (gray[y * width + x] > INK_THRESHOLD) {
        if (y < top) top = y;
        if (y > bottom) bottom = y;
        if (x < left) left = x;
        if (x > right) right = x;
      }
    }
  }
  if (bottom < 0) return null;
  const cropW = right - left + 1, cropH = bottom - top + 1;

  // 4. Shrink so the longer side is 20 pixels, keeping the shape.
  const scale = 20 / Math.max(cropW, cropH);
  const newW = Math.max(1, Math.round(cropW * scale));
  const newH = Math.max(1, Math.round(cropH * scale));
  const small = resizeArea(gray, width, left, top, cropW, cropH, newW, newH);

  // 5. Put it in a 28x28 black frame, then center by center of mass.
  let canvas = new Float32Array(784);
  const offY = Math.floor((28 - newH) / 2), offX = Math.floor((28 - newW) / 2);
  for (let y = 0; y < newH; y++) {
    for (let x = 0; x < newW; x++) canvas[(y + offY) * 28 + (x + offX)] = small[y * newW + x];
  }
  canvas = shiftToCenterOfMass(canvas);

  for (let i = 0; i < 784; i++) canvas[i] = Math.min(1, Math.max(0, canvas[i] / 255));
  return canvas;
}

// Area-average downscale: each output pixel is the average of the source pixels it covers.
function resizeArea(src, srcWidth, x0, y0, w, h, newW, newH) {
  const out = new Float32Array(newW * newH);
  const sx = w / newW, sy = h / newH;
  for (let oy = 0; oy < newH; oy++) {
    const yStart = oy * sy, yEnd = yStart + sy;
    for (let ox = 0; ox < newW; ox++) {
      const xStart = ox * sx, xEnd = xStart + sx;
      let sum = 0, area = 0;
      for (let y = Math.floor(yStart); y < Math.ceil(yEnd); y++) {
        const wy = Math.min(yEnd, y + 1) - Math.max(yStart, y);
        for (let x = Math.floor(xStart); x < Math.ceil(xEnd); x++) {
          const wx = Math.min(xEnd, x + 1) - Math.max(xStart, x);
          sum += src[(y0 + y) * srcWidth + (x0 + x)] * wx * wy;
          area += wx * wy;
        }
      }
      out[oy * newW + ox] = area ? sum / area : 0;
    }
  }
  return out;
}

function shiftToCenterOfMass(canvas) {
  let total = 0, cy = 0, cx = 0;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = canvas[y * 28 + x];
      total += v; cy += y * v; cx += x * v;
    }
  }
  if (total === 0) return canvas;
  const dy = Math.round(13.5 - cy / total), dx = Math.round(13.5 - cx / total);
  const out = new Float32Array(784);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const ny = y + dy, nx = x + dx;
      if (ny >= 0 && ny < 28 && nx >= 0 && nx < 28) out[ny * 28 + nx] = canvas[y * 28 + x];
    }
  }
  return out;
}

function median(values) {
  const sorted = Float32Array.from(values).sort();
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

// Normalize the same way as training: (pixel - mean) / std.
function normalize(pixels) {
  return Float32Array.from(pixels, (v) => (v - MNIST_MEAN) / MNIST_STD);
}

function softmax(scores) {
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

if (typeof module !== "undefined") module.exports = { toMnist, normalize, softmax };
