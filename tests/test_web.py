"""The web page's preprocessing (docs/preprocess.js) must match preprocess.py.

Skipped if Node.js isn't installed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from preprocess import to_mnist

ROOT = Path(__file__).resolve().parent.parent
JS = ROOT / "docs" / "preprocess.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def run_js(rgba: np.ndarray):
    script = f"""
    const {{ toMnist }} = require({json.dumps(str(JS))});
    const data = Uint8ClampedArray.from(JSON.parse(require("fs").readFileSync(0, "utf8")));
    const out = toMnist(data, {rgba.shape[1]}, {rgba.shape[0]});
    console.log(JSON.stringify(out ? Array.from(out) : null));
    """
    result = subprocess.run(["node", "-e", script], input=json.dumps(rgba.flatten().tolist()),
                            capture_output=True, text=True, check=True)
    out = json.loads(result.stdout)
    return None if out is None else np.array(out, dtype=np.float32).reshape(28, 28)


def canvas_with(shape_fn):
    gray = np.full((280, 280), 255, dtype=np.uint8)
    shape_fn(gray)
    return np.dstack([gray, gray, gray, np.full_like(gray, 255)])


def test_blank_canvas_is_null_in_js():
    assert run_js(canvas_with(lambda g: None)) is None


@pytest.mark.parametrize("draw", [
    lambda g: g.__setitem__((slice(40, 240), slice(130, 150)), 0),                       # a "1"
    lambda g: g.__setitem__((slice(10, 90), slice(10, 120)), 0),                         # off-center block
    lambda g: (g.__setitem__((slice(60, 80), slice(60, 220)), 0),
               g.__setitem__((slice(60, 250), slice(200, 220)), 0)),                    # a "7"
])
def test_js_matches_python(draw):
    rgba = canvas_with(draw)
    js = run_js(rgba)
    py = to_mnist(rgba)
    assert np.abs(js - py).mean() < 0.02
    assert np.abs(js - py).max() < 0.35
