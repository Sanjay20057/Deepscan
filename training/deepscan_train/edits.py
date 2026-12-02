"""Makes the "AI-edited" class from real photos.

There is no public dataset of Magnific / Photoshop / upscaler edits, so we make
our own: each real photo gets one or two local edits of the kinds people use.
This teaches the model what "a real photo that was touched" looks like.
These are stand-ins, not the exact tools; adding your own Magnific-upscaled
photos to data/extra/ai_edited makes the class better."""
from __future__ import annotations

import random

import cv2
import numpy as np


def _soft_mask(h, w, rng, kind="ellipse"):
    m = np.zeros((h, w), np.float32)
    if kind == "ellipse":
        cx, cy = int(w * rng.uniform(.3, .7)), int(h * rng.uniform(.25, .6))
        ax, ay = int(w * rng.uniform(.15, .35)), int(h * rng.uniform(.15, .35))
        cv2.ellipse(m, (cx, cy), (ax, ay), rng.uniform(0, 180), 0, 360, 1.0, -1)
    else:
        x0, y0 = int(w * rng.uniform(0, .6)), int(h * rng.uniform(0, .6))
        x1, y1 = x0 + int(w * rng.uniform(.2, .4)), y0 + int(h * rng.uniform(.2, .4))
        cv2.rectangle(m, (x0, y0), (min(w, x1), min(h, y1)), 1.0, -1)
    k = max(3, (min(h, w) // 12) | 1)
    return cv2.GaussianBlur(m, (k, k), 0)[..., None]


def upscale(img, rng):
    """Shrink then enlarge and sharpen: the smooth, crisp look of AI upscalers."""
    h, w = img.shape[:2]
    f = rng.uniform(2.0, 4.0)
    small = cv2.resize(img, (max(8, int(w / f)), max(8, int(h / f))), interpolation=cv2.INTER_AREA)
    up = cv2.resize(small, (w, h), interpolation=rng.choice([cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]))
    blur = cv2.GaussianBlur(up, (0, 0), rng.uniform(1.0, 2.0))
    return cv2.addWeighted(up, 1.0 + rng.uniform(.5, 1.2), blur, -rng.uniform(.5, 1.2), 0)


def retouch(img, rng):
    """Skin-smoothing "beauty" filter on part of the picture."""
    sm = cv2.bilateralFilter(img, 9, rng.uniform(40, 90), rng.uniform(5, 12))
    m = _soft_mask(*img.shape[:2], rng)
    return (img * (1 - m) + sm * m).astype(np.uint8)


def splice(img, donor, rng):
    """Paste a region from another photo with soft edges (Photoshop-style composite)."""
    h, w = img.shape[:2]
    donor = cv2.resize(donor, (w, h), interpolation=cv2.INTER_AREA)
    m = _soft_mask(h, w, rng, rng.choice(["ellipse", "rect"]))
    return (img * (1 - m) + donor * m).astype(np.uint8)


def inpaint(img, rng):
    """Remove random strokes and fill them in (content-aware fill / object removal)."""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for _ in range(rng.randint(1, 4)):
        p1 = (rng.randint(0, w - 1), rng.randint(0, h - 1))
        p2 = (min(w - 1, max(0, p1[0] + rng.randint(-w // 3, w // 3))), min(h - 1, max(0, p1[1] + rng.randint(-h // 3, h // 3))))
        cv2.line(mask, p1, p2, 255, rng.randint(max(3, w // 40), max(4, w // 15)))
    return cv2.inpaint(img, mask, 5, rng.choice([cv2.INPAINT_TELEA, cv2.INPAINT_NS]))


def relight(img, rng):
    """Local brightness/colour change, like AI relighting."""
    m = _soft_mask(*img.shape[:2], rng)
    gain = np.array([rng.uniform(.8, 1.35) for _ in range(3)], np.float32)
    out = img.astype(np.float32) * (1 - m) + np.clip(img.astype(np.float32) * gain, 0, 255) * m
    return out.astype(np.uint8)


def make_edited(img: np.ndarray, donor: np.ndarray, seed: int) -> np.ndarray:
    rng = random.Random(seed)
    ops = [upscale, retouch, inpaint, relight, "splice"]
    out = img
    for op in rng.sample(ops, rng.choice([1, 1, 2])):
        out = splice(out, donor, rng) if op == "splice" else op(out, rng)
    # Re-save as JPEG like an exported, edited photo.
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(80, 95)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else out
