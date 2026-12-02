"""Invisible pixel watermarks that can be read without any company's API.

These live in the pixels, so renaming the file or stripping its metadata
doesn't remove them (heavy JPEG compression or resizing can).

* Stable Diffusion 1.x (official scripts) and SDXL (diffusers, Stability API):
  the open "invisible-watermark" DWT method. We re-implement the decoder here
  with numpy so the server doesn't need PyTorch.

Not readable here: Google SynthID (only Google's own detector can read it),
and tools that add no public watermark (Midjourney, Magnific, Higgsfield, ...).
Those are left to the trained models.
"""
from __future__ import annotations

import cv2
import numpy as np

_SDXL_BITS = [int(b) for b in bin(0b101100111110110010010000011110111011000110011110)[2:]]
_SD1_BITS = [int(b) for byte in b"StableDiffusionV1" for b in f"{byte:08b}"]
_MARKS = [("Stable Diffusion XL watermark", _SDXL_BITS), ("Stable Diffusion watermark", _SD1_BITS)]
_SCALE, _BLOCK = 36.0, 4


def _haar_ll(ch: np.ndarray) -> np.ndarray:
    """Approximation band of a one-level Haar wavelet transform (same as pywt 'haar')."""
    a = ch[0::2, 0::2] + ch[0::2, 1::2] + ch[1::2, 0::2] + ch[1::2, 1::2]
    return a / 2.0


def _block_bits(bgr: np.ndarray) -> np.ndarray:
    """One bit per 4x4 block of the U channel's wavelet band, in reading order."""
    h, w = bgr.shape[:2]
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV).astype(np.float64)
    u = yuv[: h // 4 * 4, : w // 4 * 4, 1]
    ll = _haar_ll(u)
    r, c = ll.shape[0] // _BLOCK, ll.shape[1] // _BLOCK
    blocks = ll[: r * _BLOCK, : c * _BLOCK].reshape(r, _BLOCK, c, _BLOCK).transpose(0, 2, 1, 3).reshape(-1, 16)
    rest = np.abs(blocks[:, 1:])
    pos = rest.argmax(axis=1)
    val = rest[np.arange(len(rest)), pos]
    return (np.mod(val, _SCALE) > 0.5 * _SCALE).astype(np.float64)


def _decode(bits: np.ndarray, length: int) -> np.ndarray:
    n = len(bits) // length * length
    if n == 0:
        return np.zeros(length)
    return (bits[:n].reshape(-1, length).mean(axis=0) * 255 > 127).astype(int)


def check(rgb: np.ndarray) -> list[dict]:
    """Returns the watermarks found, e.g. [{"name": ..., "match": 0.98}]."""
    h, w = rgb.shape[:2]
    if h * w < 256 * 256:
        return []
    found = []
    # The SD scripts encode BGR; diffusers (SDXL) passes RGB in the same slot. Try both.
    for img in (rgb[:, :, ::-1], rgb):
        bits = _block_bits(np.ascontiguousarray(img))
        for name, target in _MARKS:
            got = _decode(bits, len(target))
            match = float((got == np.array(target)).mean())
            # Chance agreement is about 50 %; 90 %+ over 48-136 bits does not happen by accident.
            if match >= 0.9 and not any(f["name"] == name for f in found):
                found.append({"name": name, "match": round(match, 3)})
    return found
