"""Checks that the shrunk (int8) models are as accurate as the full ones,
on your own test set. Put the numbers in your report.

    python tools/compare_int8.py --data training/data/test --full backend/models --small web_models

The test folder has one sub-folder per class: real, face_swap, ai_edited, ai_generated.
Uses the whole picture only (no tiles or face crop), so it is quick; the same
check on both models makes the comparison fair.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

CLASSES = ["real", "face_swap", "ai_edited", "ai_generated"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def prep(path: Path, size: int) -> np.ndarray | None:
    img = cv2.imread(str(path))
    if img is None:
        return None
    img = cv2.resize(img[:, :, ::-1], (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return ((img - MEAN) / STD).transpose(2, 0, 1)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--full", default="backend/models")
    ap.add_argument("--small", default="web_models")
    ap.add_argument("--per-class", type=int, default=1000, help="images per class (0 = all)")
    args = ap.parse_args()

    small = json.loads((Path(args.small) / "models.json").read_text())
    items = []
    for ci, c in enumerate(CLASSES):
        files = sorted(p for p in (Path(args.data) / c).glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
        if args.per_class:
            files = files[: args.per_class]
        items += [(p, ci) for p in files]
    print(f"{len(items)} test images")

    for f in small["files"]:
        if "meta" not in f:
            continue
        role, meta = f["id"], f["meta"]
        full_meta = json.loads(sorted(Path(args.full).glob(f"{role}_v*.json"))[-1].read_text())
        a = ort.InferenceSession(str(Path(args.full) / full_meta["file"]))
        b = ort.InferenceSession(str(Path(args.small) / f["file"]))
        name = a.get_inputs()[0].name
        ok_a = ok_b = rf_a = rf_b = agree = n = 0
        diffs = []
        for i in range(0, len(items), 32):
            batch = [(prep(p, meta["input_size"]), y) for p, y in items[i:i + 32]]
            batch = [(x, y) for x, y in batch if x is not None]
            if not batch:
                continue
            x = np.stack([x for x, _ in batch])
            y = np.array([y for _, y in batch])
            pa = softmax(a.run(None, {name: x})[0])
            pb = softmax(b.run(None, {name: x})[0])
            ok_a += (pa.argmax(1) == y).sum(); ok_b += (pb.argmax(1) == y).sum()
            rf_a += ((pa[:, 0] < 0.5) == (y > 0)).sum(); rf_b += ((pb[:, 0] < 0.5) == (y > 0)).sum()
            agree += (pa.argmax(1) == pb.argmax(1)).sum()
            diffs += list(np.abs(pa - pb).max(1))
            n += len(y)
            print(f"\r  {role}: {n}/{len(items)}", end="")
        print(f"\n{role}:")
        print(f"  4-class accuracy   full {ok_a / n:.2%}   int8 {ok_b / n:.2%}")
        print(f"  real-vs-fake       full {rf_a / n:.2%}   int8 {rf_b / n:.2%}")
        print(f"  same answer        {agree / n:.2%}   average score change {np.mean(diffs):.2%}")


if __name__ == "__main__":
    main()
