"""Finds the best mix of the two models on the validation set and writes
ensemble.json for the backend.

    python -m deepscan_train.ensemble path/to/scratch/val_logits.npz path/to/finetuned/val_logits.npz

Needs only numpy, so you can run it on your laptop after downloading both
files from the two Google Drives."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def best_weights(scratch_npz: Path, finetuned_npz: Path, out: Path | None = None, log=print, min_common: int = 100) -> dict:
    a, b = np.load(scratch_npz, allow_pickle=True), np.load(finetuned_npz, allow_pickle=True)
    # Line the two up by image path (the two Colab accounts may have slightly different data).
    ia = {p: i for i, p in enumerate(a["paths"])}
    common = [(ia[p], j) for j, p in enumerate(b["paths"]) if p in ia]
    if len(common) < min_common:
        raise SystemExit(f"Only {len(common)} validation images in common; prepare the data the same way in both accounts.")
    ai, bj = map(np.array, zip(*common))
    pa, pb, y = _softmax(a["logits"][ai]), _softmax(b["logits"][bj]), a["labels"][ai]
    rows = []
    for w in np.round(np.arange(0, 1.0001, 0.05), 2):
        p = w * pa + (1 - w) * pb
        acc2 = float(((1 - p[:, 0] >= .5) == (y != 0)).mean())
        acc4 = float((p.argmax(1) == y).mean())
        rows.append((acc2 + .25 * acc4, w, acc2, acc4))
    _, w, acc2, acc4 = max(rows)
    only_a = [r for r in rows if r[1] == 1.0][0]
    only_b = [r for r in rows if r[1] == 0.0][0]
    log(f"scratch only:    real-vs-fake {only_a[2] * 100:.2f}%   4-class {only_a[3] * 100:.2f}%")
    log(f"fine-tuned only: real-vs-fake {only_b[2] * 100:.2f}%   4-class {only_b[3] * 100:.2f}%")
    log(f"best ensemble:   scratch weight {w:.2f} -> real-vs-fake {acc2 * 100:.2f}%   4-class {acc4 * 100:.2f}%  ({len(common)} images)")
    result = {"weights": {"scratch": float(w), "finetuned": float(round(1 - w, 2))},
              "validation": {"acc_real_vs_fake": acc2, "acc_4class": acc4, "images": len(common)}}
    if out:
        Path(out).write_text(json.dumps(result, indent=2))
        log(f"Wrote {out}")
    return result


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    best_weights(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else Path("ensemble.json"))
