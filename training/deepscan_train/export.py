"""Exports the best checkpoint to ONNX plus the small JSON file the backend
reads. Copy both files into backend/models/ and restart the server."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .config import CLASSES, Config
from .evaluate import load


def export(cfg: Config, version: str = "3.0", log=print) -> tuple[Path, Path]:
    model, _ = load(cfg, torch.device("cpu"))
    model = model.float().eval()
    name = f"{cfg.model}_v{version.split('.')[0]}"
    onnx_path, meta_path = cfg.run_dir / f"{name}.onnx", cfg.run_dir / f"{name}.json"
    dummy = torch.randn(2, 3, cfg.image_size, cfg.image_size)
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17, dynamo=False)
    # Make sure ONNX gives the same answer as PyTorch.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = torch.randn(3, 3, cfg.image_size, cfg.image_size)
    ref = model(x).detach().numpy()
    got = sess.run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > 1e-2:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff}")
    tm = {}
    if (cfg.run_dir / "test_metrics.json").exists():
        t = json.loads((cfg.run_dir / "test_metrics.json").read_text())
        tm = {k: t[k] for k in ("acc_real_vs_fake", "acc_4class", "auc_real_vs_fake") if k in t}
    meta = {
        "file": onnx_path.name,
        "role": cfg.model,
        "version": version,
        "description": ("Our own two-branch CNN (RGB + noise), trained from scratch." if cfg.model == "scratch"
                        else f"{cfg.finetune_arch} fine-tuned for deepfake detection."),
        "input_size": cfg.image_size,
        "layout": "NCHW",
        "normalize": "imagenet",
        "output": "logits",
        "classes": list(CLASSES),
        "views": "both",
        "tiles": True,                               # also score native-resolution tiles (needs v3+ training)
        "tile_short_side": cfg.store_short_side,     # shrink to this short side first, like the training images
        "test_metrics": tm,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    log(f"Exported {onnx_path.name} ({onnx_path.stat().st_size / 1e6:.1f} MB) and {meta_path.name}; ONNX matches PyTorch (max diff {diff:.1e})")
    return onnx_path, meta_path
