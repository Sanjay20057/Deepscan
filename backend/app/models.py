"""Loads every detection model described by a *.json file in backend/models
and runs it with ONNX Runtime.

Each model is described by a small JSON file next to its .onnx file. That file
says how to prepare the pixels (size, layout, normalisation) and how to read
the output, so a wrong scale or a flipped label can never happen silently again
(the two bugs that broke the old backend).
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .config import MODELS_DIR

log = logging.getLogger("deepscan.models")

# Every model's output is turned into these four probabilities.
CLASSES = ["real", "face_swap", "ai_edited", "ai_generated"]

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class DetectionModel:
    name: str
    role: str                  # "scratch" or "finetuned"
    version: str
    description: str
    input_size: int
    layout: str                # "NCHW" (PyTorch export) or "NHWC" (Keras export)
    normalize: str             # "imagenet", "zero_one" or "minus_one_one"
    output: str                # "softmax", "logits" or "sigmoid_fake"
    classes: list[str]
    views: str                 # "both" = full image + face crop, "full" = full image only
    session: ort.InferenceSession = field(repr=False)
    test_metrics: dict = field(default_factory=dict)
    tiles: bool = False        # v3+: also score native-resolution tiles
    tile_short_side: int = 512 # shrink to this short side before cutting tiles (matches training)

    @property
    def multiclass(self) -> bool:
        return self.output != "sigmoid_fake"

    def _prepare(self, images: list[np.ndarray]) -> np.ndarray:
        s = self.input_size
        batch = np.stack([cv2.resize(im, (s, s), interpolation=cv2.INTER_AREA) for im in images]).astype(np.float32) / 255.0
        if self.normalize == "imagenet":
            batch = (batch - _IMAGENET_MEAN) / _IMAGENET_STD
        elif self.normalize == "minus_one_one":
            batch = batch * 2.0 - 1.0
        if self.layout == "NCHW":
            batch = batch.transpose(0, 3, 1, 2)
        return np.ascontiguousarray(batch, dtype=np.float32)

    def predict(self, images: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """RGB uint8 images in -> (N, 4) probabilities in CLASSES order."""
        out = []
        inp = self.session.get_inputs()[0].name
        for i in range(0, len(images), batch_size):
            raw = self.session.run(None, {inp: self._prepare(images[i:i + batch_size])})[0]
            out.append(self._to_classes(np.asarray(raw, dtype=np.float32)))
        return np.concatenate(out, axis=0)

    def _to_classes(self, raw: np.ndarray) -> np.ndarray:
        n = raw.shape[0]
        probs = np.zeros((n, len(CLASSES)), dtype=np.float32)
        if self.output == "sigmoid_fake":
            fake = raw.reshape(n, -1)[:, 0]
            probs[:, 0] = 1.0 - fake
            # A two-class model can't say which kind of fake, so the fake share
            # is stored under "ai_generated" and flagged as unspecified.
            probs[:, 3] = fake
            return probs
        if self.output == "logits":
            raw = np.exp(raw - raw.max(axis=1, keepdims=True))
            raw = raw / raw.sum(axis=1, keepdims=True)
        for j, cls in enumerate(self.classes):
            if cls in CLASSES:
                probs[:, CLASSES.index(cls)] = raw[:, j]
        return probs


class ModelRegistry:
    def __init__(self, folder: Path = MODELS_DIR) -> None:
        self.folder = folder
        self.models: dict[str, DetectionModel] = {}
        self.weights = {"scratch": 0.5, "finetuned": 0.5}
        self.errors: list[str] = []
        self.load()

    def load(self) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2))
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        found: dict[str, DetectionModel] = {}
        for meta_path in sorted(self.folder.glob("*.json")):
            if meta_path.name == "ensemble.json":
                continue
            try:
                meta = json.loads(meta_path.read_text())
                onnx_path = self.folder / meta["file"]
                if not onnx_path.exists():
                    self.errors.append(f"{meta_path.name}: {meta['file']} is missing")
                    continue
                model = DetectionModel(
                    name=meta_path.stem, role=meta["role"], version=str(meta.get("version", "?")),
                    description=meta.get("description", ""), input_size=int(meta["input_size"]),
                    layout=meta.get("layout", "NCHW"), normalize=meta.get("normalize", "imagenet"),
                    output=meta.get("output", "softmax"), classes=meta.get("classes", CLASSES),
                    views=meta.get("views", "both"), test_metrics=meta.get("test_metrics", {}) or {},
                    tiles=bool(meta.get("tiles", False)), tile_short_side=int(meta.get("tile_short_side", 512)),
                    session=ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"]),
                )
            except Exception as exc:  # a broken model file must not take the server down
                self.errors.append(f"{meta_path.name}: {exc}")
                log.exception("Could not load %s", meta_path)
                continue
            # Keep the newest model for each role (v2 replaces the legacy v1).
            current = found.get(model.role)
            if current is None or _version_key(model.version) > _version_key(current.version):
                found[model.role] = model
        self.models = found
        ens = self.folder / "ensemble.json"
        if ens.exists():
            try:
                w = json.loads(ens.read_text()).get("weights", {})
                self.weights = {k: float(v) for k, v in w.items()}
            except Exception as exc:
                self.errors.append(f"ensemble.json: {exc}")
        log.info("Loaded models: %s", {k: v.version for k, v in self.models.items()})

    def ready(self) -> bool:
        return bool(self.models)

    def roles_for(self, mode: str) -> list[str]:
        if mode in self.models:
            return [mode]
        return list(self.models)  # ensemble, or whatever is available

    def info(self) -> list[dict]:
        return [{"role": m.role, "name": m.name, "version": m.version, "description": m.description,
                 "classes": m.classes, "multiclass": m.multiclass, "input_size": m.input_size,
                 "test_metrics": m.test_metrics}
                for m in self.models.values()]


def _version_key(v: str) -> tuple:
    parts = []
    for p in v.replace("-", ".").split("."):
        parts.append((0, int(p)) if p.isdigit() else (-1, p))
    return tuple(parts)


registry = ModelRegistry()
