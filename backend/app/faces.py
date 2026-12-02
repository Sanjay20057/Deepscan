"""Face finding with OpenCV's YuNet detector (a 230 KB ONNX model that ships
with the repo, so nothing is downloaded at runtime)."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np

from .config import MODELS_DIR

try:  # hide OpenCV's harmless "targets are not supported" warning
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

_DETECT_SIDE = 640          # faces are found on a copy no bigger than this
_MARGIN = 0.30              # extra context kept around the face (30 % each side)


@dataclass
class Face:
    box: tuple[int, int, int, int]   # x, y, w, h in original-image pixels
    score: float


class FaceFinder:
    def __init__(self) -> None:
        path = MODELS_DIR / "face_detector_yunet.onnx"
        self.ok = path.exists()
        self._lock = threading.Lock()
        self._det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.7, 0.3, 50) if self.ok else None

    def find(self, rgb: np.ndarray) -> list[Face]:
        if not self.ok:
            return []
        h, w = rgb.shape[:2]
        scale = min(1.0, _DETECT_SIDE / max(h, w))
        small = cv2.resize(rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        bgr = np.ascontiguousarray(small[:, :, ::-1])
        with self._lock:  # the detector object is not thread safe
            self._det.setInputSize((bgr.shape[1], bgr.shape[0]))
            _, found = self._det.detect(bgr)
        if found is None:
            return []
        faces = []
        for row in found:
            x, y, bw, bh = (row[:4] / scale).tolist()
            faces.append(Face((int(x), int(y), int(bw), int(bh)), float(row[-1])))
        faces.sort(key=lambda f: f.box[2] * f.box[3], reverse=True)
        return faces

    @staticmethod
    def crop(rgb: np.ndarray, face: Face) -> np.ndarray:
        """Square crop around the face with some margin, clipped to the image."""
        h, w = rgb.shape[:2]
        x, y, bw, bh = face.box
        side = int(max(bw, bh) * (1 + 2 * _MARGIN))
        cx, cy = x + bw // 2, y + bh // 2
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        x1, y1 = min(w, x0 + side), min(h, y0 + side)
        return rgb[y0:y1, x0:x1]


finder = FaceFinder()
