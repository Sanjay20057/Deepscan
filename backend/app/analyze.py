"""Runs the models on images and videos and turns the numbers into a verdict."""
from __future__ import annotations

import base64
import io
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from . import forensics, watermarks
from .config import MAX_IMAGE_SIDE
from .faces import finder
from .models import CLASSES, registry

try:  # iPhone HEIC photos, if pillow-heif is installed
    from pillow_heif import register_heif_opener
    register_heif_opener()
except Exception:
    pass

Image.MAX_IMAGE_PIXELS = 180_000_000   # refuse decompression bombs, allow 100+ MP photos

LABELS = {
    "real": "Real",
    "face_swap": "Face swap",
    "ai_edited": "AI-edited",
    "ai_generated": "AI-generated",
    "fake": "Likely fake",
}

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif", ".gif"}
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".flv", ".3gp", ".wmv"}


class AnalysisError(Exception):
    """A problem with the user's file (shown to them as-is)."""


# ── helpers ────────────────────────────────────────────────────────────────
def kind_of(path: Path, filename: str) -> str:
    with open(path, "rb") as f:
        head = f.read(32)
    if head[:3] == b"\xff\xd8\xff" or head[:8] == b"\x89PNG\r\n\x1a\n" or head[:4] in (b"GIF8", b"II*\x00", b"MM\x00*") \
            or head[:2] == b"BM" or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"):
        return "image"
    if head[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1", b"ftypmsf1", b"ftypheim", b"ftyphevc"):
        return "image"
    if head[4:8] == b"ftyp" or head[:4] == b"\x1aE\xdf\xa3" or (head[:4] == b"RIFF" and head[8:11] == b"AVI") \
            or head[:3] == b"FLV" or head[:4] == b"0&\xb2u":
        return "video"
    ext = Path(filename).suffix.lower()
    if ext in IMAGE_EXT:
        return "image"
    if ext in VIDEO_EXT:
        return "video"
    raise AnalysisError("This file type isn't supported. Use a photo (JPG, PNG, WebP, HEIC) or a video (MP4, MOV, WebM, MKV, AVI).")


def _thumb(rgb: np.ndarray, side: int = 200, quality: int = 72) -> str:
    h, w = rgb.shape[:2]
    s = min(1.0, side / max(h, w))
    small = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.b64encode(buf.tobytes()).decode() if ok else ""


def _limit(rgb: np.ndarray) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= MAX_IMAGE_SIDE:
        return rgb
    s = MAX_IMAGE_SIDE / max(h, w)
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def _views(rgb: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], dict | None]:
    """Full image + face crop. Returns (full_views, face_views, face_info)."""
    faces = finder.find(rgb)
    if not faces:
        return [rgb], [], None
    f = faces[0]
    h, w = rgb.shape[:2]
    x, y, bw, bh = f.box
    info = {"count": len(faces), "box": [x / w, y / h, bw / w, bh / h], "score": round(f.score, 3)}
    return [rgb], [finder.crop(rgb, f)], info


def tile_boxes(w: int, h: int, size: int, max_tiles: int = 4) -> list[tuple[int, int, int, int]]:
    """Same positions as training (deepscan_train/data.py)."""
    if w < size or h < size:
        return []
    xs = [(w - size) // 2] if w < size * 1.5 else [round((w - size) * f) for f in (0.2, 0.8)]
    ys = [(h - size) // 2] if h < size * 1.5 else [round((h - size) * f) for f in (0.2, 0.8)]
    return [(x, y, x + size, y + size) for y in ys for x in xs][:max_tiles]


def _tiles(rgb: np.ndarray, size: int, short_side: int, max_tiles: int) -> list[np.ndarray]:
    h, w = rgb.shape[:2]
    s = short_side / min(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        h, w = rgb.shape[:2]
    return [rgb[y0:y1, x0:x1] for x0, y0, x1, y1 in tile_boxes(w, h, size, max_tiles)]


def _with_tiles(m, fulls: list[np.ndarray], p_full: np.ndarray, max_tiles: int) -> np.ndarray:
    """v3 models: average the whole-picture score with native-resolution tiles,
    where the fine pixel patterns of generators and upscalers are still visible."""
    groups = [_tiles(f, m.input_size, m.tile_short_side, max_tiles) for f in fulls]
    flat = [t for g in groups for t in g]
    if not flat:
        return p_full
    pt = m.predict(flat)
    out, k = p_full.copy(), 0
    for i, g in enumerate(groups):
        if g:
            out[i] = 0.5 * p_full[i] + 0.5 * pt[k:k + len(g)].mean(axis=0)
            k += len(g)
    return out


def _run_models(fulls: list[np.ndarray], crops: list[np.ndarray | None], mode: str, max_tiles: int = 4) -> dict:
    """fulls[i] / crops[i] belong to item i. Returns per-model (N,4) probs and the combined result."""
    per_model: dict[str, np.ndarray] = {}
    for role in registry.roles_for(mode):
        m = registry.models[role]
        p_full = m.predict(fulls)
        if m.tiles and max_tiles:
            p_full = _with_tiles(m, fulls, p_full, max_tiles)
        if m.views == "both" and any(c is not None for c in crops):
            idx = [i for i, c in enumerate(crops) if c is not None]
            p_face = m.predict([crops[i] for i in idx])
            p = p_full.copy()
            # A face swap only shows on the face, an AI picture shows everywhere:
            # average the two views, but let the face view decide "face swap".
            p[idx] = 0.5 * p_full[idx] + 0.5 * p_face
            p[idx, 1] = np.maximum(p_full[idx, 1], p_face[:, 1])
            p = p / p.sum(axis=1, keepdims=True)
        else:
            p = p_full
        per_model[role] = p
    if len(per_model) == 1:
        combined = next(iter(per_model.values()))
    else:
        total = sum(registry.weights.get(r, 1.0) for r in per_model) or 1.0
        combined = sum(registry.weights.get(r, 1.0) * p for r, p in per_model.items()) / total
    return {"per_model": per_model, "combined": combined}


def _verdict(probs: np.ndarray, threshold: float, multiclass: bool) -> dict:
    fake = float(1.0 - probs[0])
    if fake < threshold:
        label = "real"
    elif not multiclass:
        label = "fake"
    else:
        label = CLASSES[1 + int(np.argmax(probs[1:]))]
    margin = abs(fake - threshold)
    confidence = "High" if margin >= 0.30 else "Medium" if margin >= 0.15 else "Low"
    return {"label": label, "title": LABELS[label], "fake_probability": round(fake, 4),
            "confidence": confidence, "threshold": threshold}


def _apply_credentials(verdict: dict, signals: dict, threshold: float) -> dict:
    """A valid signed label from the tool that made the file beats any model guess."""
    cr = (signals or {}).get("credentials")
    if not cr or not cr.get("kind") or not cr.get("valid"):
        marks = (signals or {}).get("watermarks") or []
        if not marks:
            # An AI label in the file that isn't verified (signature broken, or plain IPTC tag)
            # is still strong evidence: real cameras never write "made by generative AI".
            tags = (signals or {}).get("ai_tags") or []
            kind, who = None, ""
            if cr and cr.get("kind"):
                kind, who = cr["kind"], (cr.get("issuer") or cr.get("generator") or "")
            elif any("made by" in t for t in tags):
                kind = "ai_generated"
            elif any("edited" in t for t in tags):
                kind = "ai_edited"
            if not kind:
                return verdict
            v = dict(verdict)
            v.update({"label": kind, "title": LABELS[kind],
                      "fake_probability": max(verdict["fake_probability"], 0.9), "confidence": "High",
                      "model_fake_probability": verdict["fake_probability"],
                      "basis": ("The file is labelled as " + ("made" if kind == "ai_generated" else "changed")
                                + " with generative AI" + (f" by {who}" if who else "")
                                + ". The label isn't verified, so this is strong evidence, not proof.")})
            return v
        v = dict(verdict)
        v.update({"label": "ai_generated", "title": LABELS["ai_generated"],
                  "fake_probability": max(verdict["fake_probability"], 0.97), "confidence": "High",
                  "model_fake_probability": verdict["fake_probability"],
                  "basis": f"The pixels carry the invisible {marks[0]['name']}, which this AI tool adds to everything it makes."})
        return v
    who = cr.get("issuer") or cr.get("generator") or "the tool that made it"
    tool = f" ({', '.join(cr['tools'])})" if cr.get("tools") else ""
    v = dict(verdict)
    v.update({
        "label": cr["kind"], "title": LABELS[cr["kind"]],
        "fake_probability": max(verdict["fake_probability"], 0.99),
        "confidence": "Certain",
        "model_fake_probability": verdict["fake_probability"],
        "basis": f"Signed Content Credentials from {who}{tool} say this was "
                 + ("made with generative AI." if cr["kind"] == "ai_generated" else "changed with generative AI."),
    })
    return v


def _class_dict(p: np.ndarray) -> dict:
    return {c: round(float(v), 4) for c, v in zip(CLASSES, p)}


def _model_block(per_model: dict[str, np.ndarray], reduce) -> dict:
    out = {}
    for role, p in per_model.items():
        m = registry.models[role]
        v = reduce(p)
        out[role] = {"version": m.version, "fake_probability": round(float(1 - v[0]), 4),
                     "classes": _class_dict(v) if m.multiclass else None}
    return out


# ── image ──────────────────────────────────────────────────────────────────
def analyse_image(path: Path, filename: str, mode: str, threshold: float) -> dict:
    t0 = time.time()
    try:
        img = Image.open(path)
        img.draft("RGB", (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))   # fast JPEG decode at reduced size
        meta = forensics.image_metadata(img)
        fmt, size = img.format, img.size
        img = ImageOps.exif_transpose(img).convert("RGB")
    except Image.DecompressionBombError:
        raise AnalysisError("This image is too big to open safely (over 180 megapixels).")
    except Exception:
        raise AnalysisError("This image couldn't be opened. It may be damaged or in an unusual format.")
    full_res = np.asarray(img)
    try:   # pixel watermarks must be read before any resizing
        marks = watermarks.check(full_res)
    except Exception:
        marks = []
    rgb = _limit(full_res)
    del full_res
    fulls, crops, face = _views(rgb)
    res = _run_models(fulls, [crops[0] if crops else None], mode)
    probs = res["combined"][0]
    multiclass = all(registry.models[r].multiclass for r in res["per_model"])
    signals = forensics.metadata_signals(path)
    signals["watermarks"] = marks
    return {
        "media_type": "image",
        "filename": filename,
        "verdict": _apply_credentials(_verdict(probs, threshold, multiclass), signals, threshold),
        "classes": _class_dict(probs) if multiclass else None,
        "models": _model_block(res["per_model"], lambda p: p[0]),
        "mode": mode,
        "face": face,
        "file": {"size_bytes": path.stat().st_size, "format": fmt, "width": size[0], "height": size[1],
                 "sha256": forensics.sha256(path), **meta},
        "signals": signals,
        "preview_b64": _thumb(rgb, 1600, 85),
        "seconds": round(time.time() - t0, 2),
    }


# ── video ──────────────────────────────────────────────────────────────────
def _sample_frames(path: Path, n: int) -> tuple[list[tuple[int, float, np.ndarray]], dict]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise AnalysisError("This video couldn't be opened. Try exporting it as MP4 (H.264).")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0) or 25.0
        info = {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                "fps": round(fps, 2), "frame_count": total, "duration_sec": round(total / fps, 2) if total else None}
        frames: list[tuple[int, float, np.ndarray]] = []
        if total > 0:
            targets = sorted(set(np.linspace(0, max(0, total - 2), min(n, total)).astype(int).tolist()))
            for idx in targets:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, fr = cap.read()
                if ok and fr is not None:
                    frames.append((idx, idx / fps, _limit(fr[:, :, ::-1])))
        if len(frames) < max(1, min(n, total) // 2):
            # Some files (e.g. phone recordings, WebM) don't seek well: read straight through.
            cap.release()
            cap = cv2.VideoCapture(str(path))
            all_idx, frames, i = [], [], 0
            step = max(1, (total or n * 15) // n)
            while len(frames) < n:
                ok = cap.grab()
                if not ok:
                    break
                if i % step == 0:
                    ok, fr = cap.retrieve()
                    if ok:
                        frames.append((i, i / fps, _limit(fr[:, :, ::-1])))
                i += 1
            if not info["frame_count"]:
                info["frame_count"] = i
                info["duration_sec"] = round(i / fps, 2)
        if not frames:
            raise AnalysisError("No frames could be read from this video.")
        return frames, info
    finally:
        cap.release()


def analyse_video(path: Path, filename: str, mode: str, threshold: float, n_frames: int) -> dict:
    t0 = time.time()
    frames, info = _sample_frames(path, n_frames)
    fulls, crops, faces = [], [], 0
    first_face = None
    for _, _, rgb in frames:
        f, c, face = _views(rgb)
        fulls.append(f[0])
        crops.append(c[0] if c else None)
        if face:
            faces += 1
            first_face = first_face or face
    res = _run_models(fulls, crops, mode, max_tiles=2)
    comb = res["combined"]
    multiclass = all(registry.models[r].multiclass for r in res["per_model"])
    mean = comb.mean(axis=0)
    fake_per_frame = 1.0 - comb[:, 0]
    timeline = []
    for k, (idx, ts, rgb) in enumerate(frames):
        timeline.append({
            "frame_index": idx, "timestamp_sec": round(ts, 2),
            "fake_probability": round(float(fake_per_frame[k]), 4),
            "label": _verdict(comb[k], threshold, multiclass)["label"],
            "face": crops[k] is not None,
            "thumb_b64": _thumb(rgb, 160),
        })
    flagged = int((fake_per_frame >= 0.8).sum())
    mid = frames[len(frames) // 2][2]
    signals = forensics.metadata_signals(path)
    return {
        "media_type": "video",
        "filename": filename,
        "verdict": _apply_credentials(_verdict(mean, threshold, multiclass), signals, threshold),
        "classes": _class_dict(mean) if multiclass else None,
        "models": _model_block(res["per_model"], lambda p: p.mean(axis=0)),
        "mode": mode,
        "face": first_face,
        "frames": {"analysed": len(frames), "with_face": faces, "flagged_above_0_8": flagged,
                   "min_fake": round(float(fake_per_frame.min()), 4), "max_fake": round(float(fake_per_frame.max()), 4),
                   "spread": round(float(fake_per_frame.std()), 4)},
        "timeline": timeline,
        "file": {"size_bytes": path.stat().st_size, "format": Path(filename).suffix.lstrip(".").upper() or "VIDEO",
                 "sha256": forensics.sha256(path), **info},
        "signals": signals,
        "preview_b64": _thumb(mid, 640),
        "seconds": round(time.time() - t0, 2),
    }
