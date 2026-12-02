"""Run from the backend folder:  python -m pytest -q"""
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import config  # noqa: E402
from app.main import app  # noqa: E402

client = TestClient(app)


def _jpeg(w=640, h=480):
    rng = np.random.default_rng(0)
    img = Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


def _mp4(tmp_path, frames=40):
    p = tmp_path / "clip.mp4"
    vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 20, (320, 240))
    for i in range(frames):
        fr = np.full((240, 320, 3), (i * 6) % 255, np.uint8)
        cv2.circle(fr, (160, 120), 40 + i % 20, (255, 255, 255), -1)
        vw.write(fr)
    vw.release()
    return p.read_bytes()


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["models"]
    assert body["limits"]["video_mb"] == config.MAX_VIDEO_MB


def test_image_scan():
    r = client.post("/api/analyse", files={"file": ("photo.jpg", _jpeg(), "image/jpeg")}, data={"mode": "ensemble"})
    assert r.status_code == 200, r.text
    v = r.json()["verdict"]
    assert 0 <= v["fake_probability"] <= 1 and v["label"] in ("real", "fake", "face_swap", "ai_edited", "ai_generated")


def test_each_mode():
    for mode in ("scratch", "finetuned"):
        r = client.post("/api/analyse", files={"file": ("p.jpg", _jpeg(), "image/jpeg")}, data={"mode": mode})
        assert r.status_code == 200
        assert list(r.json()["models"]) == [mode]


def test_video_scan(tmp_path):
    r = client.post("/api/analyse", files={"file": ("clip.mp4", _mp4(tmp_path), "video/mp4")}, data={"frames": 8})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["media_type"] == "video" and len(body["timeline"]) == 8


def test_wrong_type():
    r = client.post("/api/analyse", files={"file": ("notes.txt", b"hello there", "text/plain")})
    assert r.status_code == 415


def test_empty_file():
    r = client.post("/api/analyse", files={"file": ("x.jpg", b"", "image/jpeg")})
    assert r.status_code == 400


def test_broken_image():
    r = client.post("/api/analyse", files={"file": ("x.jpg", b"\xff\xd8\xff" + b"junk" * 100, "image/jpeg")})
    assert r.status_code == 422


def test_explain_needs_key(monkeypatch):
    monkeypatch.setattr("app.explain.GROQ_API_KEY", "")
    r = client.post("/api/explain", json={"result": {"verdict": {"label": "real"}}})
    assert r.status_code == 502 and "explanations" in r.json()["error"].lower()


def test_credentials_kind_rules():
    from app.forensics import _kind_from_actions
    T = "http://cv.iptc.org/newscodes/digitalsourcetype/"
    # Magnific / Seedream: created by AI (a pose reference is only an ingredient)
    assert _kind_from_actions([{"action": "c2pa.created", "digitalSourceType": T + "trainedAlgorithmicMedia"}], True) == "ai_generated"
    # Google face replace: an existing picture opened, then edited with AI
    assert _kind_from_actions([{"action": "c2pa.opened"}, {"action": "c2pa.edited", "digitalSourceType": T + "trainedAlgorithmicMedia"}], True) == "ai_edited"
    assert _kind_from_actions([{"action": "c2pa.edited", "digitalSourceType": T + "compositeWithTrainedAlgorithmicMedia"}], False) == "ai_edited"
    # a normal camera / Photoshop history without generative AI
    assert _kind_from_actions([{"action": "c2pa.created", "digitalSourceType": T + "digitalCapture"}], False) is None


def test_signed_label_overrides_models():
    from app.analyze import _apply_credentials
    v = {"label": "real", "title": "Real", "fake_probability": 0.01, "confidence": "High", "threshold": 0.5}
    sig = {"credentials": {"valid": True, "issuer": "Google LLC", "kind": "ai_edited", "tools": []}}
    out = _apply_credentials(v, sig, 0.5)
    assert out["label"] == "ai_edited" and out["confidence"] == "Certain" and out["model_fake_probability"] == 0.01
    sig["credentials"]["valid"] = False      # changed after signing: strong evidence, not proof
    out = _apply_credentials(v, sig, 0.5)
    assert out["label"] == "ai_edited" and out["confidence"] == "High"


def test_pixel_watermark_overrides_models():
    from app.analyze import _apply_credentials
    v = {"label": "real", "title": "Real", "fake_probability": 0.1, "confidence": "High", "threshold": 0.5}
    out = _apply_credentials(v, {"credentials": None, "watermarks": [{"name": "Stable Diffusion XL watermark", "match": 1.0}]}, 0.5)
    assert out["label"] == "ai_generated" and out["confidence"] == "High"
    assert _apply_credentials(v, {"credentials": None, "watermarks": []}, 0.5)["label"] == "real"


def test_watermark_decoder_clean_image():
    import numpy as np
    from app import watermarks
    rng = np.random.default_rng(0)
    assert watermarks.check((rng.random((512, 512, 3)) * 255).astype(np.uint8)) == []


def test_unverified_ai_label_still_counts():
    from app.analyze import _apply_credentials
    v = {"label": "real", "title": "Real", "fake_probability": 0.05, "confidence": "High", "threshold": 0.5}
    sig = {"credentials": {"valid": False, "issuer": "RUNWAY AI, INC.", "kind": "ai_generated", "tools": []},
           "ai_tags": ["IPTC tag: made by a generative AI model"], "watermarks": []}
    out = _apply_credentials(v, sig, 0.5)
    assert out["label"] == "ai_generated" and out["fake_probability"] >= 0.9 and out["confidence"] == "High"
    out = _apply_credentials(v, {"credentials": None, "ai_tags": ["IPTC tag: edited with generative AI"]}, 0.5)
    assert out["label"] == "ai_edited"
