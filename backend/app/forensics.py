"""File-level checks that don't need a neural network: hashes, camera
metadata, Content Credentials (C2PA) and AI-tool tags written into the file."""
from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import ExifTags, Image

# Byte patterns that AI tools and Content Credentials leave in file metadata.
# Finding one is strong evidence; not finding one proves nothing, because
# WhatsApp, Instagram and screenshots strip metadata.
_AI_MARKERS = {
    b"trainedAlgorithmicMedia": "IPTC tag: made by a generative AI model",
    b"compositeWithTrainedAlgorithmicMedia": "IPTC tag: edited with generative AI",
    b"Made with Google AI": "Google AI label",
    b"Google AI": "Google AI label",
    b"SynthID": "Mentions SynthID watermark",
    b"Adobe Firefly": "Adobe Firefly",
    b"Midjourney": "Midjourney",
    b"DALL-E": "OpenAI DALL-E",
    b"DALL\xc2\xb7E": "OpenAI DALL-E",
    b"ChatGPT": "OpenAI ChatGPT",
    b"OpenAI": "OpenAI",
    b"Stable Diffusion": "Stable Diffusion",
    b"ComfyUI": "ComfyUI workflow",
    b"\"prompt\":": "Generator prompt embedded in file",
    b"Higgsfield": "Higgsfield",
    b"Magnific": "Magnific",
    b"Freepik": "Freepik AI",
    b"Leonardo.Ai": "Leonardo AI",
    b"Ideogram": "Ideogram",
    b"Topaz": "Topaz AI upscaler",
}
_C2PA_MARKERS = (b"c2pa", b"C2PA", b"jumb", b"contentauth")
_SCAN_BYTES = 4 * 1024 * 1024   # metadata sits at the start (and sometimes end) of a file


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _head_tail(path: Path) -> bytes:
    size = path.stat().st_size
    with open(path, "rb") as f:
        head = f.read(_SCAN_BYTES)
        if size > 2 * _SCAN_BYTES:
            f.seek(size - _SCAN_BYTES)
            return head + f.read()
        return head + f.read()


def metadata_signals(path: Path) -> dict:
    blob = _head_tail(path)
    tags = []
    for marker, label in _AI_MARKERS.items():
        if marker in blob and label not in tags:
            tags.append(label)
    # "composite..." contains "trainedAlgorithmicMedia", so don't report both
    if "IPTC tag: edited with generative AI" in tags and b"/trainedAlgorithmicMedia" not in blob \
            and b">trainedAlgorithmicMedia" not in blob:
        tags.remove("IPTC tag: made by a generative AI model")
    c2pa = any(m in blob for m in _C2PA_MARKERS)
    out = {"c2pa_present": c2pa, "ai_tags": tags, "credentials": None}
    if c2pa:
        out["credentials"] = content_credentials(path)
    return out


# ── Content Credentials (C2PA) ───────────────────────────────────────────────
# Google (Gemini, Flow, Nano Banana), OpenAI, Adobe Firefly, Magnific and others
# sign their output with a C2PA manifest that says how the picture was made.
# A valid signature means the label was written by that company and the
# pixels have not been changed since. Screenshots and WhatsApp remove it.
_GEN = ("trainedAlgorithmicMedia", "algorithmicMedia")
_COMPOSITE = ("compositeWithTrainedAlgorithmicMedia", "compositeSynthetic")


def _kind_from_actions(actions: list[dict], has_ingredient: bool) -> str | None:
    gen_created = edited = False
    for a in actions:
        dst = (a.get("digitalSourceType") or "").rsplit("/", 1)[-1]
        act = a.get("action", "")
        if dst in _COMPOSITE:
            edited = True
        elif dst in _GEN:
            if act == "c2pa.created":   # made by AI (reference images may be ingredients)
                gen_created = True
            else:
                edited = True        # an existing picture changed with generative AI
    if gen_created:
        return "ai_generated"
    if edited:
        return "ai_edited"
    return None


def content_credentials(path: Path) -> dict | None:
    """Reads and verifies the C2PA manifest. None if there isn't one."""
    try:
        import json as _json
        from c2pa import Reader
    except Exception:
        return None
    try:
        reader = Reader(str(path))
        data = _json.loads(reader.json())
    except Exception:
        return None
    label = data.get("active_manifest")
    m = (data.get("manifests") or {}).get(label) or {}
    actions = []
    for a in m.get("assertions", []):
        if "actions" in a.get("label", ""):
            actions += a.get("data", {}).get("actions", [])
    has_ingredient = bool(m.get("ingredients")) or any(a.get("action") in ("c2pa.opened", "c2pa.placed") for a in actions)
    tools = []
    for a in actions:
        sa = a.get("softwareAgent")
        name = sa.get("name") if isinstance(sa, dict) else sa
        if name and name not in tools:
            tools.append(str(name)[:60])
    gen = m.get("claim_generator_info") or m.get("claim_generator")
    if isinstance(gen, list) and gen:
        gen = gen[0].get("name") if isinstance(gen[0], dict) else str(gen[0])
    elif isinstance(gen, dict):
        gen = gen.get("name")
    status = [s.get("code", "") for s in data.get("validation_status", []) or []]
    # "signingCredential.untrusted" only means the certificate isn't on our trust list;
    # anything else (hash mismatch, bad signature) means the file was changed after signing.
    # Only a changed file or a bad signature counts as broken. Codes about trust lists,
    # timestamps or revocation checks (e.g. "untrusted", "ocsp") are not tampering.
    broken = [c for c in status if c and any(k in c.lower() for k in ("mismatch", "invalid", "malformed"))]
    valid = not broken
    issuer = (m.get("signature_info") or {}).get("issuer")
    return {
        "valid": bool(valid),
        "issuer": issuer,
        "generator": str(gen)[:80] if gen else None,
        "tools": tools,
        "kind": _kind_from_actions(actions, has_ingredient),
        "actions": [a.get("action", "").replace("c2pa.", "") for a in actions][:8],
        "problems": broken[:5],
    }


def image_metadata(img: Image.Image) -> dict:
    out = {"camera": None, "software": None, "taken": None}
    try:
        exif = img.getexif()
    except Exception:
        return out
    named = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
    try:
        named.update({ExifTags.TAGS.get(k, k): v for k, v in exif.get_ifd(0x8769).items()})
    except Exception:
        pass
    make, model = str(named.get("Make", "")).strip(), str(named.get("Model", "")).strip()
    if make or model:
        out["camera"] = f"{make} {model}".strip() if model and make not in model else (model or make)
    if named.get("Software"):
        out["software"] = str(named["Software"]).strip()[:80]
    if named.get("DateTimeOriginal"):
        out["taken"] = str(named["DateTimeOriginal"])
    return out
