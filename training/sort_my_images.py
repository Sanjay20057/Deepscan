"""Sorts your work images into my_images/{real, ai_generated, ai_edited} automatically.

It only COPIES files (your originals are never moved or changed), and it only
sorts an image when the evidence is clear. Anything unclear is skipped, because
a wrong label teaches the model wrong answers.

How it decides, strongest evidence first:
  1. Signed Content Credentials (C2PA) inside the file, written by Google (Flow,
     Gemini, Nano Banana), Magnific, OpenAI, Adobe and others:
     "created by AI" -> ai_generated, "edited with AI" -> ai_edited.
  2. The file or folder name contains an AI tool's name (magnific, higgsfield,
     flow, gemini, seedream, midjourney, ...) -> ai_generated.
  3. Camera data (EXIF make/model, e.g. Canon, Sony, iPhone) and no AI sign -> real.
  Otherwise: skipped.

Usage (from the training folder, with the venv active):
  python sort_my_images.py --src "D:\\Work" --src "G:\\My Drive" --out ..\\my_images
  python sort_my_images.py --src "D:\\Work" --dry-run        (only counts, copies nothing)
  python sort_my_images.py --src "D:\\Magnific exports" --as ai_generated   (a folder you know)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

IMG = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff", ".bmp"}
AI_NAMES = re.compile(
    r"magnific|higgsfield|soul|seedream|seedance|nano[ _-]?banana|gemini|imagen|google[ _-]?flow|\bflow[_ -]|"
    r"midjourney|\bmj[_ -]|dall[ _-]?e|gpt[ _-]?image|sora|firefly|freepik|flux|stable[ _-]?diffusion|sdxl|"
    r"leonardo|ideogram|krea|kling|runway|recraft|comfyui|generated|ai[_ -]?gen|txt2img|img2img",
    re.I)
EDIT_NAMES = re.compile(r"inpaint|gen[ _-]?fill|generative[ _-]?fill|face[ _-]?replace|upscal|relight|retouch[_ -]?ai", re.I)
SWAP_NAMES = re.compile(r"face[ _-]?swap|faceswap|faceswapped|roop|facefusion|deepfake", re.I)


def credentials(path: Path) -> str | None:
    """'ai_generated' / 'ai_edited' from a valid C2PA manifest, else None."""
    try:
        head = path.open("rb").read(8_000_000)
    except Exception:
        return None
    if b"c2pa" not in head and b"jumb" not in head:
        return None
    try:
        from c2pa import Reader
        data = json.loads(Reader(str(path)).json())
    except Exception:
        return None
    m = (data.get("manifests") or {}).get(data.get("active_manifest")) or {}
    created = edited = False
    for a in m.get("assertions", []):
        if "actions" not in a.get("label", ""):
            continue
        for act in a.get("data", {}).get("actions", []):
            dst = (act.get("digitalSourceType") or "").rsplit("/", 1)[-1]
            if dst in ("compositeWithTrainedAlgorithmicMedia", "compositeSynthetic"):
                edited = True
            elif dst in ("trainedAlgorithmicMedia", "algorithmicMedia"):
                if act.get("action") == "c2pa.created":
                    created = True
                else:
                    edited = True
    status = [s.get("code", "") for s in data.get("validation_status", []) or []]
    if any(c and c != "signingCredential.untrusted" and not c.endswith(".trusted") for c in status):
        return None          # changed after signing: don't trust it
    return "ai_generated" if created else ("ai_edited" if edited else None)


def camera(img: Image.Image) -> str | None:
    try:
        ex = img.getexif()
    except Exception:
        return None
    make, model = str(ex.get(271, "")).strip(), str(ex.get(272, "")).strip()   # Make, Model
    sw = str(ex.get(305, "")).lower()                                            # Software
    if any(k in sw for k in ("midjourney", "dall", "stable diffusion", "firefly", "gemini", "imagen")):
        return None
    return f"{make} {model}".strip() or None


def classify(path: Path) -> tuple[str | None, str]:
    cr = credentials(path)
    if cr:
        return cr, "content credentials"
    name = str(path.parent.name) + "/" + path.name
    if SWAP_NAMES.search(name):
        return "face_swap", "name"
    if AI_NAMES.search(name):
        return ("ai_edited", "name") if EDIT_NAMES.search(name) else ("ai_generated", "name")
    try:
        with Image.open(path) as img:
            if min(img.size) < 256:
                return None, "too small"
            cam = camera(img)
    except Exception:
        return None, "unreadable"
    if cam:
        return "real", f"camera: {cam}"
    return None, "unclear"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", action="append", required=True, help="folder to scan (repeat for several)")
    p.add_argument("--out", default="../my_images")
    p.add_argument("--max-per-class", type=int, default=5000, help="stop a class at this many (keeps them balanced)")
    p.add_argument("--as", dest="force", choices=["real", "ai_generated", "ai_edited", "face_swap"],
                   help="every image in these --src folders is this class (use for folders you know, e.g. Magnific exports)")
    p.add_argument("--dry-run", action="store_true", help="only count, copy nothing")
    a = p.parse_args()

    out = Path(a.out)
    seen, counts, reasons = set(), Counter(), Counter()
    log = []
    for src in a.src:
        root = Path(src)
        if not root.exists():
            print(f"Not found: {root}")
            continue
        print(f"Scanning {root} ...")
        for f in root.rglob("*"):
            if f.suffix.lower() not in IMG or not f.is_file():
                continue
            try:
                if f.stat().st_size < 30_000:
                    continue
                digest = hashlib.md5(f.read_bytes()[:2_000_000]).hexdigest()
            except Exception:
                continue
            if digest in seen:
                reasons["duplicate"] += 1
                continue
            seen.add(digest)
            if a.force:
                cls, why = a.force, "folder you marked"
                try:
                    with Image.open(f) as img:
                        if min(img.size) < 256:
                            cls, why = None, "too small"
                except Exception:
                    cls, why = None, "unreadable"
            else:
                cls, why = classify(f)
            if not cls:
                reasons[why] += 1
                continue
            if counts[cls] >= a.max_per_class:
                reasons[f"{cls} full"] += 1
                continue
            counts[cls] += 1
            log.append(f"{cls}\t{why}\t{f}")
            if not a.dry_run:
                dest = out / cls / f"{digest[:12]}{f.suffix.lower()}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    shutil.copy2(f, dest)
            n = sum(counts.values())
            if n % 200 == 0:
                print(f"  {n} sorted so far: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())), flush=True)

    print("\nSorted:")
    for c in ("real", "ai_generated", "ai_edited", "face_swap"):
        print(f"  {c:13s} {counts[c]}")
    print("Skipped:", ", ".join(f"{k} {v}" for k, v in reasons.most_common()))
    if not a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / "sort_log.txt").write_text("\n".join(log), encoding="utf-8")
        print(f"\nCopied into {out.resolve()}. A list of every file and why is in sort_log.txt.")
        print("Open each folder and delete anything in the wrong place before training.")
    real, fake = counts["real"], counts["ai_generated"] + counts["ai_edited"]
    if real and fake and (real < fake / 3 or fake < real / 3):
        print(f"\nNote: {real} real vs {fake} AI. Try to keep them closer, or the model leans to one side.")


if __name__ == "__main__":
    sys.exit(main())
