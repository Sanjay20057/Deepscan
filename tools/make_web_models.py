"""Makes the small models the app downloads, plus the models.json list it reads.

Run this once after every training round, then upload everything in the
output folder to your Hugging Face model repo (docs/DEPLOY.md, part B).

    python tools/make_web_models.py --models backend/models --out web_models --version 3.0 --notes "First on-device release"

What it does:
  1. Shrinks each model to 8-bit weights (int8): about 4x smaller and faster on
     phones. Results stay almost identical (check with tools/compare_int8.py).
  2. Copies the face detector.
  3. Writes models.json with every file's size and fingerprint (sha256). The app
     compares the version in this file with the one it has, and offers the update.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="backend/models", help="folder with scratch_vN.json/.onnx, finetuned_vN.json/.onnx, ensemble.json")
    ap.add_argument("--out", default="web_models")
    ap.add_argument("--version", required=True, help="version shown in the app, e.g. 3.0 or 4.0")
    ap.add_argument("--notes", default="", help="one line shown in the app's update message")
    ap.add_argument("--full", action="store_true", help="skip int8 shrinking (4x bigger download)")
    args = ap.parse_args()

    from onnxruntime.quantization import QuantType, quantize_dynamic

    src, out = Path(args.models), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = []

    face = src / "face_detector_yunet.onnx"
    shutil.copy2(face, out / face.name)
    files.append({"id": "face", "label": "Face finder", "file": face.name})

    for role, label in (("scratch", "Our model (scratch)"), ("finetuned", "Fine-tuned model")):
        metas = sorted(src.glob(f"{role}_v*.json"))
        if not metas:
            raise SystemExit(f"No {role}_v*.json in {src}")
        meta = json.loads(metas[-1].read_text())
        onnx = src / meta["file"]
        tag = f"v{args.version.replace('.', '_')}"
        if args.full:
            name = f"{role}_{tag}.onnx"
            shutil.copy2(onnx, out / name)
        else:
            name = f"{role}_{tag}_int8.onnx"
            print(f"Shrinking {onnx.name} -> {name} ...")
            quantize_dynamic(str(onnx), str(out / name), weight_type=QuantType.QUInt8)
        meta = {**meta, "file": name, "version": args.version, "int8": not args.full}
        files.append({"id": role, "label": label, "file": name, "meta": meta})

    for f in files:
        p = out / f["file"]
        f["size"] = p.stat().st_size
        f["sha256"] = sha256(p)

    ens = json.loads((src / "ensemble.json").read_text()) if (src / "ensemble.json").exists() else {}
    manifest = {
        "version": args.version,
        "released": dt.date.today().isoformat(),
        "notes": args.notes,
        "ensemble": ens.get("weights", {"scratch": 0.5, "finetuned": 0.5}),
        "validation": ens.get("validation"),
        "files": files,
    }
    (out / "models.json").write_text(json.dumps(manifest, indent=1))
    total = sum(f["size"] for f in files) / 1e6
    print(f"\nDone: {out}/  ({total:.1f} MB to download)")
    for f in files:
        print(f"  {f['file']:34s} {f['size'] / 1e6:7.1f} MB")
    print("  models.json")


if __name__ == "__main__":
    main()
