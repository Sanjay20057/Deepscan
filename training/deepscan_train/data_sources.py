"""Downloads the datasets and writes a balanced, 4-class image folder:

    data_dir/{train,val,test}/{real,face_swap,ai_edited,ai_generated}/*.jpg
    data_dir/manifest.csv      (one row per image: split, class, source, generator)

Sources (all public):
  Kaggle  manjilkarki/deepfake-and-real-images    real + face_swap (OpenForensics)
  Kaggle  xhlulu/140k-real-and-fake-faces          real (FFHQ) + ai_generated (StyleGAN)
  HF      terrich1/ff-images-dataset               real + face_swap (FaceForensics++ frames)
  HF      ComplexDataLab/OpenFake (core)           real + ai_generated (Flux, Midjourney, Imagen, GPT Image, ...)
  HF      ComplexDataLab/OpenFake (supplement_edit) ai_edited (real photos edited by FLUX.2, Qwen-Image-Edit, ...)
  HF      bitmind/nano-banana                      ai_generated (Google Nano Banana, used in Flow)
  local   extra/<class>/*                          your own images (Higgsfield, Magnific, ...)
  made    ai_edited                                more real photos edited by edits.py (upscale, retouch, splice, ...)
Every source is optional: if one fails to download, the others still work and
the summary at the end shows what you got.
"""
from __future__ import annotations

import csv
import json
import hashlib
import io
import re
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from .config import CLASSES, Config
from .edits import make_edited

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Share of each class that each source should fill (re-balanced automatically
# if a source comes up short).
PLAN = {
    "real": {"manjil": .15, "ffhq": .12, "ff": .15, "openfake": .20, "commfor": .18, "semitruths": .10, "unsplash": .10},
    "face_swap": {"manjil": .45, "ff": .55},
    "ai_generated": {"stylegan": .05, "openfake": .30, "nanobanana": .12, "commfor": .38, "commfor_commercial": .15},
    "ai_edited": {"openfake_edit": .25, "semitruths": .40, "edited": .35},
}
# Not in the plan on purpose: "extra" (your own images) and "more" (folders such as DF40)
# are always added in full, on top of these amounts.

def split_of(key: str) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest()[:8], 16) % 100
    return "train" if h < 80 else "val" if h < 90 else "test"


class Writer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.caps = {"train": cfg.per_class_train, "val": cfg.per_class_val, "test": cfg.per_class_test}
        self.count = defaultdict(int)          # (split, cls) -> n
        self.src_count = defaultdict(int)      # (split, cls, source) -> n
        self.rows = []
        self.donors = []                       # small pool of real photos used for splicing edits
        self.seen = set()                      # keys already written (no duplicates in the top-up pass)
        self.flex = False                      # top-up pass: any source may fill any gap
        self.done = set()                      # sources that finished completely
        self.priority = set()                  # --redo: these sources may go past the class total
        for s in SPLITS:
            for c in CLASSES:
                (cfg.data_dir / s / c).mkdir(parents=True, exist_ok=True)

    def quota(self, split, cls, source):
        share = PLAN.get(cls, {}).get(source, 0)
        return int(self.caps[split] * share) if share else 0

    def wants(self, split, cls, source, flexible=False) -> bool:
        if source in ("extra", "more"):   # your own images / datasets are always added, on top of the normal amount
            return True
        base = self.count[(split, cls)] - self.src_count[(split, cls, "extra")] - self.src_count[(split, cls, "more")]
        if base >= self.caps[split] and source not in self.priority:
            return False
        if flexible or self.flex:   # top-up phase: any source may fill what is left
            return True
        return self.src_count[(split, cls, source)] < self.quota(split, cls, source)

    def full(self, cls, source, flexible=False) -> bool:
        return not any(self.wants(s, cls, source, flexible) for s in SPLITS)

    def _resize(self, bgr):
        h, w = bgr.shape[:2]
        s = self.cfg.store_short_side / min(h, w)
        if s < 1:
            bgr = cv2.resize(bgr, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        return bgr

    def add(self, split, cls, source, img, generator="", flexible=False, key=None) -> bool:
        if not self.wants(split, cls, source, flexible):
            return False
        key = key or (str(img) if isinstance(img, (str, Path)) else None)
        if key and key in self.seen:
            return False
        bgr = to_bgr(img)
        if bgr is None or min(bgr.shape[:2]) < 64:
            return False
        bgr = self._resize(bgr)
        n = self.count[(split, cls)]
        path = self.cfg.data_dir / split / cls / f"{source}_{n:06d}.jpg"
        while path.exists():
            n += 1
            path = self.cfg.data_dir / split / cls / f"{source}_{n:06d}.jpg"
        cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        self.count[(split, cls)] += 1
        self.src_count[(split, cls, source)] += 1
        self.rows.append((split, cls, source, generator, str(path.relative_to(self.cfg.data_dir))))
        if key:
            self.seen.add(key)
        if len(self.rows) % 1000 == 0:
            print(f"    {len(self.rows)} images written", flush=True)
            self.save_state()
        if cls == "real" and len(self.donors) < 200 and random.random() < .05:
            self.donors.append(bgr)
        return True

    def add_real_or_edit(self, split, source, img, key) -> bool:
        """Real photos fill the real class first; leftovers become AI-edited examples."""
        if key in self.seen or key + "#edit" in self.seen:
            return False
        if self.add(split, "real", source, img, key=key):
            return True
        if self.wants(split, "ai_edited", "edited") and self.donors:
            bgr = to_bgr(img)
            if bgr is None:
                return False
            bgr = self._resize(bgr)
            seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
            donor = self.donors[seed % len(self.donors)]
            return self.add(split, "ai_edited", "edited", make_edited(bgr, donor, seed), generator="synthetic-edit", key=key + "#edit")
        return False

    # ── resume support ────────────────────────────────────────────────────
    @property
    def state_path(self):
        return self.cfg.data_dir / "state.json"

    def save_state(self):
        st = {"counts": {f"{k[0]}|{k[1]}": v for k, v in self.count.items()},
              "src": {"|".join(k): v for k, v in self.src_count.items()},
              "rows": self.rows, "seen": sorted(self.seen), "done": sorted(self.done),
              "store_short_side": self.cfg.store_short_side, "caps": self.caps}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        tmp.replace(self.state_path)   # atomic: a crash never leaves a half-written state file

    def load_state(self) -> bool:
        if not self.state_path.exists():
            return False
        st = json.loads(self.state_path.read_text())
        for k, v in st["counts"].items():
            self.count[tuple(k.split("|"))] = v
        for k, v in st["src"].items():
            self.src_count[tuple(k.split("|"))] = v
        self.rows = [tuple(r) for r in st["rows"]]
        self.seen = set(st["seen"])
        self.done = set(st.get("done", []))
        if st.get("caps") and not getattr(self.cfg, "caps_explicit", False):
            self.caps = st["caps"]          # keep the size the images were prepared with
        # A source that finished without saving anything (e.g. a failed download) is tried again.
        for name in ("semitruths", "unsplash", "commfor", "commfor_commercial", "nanobanana", "openfake_edit", "openfake", "ff"):
            if name in self.done and not any(k[2] == name and v > 0 for k, v in self.src_count.items()):
                self.done.discard(name)
        # Remove images written after the last save (from the run that stopped).
        keep = {self.cfg.data_dir / r[4] for r in self.rows}
        removed = 0
        for s in SPLITS:
            for c in CLASSES:
                for p in (self.cfg.data_dir / s / c).glob("*.jpg"):
                    if p not in keep:
                        p.unlink(); removed += 1
        # Refill the donor pool used for splice edits.
        for r in [r for r in self.rows if r[1] == "real"][:200]:
            img = cv2.imread(str(self.cfg.data_dir / r[4]))
            if img is not None:
                self.donors.append(img)
        print(f"Resuming: {len(self.rows)} images already prepared"
              + (f", finished sources: {', '.join(sorted(self.done))}" if self.done else "")
              + (f" (removed {removed} half-written files)" if removed else ""))
        return True

    def save_manifest(self):
        with open(self.cfg.data_dir / "manifest.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "class", "source", "generator", "path"])
            w.writerows(self.rows)

    def summary(self) -> str:
        lines = [f"{'class':<14}" + "".join(f"{s:>8}" for s in SPLITS)]
        for c in CLASSES:
            lines.append(f"{c:<14}" + "".join(f"{self.count[(s, c)]:>8}" for s in SPLITS))
        by_src = defaultdict(int)
        for (s, c, src), n in self.src_count.items():
            by_src[f"{c} <- {src}"] += n
        lines.append("\nfrom each source:")
        lines += [f"  {k:<30}{v:>8}" for k, v in sorted(by_src.items())]
        return "\n".join(lines)


def to_bgr(img):
    try:
        if isinstance(img, np.ndarray):
            return img
        if isinstance(img, (str, Path)):
            img = Image.open(img)
        elif isinstance(img, (bytes, bytearray)):
            img = Image.open(io.BytesIO(img))
        elif isinstance(img, dict) and img.get("bytes"):
            img = Image.open(io.BytesIO(img["bytes"]))
        img = ImageOps.exif_transpose(img).convert("RGB")
        return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def _files(folder: Path):
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXT)


# ── Kaggle sources ─────────────────────────────────────────────────────────
def _kaggle(slug: str) -> Path:
    import kagglehub
    return Path(kagglehub.dataset_download(slug))


def src_manjil(w: Writer, log=print):
    root = _kaggle("manjilkarki/deepfake-and-real-images")
    split_map = {"train": "train", "validation": "val", "test": "test"}
    for d in root.rglob("*"):
        if not d.is_dir() or d.name.lower() not in ("real", "fake"):
            continue
        parent = d.parent.name.lower()
        split = split_map.get(parent)
        if not split:
            continue
        fake = d.name.lower() == "fake"
        files = _files(d)
        random.Random(1).shuffle(files)
        for p in files:
            if fake:
                if w.full("face_swap", "manjil"):
                    break
                w.add(split, "face_swap", "manjil", p, "OpenForensics")
            else:
                if w.full("real", "manjil") and not any(w.wants(s, "ai_edited", "edited") for s in SPLITS):
                    break
                w.add_real_or_edit(split, "manjil", p, str(p))
    log("  manjil done")


def src_140k(w: Writer, log=print):
    root = _kaggle("xhlulu/140k-real-and-fake-faces")
    split_map = {"train": "train", "valid": "val", "test": "test"}
    for d in root.rglob("*"):
        if not d.is_dir() or d.name.lower() not in ("real", "fake") or d.parent.name.lower() not in split_map:
            continue
        split = split_map[d.parent.name.lower()]
        fake = d.name.lower() == "fake"
        files = _files(d)
        random.Random(2).shuffle(files)
        for p in files:
            if fake:
                if w.full("ai_generated", "stylegan"):
                    break
                w.add(split, "ai_generated", "stylegan", p, "StyleGAN")
            else:
                if w.full("real", "ffhq"):
                    break
                w.add(split, "real", "ffhq", p, "FFHQ")
    log("  140k faces done")


# ── Hugging Face sources (streamed, nothing huge is downloaded) ────────────
def _stream(name, split="train", config=None):
    """Stream a Hugging Face dataset without downloading all of it.

    Images are kept as compressed bytes (decode=False) until we write them, so
    the shuffle buffer holds ~0.5 MB per image instead of a decoded 3-12 MB
    picture. Without this, the buffer alone could use 6+ GB of RAM and crash
    Colab or an 8 GB laptop."""
    from datasets import Image as HFImage, load_dataset
    ds = load_dataset(name, config, split=split, streaming=True) if config else load_dataset(name, split=split, streaming=True)
    try:
        for col, feat in (ds.features or {}).items():
            if isinstance(feat, HFImage):
                ds = ds.cast_column(col, HFImage(decode=False))
    except Exception:
        pass
    return ds


def _label_names(ds):
    try:
        feat = ds.features.get("label")
        return getattr(feat, "names", None)
    except Exception:
        return None


def src_ff(w: Writer, log=print, limit=200000):
    ds = _stream("terrich1/ff-images-dataset").shuffle(seed=3, buffer_size=1000)
    names = _label_names(ds)
    for i, ex in enumerate(ds):
        if i >= limit or (w.full("real", "ff") and w.full("face_swap", "ff")):
            break
        # "category" holds the method: original, Deepfakes, Face2Face, FaceSwap, NeuralTextures, ...
        # ("label" is only 0 = fake / 1 = real, so it can't be used as the method name).
        lab = ex.get("category") or ex.get("method") or ""
        if not lab:
            raw = ex.get("label", "")
            lab = names[raw] if isinstance(raw, int) and names else ("original" if raw in (1, "1", "REAL", "real") else str(raw))
        lab = str(lab).lower()
        img = ex.get("image") or ex.get("img")
        # FaceForensics++ frames come from 1000 videos: split by video id when we can see it, so
        # frames of one video never end up in both train and test.
        vid = str(ex.get("video_id") or ex.get("video") or ex.get("source") or ex.get("file_name") or i)
        split = split_of("ff" + vid.split("_")[0])
        if "original" in lab or lab in ("real", "pristine"):
            w.add(split, "real", "ff", img, "FF++ original", key=f"ff{i}")
        else:
            w.add(split, "face_swap", "ff", img, f"FF++ {lab}", key=f"ff{i}")
    log(f"  FaceForensics++ frames done (read {i + 1} rows)")


def src_openfake(w: Writer, log=print, limit=400000):
    ds = _stream("ComplexDataLab/OpenFake", config="core").shuffle(seed=4, buffer_size=300)
    for i, ex in enumerate(ds):
        if i >= limit or (w.full("real", "openfake") and w.full("ai_generated", "openfake")):
            break
        lab = str(ex.get("label", "")).lower()
        gen = str(ex.get("model") or ex.get("generator") or "")
        split = split_of(f"of{i}")
        if lab in ("fake", "1", "synthetic"):
            w.add(split, "ai_generated", "openfake", ex.get("image"), gen or "OpenFake", key=f"of{i}")
        elif lab in ("real", "0"):
            w.add_real_or_edit(split, "openfake", ex.get("image"), f"of{i}")
    log("  OpenFake done")


def src_openfake_edit(w: Writer, log=print, limit=30000):
    """Real AI edits: real photos changed by instruction-editing models (FLUX.2, Qwen-Image-Edit, ...)."""
    ds = _stream("ComplexDataLab/OpenFake", config="supplement_edit").shuffle(seed=5, buffer_size=150)
    for i, ex in enumerate(ds):
        if i >= limit or w.full("ai_edited", "openfake_edit"):
            break
        img = ex.get("image") or ex.get("edited_image")
        fam = str(ex.get("edit_family") or ex.get("model") or "AI edit")
        w.add(split_of(f"ofe{i}"), "ai_edited", "openfake_edit", img, fam, key=f"ofe{i}")
    log("  OpenFake AI edits done")


def src_nanobanana(w: Writer, log=print, limit=40000):
    ds = _stream("bitmind/nano-banana")
    for i, ex in enumerate(ds):
        if i >= limit or w.full("ai_generated", "nanobanana"):
            break
        img = ex.get("image") or next((v for v in ex.values() if hasattr(v, "size")), None)
        w.add(split_of(f"nb{i}"), "ai_generated", "nanobanana", img, "Nano Banana", key=f"nb{i}")
    log("  Nano Banana done")


def src_commfor(w: Writer, log=print, limit=500000):
    """Community Forensics (Small): images from thousands of different generators,
    paired with real photos (FFHQ, COCO, landscapes). More generators = a detector
    that copes better with ones it has never seen."""
    ds = _stream("OwensLab/CommunityForensics-Small").shuffle(seed=6, buffer_size=1500)
    for i, ex in enumerate(ds):
        if i >= limit or (w.full("real", "commfor") and w.full("ai_generated", "commfor")):
            break
        data = ex.get("image_data")
        if not data:
            continue
        gen = str(ex.get("model_name") or ex.get("architecture") or "Community Forensics")
        key = f"cf{ex.get('image_name') or i}"
        split = split_of(key)
        if int(ex.get("label", 1)) == 1:
            w.add(split, "ai_generated", "commfor", data, gen[:80], key=key)
        else:
            w.add(split, "real", "commfor", data, "CommFor real", key=key)
    log("  Community Forensics done")


def src_commfor_commercial(w: Writer, log=print, limit=20000):
    """Community Forensics, commercial generators only (closed models like the ones you use)."""
    ds = _stream("OwensLab/CommunityForensics", split="Commercial").shuffle(seed=7, buffer_size=500)
    for i, ex in enumerate(ds):
        if i >= limit or w.full("ai_generated", "commfor_commercial"):
            break
        if int(ex.get("label", 1)) != 1 or not ex.get("image_data"):
            continue
        key = f"cfc{ex.get('image_name') or i}"
        w.add(split_of(key), "ai_generated", "commfor_commercial", ex["image_data"],
              str(ex.get("model_name") or "commercial")[:80], key=key)
    log("  Community Forensics commercial done")


_BAD = re.compile(r'[<>:"|?*\x00-\x1f]')


def _unpack_safe(arc, out: Path):
    """Unpacks a .tar.bz2 one image at a time, renaming files Windows can't store
    (e.g. 'a_pen?.jpeg'). Only image files are written; nothing outside `out`."""
    import tarfile
    with tarfile.open(arc, "r:bz2") as t:
        for m in t:
            if not m.isfile() or Path(m.name).suffix.lower() not in IMG_EXT:
                continue
            parts = [_BAD.sub("_", x).rstrip(". ") or "_" for x in Path(m.name).parts if x not in ("", ".", "..")]
            dest = out.joinpath(*parts)
            if dest.exists():
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            f = t.extractfile(m)
            if f:
                dest.write_bytes(f.read())


def src_semitruths(w: Writer, log=print):
    """Semi-Truths evaluation set: real photos (faces, people, everyday scenes) and the
    same photos with one part changed by diffusion inpainting or prompt editing.
    It is stored as .tar.bz2 archives per source dataset; we fetch only the people-heavy
    ones (CelebAHQ, HumanParsing, OpenImages), unpack them once and delete the archives."""
    import tarfile
    from huggingface_hub import hf_hub_download
    cache = Path(os.environ.get("DEEPSCAN_CACHE", Path.home() / ".cache" / "deepscan")) / "semitruths"
    parts = {"original/images": "original", "inpainting": "inpainting", "p2p": "p2p"}
    for remote, local in parts.items():
        for ds in ("CelebAHQ", "HumanParsing", "OpenImages"):
            out = cache / local / ds
            if (out / ".done").exists():
                continue
            log(f"  Semi-Truths: downloading {remote}/{ds} ...")
            try:
                arc = hf_hub_download("semi-truths/Semi-Truths-Evalset", f"{remote}/{ds}.tar.bz2", repo_type="dataset")
            except Exception as e:
                log(f"  (not available: {remote}/{ds}: {type(e).__name__})")
                continue
            log(f"  Semi-Truths: unpacking {remote}/{ds} (a few minutes) ...")
            out.mkdir(parents=True, exist_ok=True)
            _unpack_safe(arc, out)
            (out / ".done").touch()
            try:
                Path(arc).unlink()            # free the disk space of the archive
            except Exception:
                pass
    files = [p for p in cache.rglob("*") if p.suffix.lower() in IMG_EXT and "mask" not in str(p).lower()]
    random.Random(8).shuffle(files)
    for p in files:
        part = p.relative_to(cache).parts[0]
        # group by source photo so an original and its edits land in the same split
        group = split_of("st" + p.stem.split("_")[0])
        if part == "original":
            if not w.full("real", "semitruths"):
                w.add(group, "real", "semitruths", p, "Semi-Truths original")
        elif not w.full("ai_edited", "semitruths"):
            w.add(group, "ai_edited", "semitruths", p, f"Semi-Truths {part}")
        if w.full("real", "semitruths") and w.full("ai_edited", "semitruths"):
            break
    log(f"  Semi-Truths done ({len(files)} files found)")


def src_unsplash(w: Writer, log=print, limit=25000):
    """Unsplash Lite: ~25,000 modern, high-quality camera photos (free for commercial and
    non-commercial use). They balance the sharp, modern AI pictures, so the model can't
    learn the shortcut "sharp and clean = AI". The photos are fetched one by one."""
    import csv as _csv, urllib.request, zipfile
    cache = Path(os.environ.get("DEEPSCAN_CACHE", Path.home() / ".cache" / "deepscan"))
    cache.mkdir(parents=True, exist_ok=True)
    zpath = cache / "unsplash-lite.zip"
    if not zpath.exists() or zpath.stat().st_size < 1_000_000:
        log("  downloading the Unsplash Lite list (about 700 MB, once) ...")
        tmp = zpath.with_suffix(".part")
        urllib.request.urlretrieve("https://unsplash.com/data/lite/latest", tmp)
        tmp.replace(zpath)
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if Path(n).name.startswith("photos.tsv"))
        rows = list(_csv.DictReader(io.TextIOWrapper(z.open(name), encoding="utf-8"), delimiter="\t"))
    random.Random(9).shuffle(rows)
    from concurrent.futures import ThreadPoolExecutor

    def fetch(r):
        try:
            req = urllib.request.Request(r["photo_image_url"] + "?w=1600&q=90&fm=jpg", headers={"User-Agent": "DeepScan research"})
            return r["photo_id"], urllib.request.urlopen(req, timeout=30).read()
        except Exception:
            return r.get("photo_id"), None

    todo = [r for r in rows[:limit] if r.get("photo_id") and r.get("photo_image_url") and f"us{r['photo_id']}" not in w.seen]
    fails = 0
    with ThreadPoolExecutor(8) as pool:          # 8 photos at a time instead of one by one
        for start in range(0, len(todo), 64):
            if w.full("real", "unsplash"):
                break
            for pid, data in pool.map(fetch, todo[start:start + 64]):
                if data is None:
                    fails += 1
                    if fails > 200:
                        raise RuntimeError("Unsplash keeps failing (internet?)")
                    continue
                w.add(split_of(f"us{pid}"), "real", "unsplash", data, "Unsplash photo", key=f"us{pid}")
    log("  Unsplash done")


def src_more(w: Writer, more_dir: Path, log=print):
    """Other datasets you downloaded yourself (e.g. DF40), sorted into the four class
    folders like my_images. Added in full but not counted as 'your images'."""
    added = {}
    for cls in CLASSES:
        n = 0
        for p in _files(more_dir / cls):
            n += bool(w.add(split_of(f"more/{cls}/{p.parent.name}/{p.name}"), cls, "more", p, more_dir.name,
                            flexible=True, key=str(p)))
        added[cls] = n
    log("  extra datasets added: " + ", ".join(f"{c} {n}" for c, n in added.items()))


def src_extra(w: Writer, extra_dir: Path, log=print):
    """Your own images: extra/real, extra/face_swap, extra/ai_edited, extra/ai_generated."""
    if not extra_dir.exists():
        return
    added = {}
    for cls in CLASSES:
        n = 0
        for p in _files(extra_dir / cls):
            n += bool(w.add(split_of(f"extra/{cls}/{p.name}"), cls, "extra", p, "your images", flexible=True))
        added[cls] = n
    log("  your own images added: " + ", ".join(f"{c} {n}" for c, n in added.items()))


def prepared_side(cfg: Config) -> int:
    """Image size the existing prepared data was saved at (288 before the v3 update)."""
    p = cfg.data_dir / "state.json"
    if p.exists():
        return int(json.loads(p.read_text()).get("store_short_side", 288))
    return 288 if (cfg.data_dir / "manifest.csv").exists() else 0


REDOABLE = {"ff": lambda k: k[:2] == "ff" and k[2:].isdigit(),
            "semitruths": lambda k: "semitruths" in k.lower(),
            "unsplash": lambda k: k.startswith("us")}


def redo(cfg: Config, names: list[str], log=print, keep_existing=False) -> Writer:
    """Deletes what the given sources saved and downloads them again, keeping everything else.
    They are allowed past the class totals, since other sources already filled the gap."""
    bad = [n for n in names if n not in REDOABLE]
    if bad:
        raise SystemExit(f"--redo works for: {', '.join(REDOABLE)} (not {', '.join(bad)})")
    w = Writer(cfg)
    if not w.load_state():
        raise SystemExit("No saved progress found. Run prepare first.")
    names = set(names)
    keep, removed = [], 0
    for r in w.rows:
        if r[2] in names and not keep_existing:
            (cfg.data_dir / r[4]).unlink(missing_ok=True)
            w.count[(r[0], r[1])] -= 1
            w.src_count[(r[0], r[1], r[2])] -= 1
            removed += 1
        else:
            keep.append(r)
    w.rows = keep
    if not keep_existing:
        w.seen = {k for k in w.seen if not any(REDOABLE[n](k) for n in names)}
    w.done -= names
    w.priority = names
    if keep_existing:
        log(f"Continuing: {', '.join(sorted(names))} (images already saved are kept and skipped) ...")
    else:
        log(f"Removed {removed} images from: {', '.join(sorted(names))}. Downloading them again ...")
    fns = {"ff": src_ff, "semitruths": src_semitruths, "unsplash": src_unsplash}
    for n in ["ff", "semitruths", "unsplash"]:
        if n not in names:
            continue
        log(f"Downloading {n} ...")
        try:
            fns[n](w, log=log)
            w.done.add(n)
        except Exception as e:
            log(f"  {n} failed: {type(e).__name__}: {e}. Run the same command again to retry.")
        w.save_state()
    rebalance(w, log)
    w.save_state()
    w.save_manifest()
    log("\n" + w.summary())
    return w


def rebalance(w: Writer, log=print):
    """After a source was added back, a class can be over its total. Remove the
    images that only filled gaps (sources above their own share, e.g. synthetic
    edits or extra Manjil photos) until the class is back to its total."""
    by = defaultdict(list)
    for i, r in enumerate(w.rows):
        by[(r[0], r[1])].append(i)
    drop = set()
    for (split, cls), idx in by.items():
        mine = ("extra", "more")
        over = sum(1 for i in idx if w.rows[i][2] not in mine) - w.caps[split]
        if over <= 0:
            continue
        # sources furthest above their share give back first, newest images first
        excess = {src: w.src_count[(split, cls, src)] - w.quota(split, cls, src)
                  for src in {w.rows[i][2] for i in idx} if src not in mine}
        for i in reversed(idx):
            if over <= 0:
                break
            src = w.rows[i][2]
            if src in mine or excess.get(src, 0) <= 0:
                continue
            drop.add(i); excess[src] -= 1; over -= 1
    if len(drop) > 0.15 * len(w.rows):
        log(f"Not rebalancing: it would remove {len(drop)} of {len(w.rows)} images. "
            "Check --per-class matches the number you prepared with.")
        return
    for i in drop:
        r = w.rows[i]
        (w.cfg.data_dir / r[4]).unlink(missing_ok=True)
        w.count[(r[0], r[1])] -= 1
        w.src_count[(r[0], r[1], r[2])] -= 1
    if drop:
        w.rows = [r for i, r in enumerate(w.rows) if i not in drop]
        log(f"Rebalanced: removed {len(drop)} gap-filler images so each class keeps its planned mix.")


def refill(cfg: Config, log=print, sources=None, extra_dir=None, more_dir=None) -> Writer:
    """Runs every source again up to the class totals, skipping images already saved.
    Used to fill back up after images were removed."""
    w = Writer(cfg)
    if not w.load_state():
        raise SystemExit("No saved progress found. Run prepare first.")
    w.done = set()
    w.save_state()
    return build(cfg, extra_dir=extra_dir, sources=sources, log=log, more_dir=more_dir)


def add_extra(cfg: Config, extra_dir: Path | None, log=print, more_dir: Path | None = None) -> Writer:
    """Adds your own images to data that is already prepared (no downloading)."""
    w = Writer(cfg)
    if not w.load_state():
        # Older data without a progress file: rebuild the list from manifest.csv.
        man = cfg.data_dir / "manifest.csv"
        if not man.exists():
            raise SystemExit("No prepared images found. Run prepare first.")
        with open(man, newline="") as f:
            rows = list(csv.reader(f))[1:]
        w.rows = [tuple(r) for r in rows]
        for r in rows:
            w.count[(r[0], r[1])] += 1
            w.src_count[(r[0], r[1], r[2])] += 1
    if extra_dir:
        src_extra(w, Path(extra_dir), log=log)
    if more_dir:
        src_more(w, Path(more_dir), log=log)
    w.save_state()
    w.save_manifest()
    log("\n" + w.summary())
    return w


def build(cfg: Config, extra_dir: Path | None = None, sources=None, log=print, more_dir: Path | None = None) -> Writer:
    random.seed(cfg.seed)
    w = Writer(cfg)
    w.load_state()
    # Your own images go in first and always fit (they are added on top of the caps),
    # so you can also run "prepare --extra <folder>" again later to add more.
    if extra_dir:
        src_extra(w, Path(extra_dir), log=log)
        w.save_state()
    if more_dir:
        src_more(w, Path(more_dir), log=log)
        w.save_state()
    steps = [("manjil", src_manjil), ("140k", src_140k), ("ff", src_ff), ("openfake", src_openfake),
             ("openfake_edit", src_openfake_edit), ("nanobanana", src_nanobanana),
             ("commfor", src_commfor), ("commfor_commercial", src_commfor_commercial), ("semitruths", src_semitruths),
             ("unsplash", src_unsplash)]
    for name, fn in steps:
        if sources and name not in sources:
            continue
        if name in w.done:
            log(f"{name}: already finished, skipping")
            continue
        log(f"Downloading {name} ...")
        try:
            fn(w, log=log)
            w.done.add(name)
        except Exception as exc:  # one broken source must not stop the rest
            log(f"  ! {name} skipped: {exc.__class__.__name__}: {exc}")
        w.save_state()
    # Top-up pass: if a source came up short (or failed), let the others fill
    # the gap, e.g. more OpenFake images if Nano Banana couldn't be reached.
    short = lambda: [(s, c) for s in SPLITS for c in CLASSES
                     if w.count[(s, c)] - w.src_count[(s, c, "extra")] - w.src_count[(s, c, "more")] < w.caps[s]]
    if short() and "topup" not in w.done:
        log("Filling gaps from the other sources ...")
        w.flex = True
        # Local Kaggle files first (already on disk, no internet needed), then streamed sources.
        for name, fn in [("manjil", src_manjil), ("140k", src_140k), ("openfake", src_openfake), ("commfor", src_commfor), ("ff", src_ff)]:
            if not short() or (sources and name not in sources):
                continue
            try:
                fn(w, log=lambda *_: None)
            except Exception as exc:
                log(f"  ! top-up from {name} skipped: {exc.__class__.__name__}")
        w.flex = False
        w.done.add("topup")
        w.save_state()
    if short():
        log("Some classes are still short. Training balances them with weighted sampling.")
    w.save_manifest()
    log("\n" + w.summary())
    return w


def build_from_folder(cfg: Config, folder: Path, log=print) -> Writer:
    """Offline mode: folder/<class>/* images you already have. Used for tests."""
    w = Writer(cfg)
    for cls in CLASSES:
        for p in _files(Path(folder) / cls):
            w.add(split_of(str(p)), cls, "local", p, "local", flexible=True)
    w.save_manifest()
    log(w.summary())
    return w
