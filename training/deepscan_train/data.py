"""PyTorch datasets with augmentations that match how photos get shared
(re-compressed, resized, slightly blurred), so the model doesn't learn
shortcuts that break on WhatsApp-quality images."""
from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .config import CLASSES

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class RandomJPEG:
    def __init__(self, p=0.5, q=(55, 95)):
        self.p, self.q = p, q

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=random.randint(*self.q))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomBlur:
    def __init__(self, p=0.15):
        self.p = p

    def __call__(self, img):
        return img.filter(ImageFilter.GaussianBlur(random.uniform(0.3, 1.2))) if random.random() < self.p else img


class RandomRescale:
    """Shrink and re-enlarge, like an image that was resized by an app."""
    def __init__(self, p=0.2):
        self.p = p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        w, h = img.size
        f = random.uniform(0.5, 0.9)
        return img.resize((max(32, int(w * f)), max(32, int(h * f))), Image.BILINEAR).resize((w, h), Image.BILINEAR)


class NativeOrResized:
    """Half the time: a crop at the stored resolution, where the tiny pixel
    patterns of AI generators and upscalers survive. Otherwise: the usual
    resized crop of most of the picture, which teaches faces and lighting."""
    def __init__(self, size, p_native=0.5):
        self.native = T.RandomCrop(size, pad_if_needed=True, padding_mode="reflect")
        self.resized = T.RandomResizedCrop(size, scale=(0.45, 1.0), ratio=(0.85, 1.18))
        self.p = p_native

    def __call__(self, img):
        return self.native(img) if random.random() < self.p else self.resized(img)


def train_tf(size, p_native=0.5):
    return T.Compose([
        NativeOrResized(size, p_native),
        T.RandomHorizontalFlip(),
        RandomRescale(), RandomBlur(), RandomJPEG(),
        T.RandomApply([T.ColorJitter(0.15, 0.15, 0.1, 0.02)], p=0.3),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def eval_tf(size):
    # Same as the server: resize the whole picture to size x size (no crop).
    return T.Compose([T.Resize((size, size), antialias=True), T.ToTensor(), T.Normalize(MEAN, STD)])


def tile_boxes(w, h, size, max_tiles=4):
    """Fixed, spread-out crop positions at native resolution (same as the server)."""
    if w < size or h < size:
        return []
    nx = 1 if w < size * 1.5 else 2
    ny = 1 if h < size * 1.5 else 2
    xs = [0] if nx == 1 else [round((w - size) * f) for f in (0.2, 0.8)]
    ys = [0] if ny == 1 else [round((h - size) * f) for f in (0.2, 0.8)]
    if nx == 1:
        xs = [(w - size) // 2]
    if ny == 1:
        ys = [(h - size) // 2]
    return [(x, y, x + size, y + size) for y in ys for x in xs][:max_tiles]


class TileDataset(Dataset):
    """For testing like the server does: the whole picture resized, plus up to
    four native-resolution tiles. Returns a (views, 3, s, s) tensor."""
    def __init__(self, root: Path, split: str, size: int, max_tiles=4):
        self.base = FolderDataset(root, split, None)
        self.items = self.base.items
        self.size, self.max_tiles = size, max_tiles
        self.norm = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        s = self.size
        views = [self.norm(img.resize((s, s), Image.BILINEAR))]
        boxes = tile_boxes(*img.size, s, self.max_tiles)
        views += [self.norm(img.crop(b)) for b in boxes]
        while len(views) < 1 + self.max_tiles:      # pad so batches stack; padded views are masked out
            views.append(torch.zeros_like(views[0]))
        return torch.stack(views), torch.tensor(1 + len(boxes)), y


class FolderDataset(Dataset):
    def __init__(self, root: Path, split: str, tf):
        self.items = []
        for i, c in enumerate(CLASSES):
            d = Path(root) / split / c
            if d.exists():
                self.items += [(p, i) for p in sorted(d.iterdir()) if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]
        self.tf = tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        try:
            img = Image.open(p).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        return self.tf(img), y

    def class_counts(self):
        counts = np.zeros(len(CLASSES), int)
        for _, y in self.items:
            counts[y] += 1
        return counts


def loaders(cfg, batch_size):
    tr = FolderDataset(cfg.data_dir, "train", train_tf(cfg.image_size, getattr(cfg, "native_crop_p", 0.5)))
    va = FolderDataset(cfg.data_dir, "val", eval_tf(cfg.image_size))
    counts = tr.class_counts()
    # Balanced sampling: every class is seen equally often even if one is short.
    w = 1.0 / np.maximum(counts, 1)
    # Your own images (extra_*) are the closest to what you will scan, so show them more often.
    boost = getattr(cfg, "extra_weight", 1.0)
    sw = [w[y] * (boost if p.name.startswith("extra_") else 1.0) for p, y in tr.items]
    sampler = WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), num_samples=len(tr), replacement=True)
    kw = dict(num_workers=cfg.workers, pin_memory=torch.cuda.is_available(), persistent_workers=cfg.workers > 0)
    return (DataLoader(tr, batch_size=batch_size, sampler=sampler, drop_last=True, **kw),
            DataLoader(va, batch_size=batch_size * 2, shuffle=False, **kw), counts)
