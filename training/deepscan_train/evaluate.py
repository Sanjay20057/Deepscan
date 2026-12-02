"""Test-set scores, confusion matrix, and a check on your own photos."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader

from .config import CLASSES, Config
from .data import TileDataset
from .models import build_model
from .train import metrics, predict


def load(cfg: Config, device=None):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg.model, cfg.finetune_arch, pretrained=False).to(device)
    ck = torch.load(cfg.run_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    return model.eval(), device


def test(cfg: Config, log=print) -> dict:
    model, device = load(cfg)
    # Scored exactly like the server: whole picture + native-resolution tiles, averaged.
    ds = TileDataset(cfg.data_dir, "test", cfg.image_size)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    logits, labels = _predict_tiles(model, DataLoader(ds, batch_size=max(1, cfg.batch_size // 4), num_workers=cfg.workers),
                                    device, cfg.amp and "GTX 16" not in gpu)
    m = metrics(logits, labels)
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    # Separate score on your own images (extra_*), the number that matters most for your use.
    own = np.array([p.name.startswith("extra_") for p, _ in ds.items])
    if own.sum() >= 10:
        mo = metrics(logits[own], labels[own])
        m["own_images"] = {"count": int(own.sum()), **mo}
        log(f"YOUR IMAGES ({int(own.sum())}): real-vs-fake accuracy {mo['acc_real_vs_fake'] * 100:.2f}%   4-class {mo['acc_4class'] * 100:.2f}%")
    try:
        from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
        m["auc_real_vs_fake"] = float(roc_auc_score(labels != 0, 1 - probs[:, 0]))
        cm = confusion_matrix(labels, probs.argmax(1), labels=list(range(len(CLASSES))))
        m["confusion_matrix"] = cm.tolist()
        log(classification_report(labels, probs.argmax(1), labels=list(range(len(CLASSES))), target_names=CLASSES, digits=3, zero_division=0))
        _plot_cm(cm, cfg.run_dir / "confusion_matrix.png", f"{cfg.model} model, test set")
    except Exception as exc:
        log(f"(skipped extra metrics: {exc})")
    log(f"TEST  real-vs-fake accuracy {m['acc_real_vs_fake'] * 100:.2f}%   4-class accuracy {m['acc_4class'] * 100:.2f}%"
        + (f"   AUC {m['auc_real_vs_fake']:.4f}" if "auc_real_vs_fake" in m else ""))
    (cfg.run_dir / "test_metrics.json").write_text(json.dumps(m, indent=2))
    return m


@torch.no_grad()
def _predict_tiles(model, loader, device, amp=True):
    out_logits, out_labels = [], []
    for views, nview, y in loader:
        b, v = views.shape[:2]
        x = views.view(b * v, *views.shape[2:]).to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp and device.type == "cuda"):
            p = torch.softmax(model(x).float(), 1).view(b, v, -1).cpu()
        mask = (torch.arange(v)[None, :] < nview[:, None]).float()
        full = p[:, 0]
        tiles = (p[:, 1:] * mask[:, 1:, None]).sum(1) / mask[:, 1:].sum(1, keepdim=True).clamp(min=1)
        has_tiles = (nview > 1).float()[:, None]
        prob = has_tiles * 0.5 * (full + tiles) + (1 - has_tiles) * full
        out_logits.append(torch.log(prob.clamp(min=1e-7)))
        out_labels.append(torch.as_tensor(y))
    return torch.cat(out_logits).numpy(), torch.cat(out_labels).numpy()


def _plot_cm(cm, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=140)
    ax.imshow(norm, cmap="Greens", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > .5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


@torch.no_grad()
def own_photos(cfg: Config, folder: Path, log=print) -> dict:
    """folder/real/* and folder/fake/* : your own known-real and known-fake files.
    Videos are checked on 8 frames each (average score)."""
    import cv2
    model, device = load(cfg)
    tf = eval_tf(cfg.image_size)
    rows = []
    for truth in ("real", "fake"):
        for p in sorted((Path(folder) / truth).glob("*")):
            frames = []
            if p.suffix.lower() in (".mp4", ".mov", ".webm", ".mkv", ".avi"):
                cap = cv2.VideoCapture(str(p)); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                for k in np.linspace(0, max(0, n - 2), 8).astype(int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, fr = cap.read()
                    if ok: frames.append(Image.fromarray(fr[:, :, ::-1]))
                cap.release()
            else:
                try: frames = [ImageOps.exif_transpose(Image.open(p)).convert("RGB")]
                except Exception: continue
            if not frames:
                continue
            x = torch.stack([tf(f) for f in frames]).to(device)
            pr = torch.softmax(model(x).float(), 1).mean(0).cpu().numpy()
            fake = float(1 - pr[0])
            rows.append((p.name, truth, fake, CLASSES[int(pr.argmax())]))
    if not rows:
        log("No files found. Put them in real/ and fake/ folders.")
        return {}
    acc = np.mean([(f >= .5) == (t == "fake") for _, t, f, _ in rows])
    for name, t, f, c in rows:
        ok = "OK " if (f >= .5) == (t == "fake") else "MISS"
        log(f"  {ok} {t:<4} fake={f:.2f}  top class={c:<13} {name}")
    log(f"Your files: {acc * 100:.1f}% correct ({len(rows)} files)")
    return {"accuracy": float(acc), "n": len(rows)}
