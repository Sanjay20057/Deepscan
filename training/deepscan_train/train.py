"""Training loop built for free Colab: mixed precision, a checkpoint on Google
Drive after every epoch, automatic resume, automatic batch-size reduction if
the GPU runs out of memory, and a time budget so it stops cleanly before
Colab disconnects."""
from __future__ import annotations

import csv
import json
import math
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .config import Config
from .data import loaders
from .models import build_model, count_params


def _seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def _param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or n.endswith(".bias") else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def predict(model, loader, device, amp=True):
    model.eval()
    logits, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            out = model(x.to(device, non_blocking=True))
        logits.append(out.float().cpu())
        labels.append(y)
    return torch.cat(logits).numpy(), torch.cat(labels).numpy()


def metrics(logits, labels):
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    pred = probs.argmax(1)
    acc4 = float((pred == labels).mean())
    fake_p = 1 - probs[:, 0]
    acc2 = float(((fake_p >= 0.5) == (labels != 0)).mean())
    per_class = {i: float((pred[labels == i] == i).mean()) if (labels == i).any() else None for i in range(probs.shape[1])}
    return {"acc_4class": acc4, "acc_real_vs_fake": acc2, "per_class_recall": per_class}


def train(cfg: Config, log=print):
    _seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = cfg.run_dir
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else ""
    log(f"Device: {device}  ({gpu or 'CPU only, this will be slow'})")
    use_amp = cfg.amp and device.type == "cuda"
    if use_amp and "GTX 16" in gpu:
        # GTX 1650/1660 cards are known to produce NaN values in half precision.
        use_amp = False
        log("GTX 16xx card found: using full precision (slower but stable)")

    model = build_model(cfg.model, cfg.finetune_arch, pretrained=cfg.pretrained).to(device).to(memory_format=torch.channels_last)
    log(f"Model: {cfg.model} ({cfg.finetune_arch if cfg.model != 'scratch' else 'ScratchNet'}), {count_params(model)} parameters")
    opt = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr)
    # EMA: a slowly-moving average of the weights. It is usually steadier and generalises a bit better.
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(cfg.ema), use_buffers=True) if cfg.ema else None
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)

    bs = cfg.batch_size
    tr_loader, va_loader, counts = loaders(cfg, bs)
    log(f"Training images per class: {dict(zip(cfg.classes, counts.tolist()))}  |  validation images: {len(va_loader.dataset)}")
    if counts.min() == 0:
        log("WARNING: a class has no training images. Check the data step above.")

    steps_per_epoch = len(tr_loader)
    total = steps_per_epoch * cfg.epochs
    warm = steps_per_epoch
    lr_at = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    start_epoch, best, bad_epochs, history = 0, -1.0, 0, []
    last_ckpt = run / "last.pt"
    if last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if ema is not None and ck.get("ema"):
            ema.load_state_dict(ck["ema"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad_epochs, history = ck["epoch"] + 1, ck["best"], ck.get("bad_epochs", 0), ck.get("history", [])
        bs = ck.get("batch_size", bs)
        if bs != cfg.batch_size:
            tr_loader, va_loader, _ = loaders(cfg, bs)
        log(f"Resuming from epoch {start_epoch + 1} (best so far {best:.4f})")
    if start_epoch >= cfg.epochs:
        log("Training already finished. Delete last.pt in the run folder to train again.")
        return run / "best.pt"

    t0 = time.time()
    budget = cfg.time_budget_min * 60
    epoch = start_epoch
    while epoch < cfg.epochs:
        model.train()
        seen, loss_sum, correct, stopped, nan_steps = 0, 0.0, 0, False, 0
        te = time.time()
        try:
            for i, (x, y) in enumerate(tr_loader):
                x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
                y = y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(x)
                    loss = crit(out, y)
                if not torch.isfinite(loss):   # skip a bad batch instead of corrupting the weights
                    nan_steps += 1
                    if nan_steps > 20:
                        raise RuntimeError("Loss became NaN repeatedly. Run again with --no-amp.")
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update(); sched.step()
                if ema is not None:
                    ema.update_parameters(model)
                seen += y.numel(); loss_sum += loss.item() * y.numel(); correct += (out.argmax(1) == y).sum().item()
                if i % 100 == 0:
                    log(f"  epoch {epoch + 1} step {i}/{steps_per_epoch}  loss {loss_sum / seen:.3f}  acc {correct / seen:.3f}  "
                        f"{seen / (time.time() - te):.0f} img/s")
                if time.time() - t0 > budget:
                    stopped = True
                    break
        except torch.OutOfMemoryError:
            del x, y
            torch.cuda.empty_cache()
            bs = max(8, bs // 2)
            log(f"GPU ran out of memory, retrying this epoch with batch size {bs}")
            tr_loader, va_loader, _ = loaders(cfg, bs)
            steps_per_epoch = len(tr_loader)
            continue
        if stopped:
            log(f"Time budget of {cfg.time_budget_min} min reached. Saving and stopping. Run this cell again in a new session to continue.")
            # Don't count a half epoch: save the state so the next session redoes it.
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                        "ema": ema.state_dict() if ema is not None else None,
                        "epoch": epoch - 1, "best": best, "bad_epochs": bad_epochs, "history": history, "batch_size": bs}, last_ckpt)
            break

        logits, labels = predict(model, va_loader, device, use_amp)
        m = metrics(logits, labels)
        keep = model
        if ema is not None:   # check the averaged weights too and keep whichever is better
            e_logits, _ = predict(ema.module, va_loader, device, use_amp)
            em = metrics(e_logits, labels)
            if em["acc_real_vs_fake"] + 0.25 * em["acc_4class"] > m["acc_real_vs_fake"] + 0.25 * m["acc_4class"]:
                logits, m, keep = e_logits, em, ema.module
                log("  (averaged weights scored better this epoch)")
        row = {"epoch": epoch + 1, "train_loss": round(loss_sum / max(seen, 1), 4), "train_acc": round(correct / max(seen, 1), 4),
               "val_acc_4class": round(m["acc_4class"], 4), "val_acc_real_vs_fake": round(m["acc_real_vs_fake"], 4),
               "minutes": round((time.time() - t0) / 60, 1)}
        history.append(row)
        log(f"Epoch {epoch + 1}: val real-vs-fake {m['acc_real_vs_fake']:.4f}  val 4-class {m['acc_4class']:.4f}  "
            f"per class {[None if v is None else round(v, 3) for v in m['per_class_recall'].values()]}")
        score = m["acc_real_vs_fake"] + 0.25 * m["acc_4class"]
        if score > best:
            best, bad_epochs = score, 0
            torch.save({"model": keep.state_dict(), "metrics": m, "epoch": epoch + 1, "config": cfg.to_dict()}, run / "best.pt")
            np.savez_compressed(run / "val_logits.npz", logits=logits, labels=labels,
                                paths=np.array([str(p.relative_to(cfg.data_dir)) for p, _ in va_loader.dataset.items]))
            log("  saved new best model")
        else:
            bad_epochs += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "epoch": epoch, "best": best, "bad_epochs": bad_epochs, "history": history, "batch_size": bs}, last_ckpt)
        with open(run / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            w.writeheader(); w.writerows(history)
        if bad_epochs >= cfg.patience:
            log(f"No improvement for {cfg.patience} epochs, stopping early.")
            break
        epoch += 1
    return run / "best.pt"
