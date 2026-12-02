"""Train DeepScan on your own computer from the VS Code terminal.

Defaults are set for a laptop with 8 GB RAM and a 4 GB GPU (GTX 1650):
10,000 images per class, batch 24, 2 data workers.

    python train_local.py check                                   # is the GPU ready?
    python train_local.py prepare --kaggle-token YOUR_TOKEN       # download images (once)
    python train_local.py all --model scratch                     # train + test + export
    python train_local.py all --model finetuned                   # second model
    python train_local.py ensemble                                # mix the two (optional)

Stopped or crashed? Run the same command again: it continues where it stopped
(prepare remembers which datasets are finished and how many images are written).
"""
import argparse
import json
import os
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check():
    import torch
    print("PyTorch", torch.__version__)
    if not torch.cuda.is_available():
        print("No GPU found. Install the CUDA build of PyTorch (see docs/TRAIN_ON_LAPTOP.md) and update the NVIDIA driver.")
        return
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name}, {p.total_memory / 1024**3:.1f} GB")
    free = shutil.disk_usage(HERE).free / 1024**3
    print(f"Free disk space here: {free:.0f} GB (the download needs about 20 GB)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["check", "prepare", "train", "test", "export", "all", "ensemble"])
    p.add_argument("--model", default="scratch", choices=["scratch", "finetuned"])
    p.add_argument("--arch", default="efficientnet_b0", help="backbone for --model finetuned (efficientnet_b0 fits 4 GB)")
    p.add_argument("--data", default=str(HERE / "data"))
    p.add_argument("--out", default=str(HERE / "runs"))
    p.add_argument("--per-class", type=int, default=None, help="training images per class (default: what you prepared with, else 10000)")
    p.add_argument("--refill", action="store_true", help="prepare: fill every class back up to --per-class, keeping what is there")
    p.add_argument("--epochs", type=int, default=0, help="default: 12 for scratch, 8 for finetuned")
    p.add_argument("--batch", type=int, default=24, help="halved automatically if the GPU runs out of memory")
    p.add_argument("--workers", type=int, default=2, help="keep 2 on 8 GB RAM")
    p.add_argument("--hours", type=float, default=12, help="stop cleanly after this many hours")
    p.add_argument("--vram-limit", type=float, default=0, help="use at most this share of GPU memory, e.g. 0.6 leaves room for Photoshop")
    p.add_argument("--no-amp", action="store_true", help="full precision (automatic on GTX 16xx cards)")
    p.add_argument("--kaggle-token", help="token from kaggle.com/settings > API > Generate New Token")
    p.add_argument("--extra", help="folder with your own images in real/, face_swap/, ai_edited/, ai_generated/")
    p.add_argument("--continue-source", dest="cont", default="", help="prepare: continue these sources without deleting what they saved, e.g. ff,semitruths")
    p.add_argument("--redo", default="", help="prepare: delete and download again only these sources, e.g. ff,semitruths")
    p.add_argument("--more", help="other datasets you downloaded (e.g. DF40), sorted into the same four folders")
    p.add_argument("--fresh", action="store_true", help="prepare: delete prepared images and start again; train/all: train a new model from zero")
    p.add_argument("--skip", default="", help="sources to leave out, comma separated: manjil,140k,ff,openfake,openfake_edit,nanobanana")
    a = p.parse_args()

    if a.step == "check":
        return check()

    token_file = HERE / ".kaggle_token"          # remembered so you type it only once (git-ignored)
    if a.kaggle_token:
        token_file.write_text(a.kaggle_token.strip())
    if token_file.exists():
        os.environ["KAGGLE_API_TOKEN"] = token_file.read_text().strip()

    from deepscan_train.config import Config
    if a.step == "ensemble":
        from deepscan_train.ensemble import best_weights
        out = Path(a.out)
        best_weights(out / "scratch" / "val_logits.npz", out / "finetuned" / "val_logits.npz", out / "ensemble.json")
        return

    caps_explicit = a.per_class is not None
    if a.per_class is None:   # use what the images were prepared with
        try:
            st = json.loads((Path(a.data) / "state.json").read_text())
            a.per_class = int(st.get("caps", {}).get("train", 10000))
        except Exception:
            a.per_class = 10000
    per_eval = max(500, a.per_class // 8)
    cfg = Config(model=a.model, finetune_arch=a.arch, data_dir=a.data, out_dir=a.out,
                 per_class_train=a.per_class, per_class_val=per_eval, per_class_test=per_eval,
                 epochs=a.epochs or (12 if a.model == "scratch" else 8), batch_size=a.batch,
                 workers=a.workers, time_budget_min=int(a.hours * 60), amp=not a.no_amp)
    cfg.caps_explicit = caps_explicit

    # Existing prepared images decide the size (288 px from v2, 512 px from a fresh v3 prepare),
    # so training, testing and the exported model all match them.
    from deepscan_train.data_sources import prepared_side
    side = prepared_side(cfg)
    if side and not (a.step == "prepare" and a.fresh):
        cfg.store_short_side = side

    if a.step == "prepare":
        from deepscan_train import data_sources
        if a.fresh:
            shutil.rmtree(a.data, ignore_errors=True)
        elif (Path(a.data) / "manifest.csv").exists():
            if a.refill:
                data_sources.refill(cfg, sources=[x for x in ["manjil", "140k", "ff", "openfake", "openfake_edit", "nanobanana",
                                                              "commfor", "commfor_commercial", "semitruths", "unsplash"]
                                                  if x not in {y.strip() for y in a.skip.split(",") if y.strip()}],
                                    extra_dir=Path(a.extra) if a.extra else None, more_dir=Path(a.more) if a.more else None)
                print("\nDone. Next:  python train_local.py all --fresh --model scratch ...")
                return
            if a.redo:
                data_sources.redo(cfg, [x.strip() for x in a.redo.split(",") if x.strip()])
            if a.cont:
                data_sources.redo(cfg, [x.strip() for x in a.cont.split(",") if x.strip()], keep_existing=True)
            if a.extra or a.more:   # quick route: keep the images you already have, add yours at the same size
                data_sources.add_extra(cfg, Path(a.extra) if a.extra else None, more_dir=Path(a.more) if a.more else None)
                print("\nYour images were added.")
            if a.redo or a.cont or a.extra or a.more:
                print("Next:  python train_local.py all --fresh --model scratch ...")
                return
            print("Images are already prepared. Use --fresh to prepare them again from zero,\n"
                  "or --extra FOLDER to add your own images to them.")
            return
        if not os.environ.get("KAGGLE_API_TOKEN"):
            raise SystemExit("Add your Kaggle token once:  python train_local.py prepare --kaggle-token YOUR_TOKEN")
        all_sources = ["manjil", "140k", "ff", "openfake", "openfake_edit", "nanobanana", "commfor", "commfor_commercial", "semitruths", "unsplash"]
        skip = {x.strip() for x in a.skip.split(",") if x.strip()}
        use = [s for s in all_sources if s not in skip]
        if skip:
            print("Skipping:", ", ".join(sorted(skip)), "| using:", ", ".join(use))
        data_sources.build(cfg, extra_dir=Path(a.extra) if a.extra else None, sources=use,
                           more_dir=Path(a.more) if a.more else None)
        print("\nDone. Next:  python train_local.py all --model scratch")
        return

    if not (Path(a.data) / "manifest.csv").exists():
        raise SystemExit("No images yet. Run:  python train_local.py prepare --kaggle-token YOUR_TOKEN")
    import torch
    if a.vram_limit and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(min(0.95, max(0.2, a.vram_limit)), 0)
        print(f"Using at most {a.vram_limit * 100:.0f}% of GPU memory")
    from deepscan_train import evaluate, export, train
    if a.step in ("train", "all"):
        if a.fresh:   # throw away the old checkpoints of this model (e.g. v2) and start again
            for f in ("last.pt", "best.pt"):
                (cfg.run_dir / f).unlink(missing_ok=True)
        train.train(cfg)
    if a.step in ("test", "all"):
        evaluate.test(cfg)
    if a.step in ("export", "all"):
        onnx_path, meta_path = export.export(cfg)
        print(f"\nCopy these two files into backend\\models\\ and restart the server:\n  {onnx_path}\n  {meta_path}")


# The guard matters on Windows: data-loading workers re-import this file.
if __name__ == "__main__":
    main()
