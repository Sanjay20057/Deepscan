"""Builds DeepScan_Training.ipynb (run: python make_notebook.py)."""
import json

cells = []
md = lambda s: cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# DeepScan model training

This notebook trains **one** DeepScan model per run:

| Run it in | Set `MODEL =` | What it trains |
|---|---|---|
| Google account 1 | `"scratch"` | Our own two-branch CNN, trained from zero |
| Google account 2 | `"finetuned"` | ConvNeXt-Tiny (ImageNet) fine-tuned for deepfakes |

Before you start: **Runtime → Change runtime type → T4 GPU**, then run the cells top to bottom (or **Runtime → Run all**).

Everything important is saved to your Google Drive in `MyDrive/DeepScan/`, so if Colab disconnects, just open the notebook again and run all cells: it continues where it stopped.
""")

md("## 1. Settings")
code("""
MODEL = "scratch"          # "scratch" in account 1, "finetuned" in account 2

PER_CLASS_TRAIN = 20000    # images per class for training (lower = faster)
EPOCHS = 12                # the scratch model needs more epochs; 8 is enough for "finetuned"
TIME_BUDGET_MIN = 150      # training stops cleanly after this many minutes (Colab free limit is a few hours)
SAVE_DATA_TO_DRIVE = True  # keeps the prepared images on Drive (about 3 GB) so a resumed session skips the download
QUICK_TEST = False         # True = tiny run (5 minutes) just to check everything works
""")

md("## 2. Check the GPU")
code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
import torch
assert torch.cuda.is_available(), "No GPU. Go to Runtime > Change runtime type > T4 GPU, then run again."
print("PyTorch", torch.__version__, "on", torch.cuda.get_device_name(0))
""")

md("## 3. Connect Google Drive\nA pop-up asks for permission. Choose the same Google account you are using for Colab.")
code("""
from google.colab import drive
drive.mount('/content/drive')
from pathlib import Path
DRIVE = Path('/content/drive/MyDrive/DeepScan')
DRIVE.mkdir(parents=True, exist_ok=True)
print('Your files go to:', DRIVE)
""")

md("""
## 4. Get the training code
Upload the repo's `training` folder to `MyDrive/DeepScan/training` (drag the folder into drive.google.com).
If you pushed the repo to GitHub, paste its address in `REPO_URL` instead.
""")
code("""
REPO_URL = ""   # e.g. "https://github.com/your-name/deepscan.git" (leave empty to use the Drive folder)
import sys, shutil, os
if REPO_URL:
    !rm -rf /content/deepscan && git clone -q $REPO_URL /content/deepscan
    CODE = Path('/content/deepscan/training')
else:
    CODE = DRIVE / 'training'
assert (CODE / 'deepscan_train').exists(), f"Can't find {CODE}/deepscan_train. Upload the training folder to {DRIVE}."
sys.path.insert(0, str(CODE))
!pip -q install timm "kagglehub>=0.4.1" "datasets>=2.19" onnx onnxruntime
print('Code ready from', CODE)
""")

md("""
## 5. Kaggle token
On kaggle.com: profile picture → **Settings** → **API** → **Generate New Token** → copy it.

Then either add it as a Colab secret named `KAGGLE_API_TOKEN` (key icon on the left, Notebook access ON),
or just run this cell and paste it in the box that appears. **No username is needed.**
""")
code("""
import os, json
from getpass import getpass
token, saved = None, DRIVE / 'kaggle_token.txt'
try:
    from google.colab import userdata
    token = userdata.get('KAGGLE_API_TOKEN')
    print('Token loaded from Colab Secrets')
except Exception:
    pass
if not token and saved.exists():
    token = saved.read_text().strip()
    print('Token loaded from your Drive')
if not token:
    token = getpass('Paste your Kaggle token here and press Enter: ').strip()
    saved.write_text(token)   # saved in your own Drive so it isn't asked again
if token.startswith('{'):     # someone pasted the old kaggle.json contents
    tok = json.loads(token)
    os.environ['KAGGLE_USERNAME'], os.environ['KAGGLE_KEY'] = tok['username'], tok['key']
else:
    os.environ['KAGGLE_API_TOKEN'] = token
print('Kaggle is ready.')
""")

md("""
## 6. Download and prepare the images
Takes about 20 to 35 minutes the first time. Your own images (for example Higgsfield or Magnific pictures) are added too if you put them in
`MyDrive/DeepScan/extra/ai_generated`, `extra/ai_edited`, `extra/real` or `extra/face_swap`.
""")
code("""
from deepscan_train.config import Config
from deepscan_train import data_sources
cfg = Config(model=MODEL, out_dir=DRIVE, data_dir='/content/data', epochs=EPOCHS, time_budget_min=TIME_BUDGET_MIN,
             per_class_train=PER_CLASS_TRAIN, per_class_val=max(500, PER_CLASS_TRAIN // 8), per_class_test=max(500, PER_CLASS_TRAIN // 8))
if QUICK_TEST:
    cfg.per_class_train, cfg.per_class_val, cfg.per_class_test, cfg.epochs, cfg.time_budget_min = 300, 100, 100, 1, 10

tar = DRIVE / f'data_{cfg.per_class_train}.tar'
if (cfg.data_dir / 'manifest.csv').exists():
    print('Images already prepared in this session.')
elif tar.exists() and not QUICK_TEST:
    print('Restoring prepared images from Drive ...')
    !tar -xf "$tar" -C /content
else:
    data_sources.build(cfg, extra_dir=DRIVE / 'extra')
    if SAVE_DATA_TO_DRIVE and not QUICK_TEST:
        print('Saving a copy to Drive so the next session can skip this step ...')
        !tar -cf "$tar" -C /content data
""")

md("## 7. Look at the data before training\nSix random images from each class. If something looks wrong (for example real photos in the AI-generated row), stop here.")
code("""
import random, matplotlib.pyplot as plt
from PIL import Image
fig, axes = plt.subplots(4, 6, figsize=(15, 10.5))
for r, c in enumerate(cfg.classes):
    files = sorted((cfg.data_dir / 'train' / c).glob('*.jpg'))
    pick = random.sample(files, min(6, len(files))) if files else []
    for k in range(6):
        ax = axes[r][k]; ax.axis('off')
        if k < len(pick):
            ax.imshow(Image.open(pick[k])); ax.set_title(pick[k].name.split('_')[0], fontsize=8)
    axes[r][0].text(-0.15, 0.5, f"{c}\\n({len(files)})", transform=axes[r][0].transAxes, ha='right', va='center', fontsize=11)
plt.tight_layout(); plt.show()
""")

md("## 8. Train\nProgress is printed every 100 steps. If Colab disconnects, run all cells again: it resumes from the last finished epoch.")
code("""
from deepscan_train import train
best = train.train(cfg)
""")

md("## 9. Test-set results\nThese images were never used for training. This is the honest accuracy to report.")
code("""
from deepscan_train import evaluate
from IPython.display import Image as Show
m = evaluate.test(cfg)
Show(filename=str(cfg.run_dir / 'confusion_matrix.png'))
""")

md("""
## 10. Check your own photos (optional)
Put known-real files in `MyDrive/DeepScan/my_test/real` and known-fake ones in `MyDrive/DeepScan/my_test/fake` (photos or videos).
""")
code("""
mt = DRIVE / 'my_test'
if (mt / 'real').exists() or (mt / 'fake').exists():
    evaluate.own_photos(cfg, mt)
else:
    print('No my_test folder on Drive, skipping.')
""")

md("""
## 11. Export for the app
Creates `<model>_v2.onnx` and `<model>_v2.json` in `MyDrive/DeepScan/<model>/`.
Download both and copy them into the repo's `backend/models/` folder. Also download `val_logits.npz` if you want the ensemble step.
""")
code("""
from deepscan_train import export
onnx_path, meta_path = export.export(cfg)
print('Download these from Drive:', onnx_path, meta_path, cfg.run_dir / 'val_logits.npz', sep='\\n  ')
""")

md("""
## 12. Ensemble weights (optional, after both models are trained)
Copy the other account's `val_logits.npz` into this Drive as `MyDrive/DeepScan/<other model>/val_logits.npz`, then run this.
It writes `ensemble.json`; copy it into `backend/models/` too. (You can also run `python -m deepscan_train.ensemble` on your laptop.)
""")
code("""
from deepscan_train.ensemble import best_weights
a, b = DRIVE / 'scratch' / 'val_logits.npz', DRIVE / 'finetuned' / 'val_logits.npz'
if a.exists() and b.exists():
    best_weights(a, b, DRIVE / 'ensemble.json')
else:
    print('Need both files:', a, b)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
for c in nb["cells"]:
    src = c["source"]
    c["source"] = [l + "\n" for l in src.split("\n")[:-1]] + [src.split("\n")[-1]]
json.dump(nb, open("DeepScan_Training.ipynb", "w"), indent=1)
print("wrote DeepScan_Training.ipynb with", len(cells), "cells")
