# Train on your laptop in VS Code (8 GB RAM, GTX 1650 4 GB)

Everything runs in the VS Code terminal. The settings are already tuned for
8 GB RAM and a 4 GB GPU, so you don't need to change anything.

## Before you start

* Plug the laptop in and set Windows to **never sleep** while plugged in
  (Settings → System → Power → Screen and sleep → *Never*).
* Free disk space: about **20 GB** on drive C: (downloads go to `C:\Users\<you>\.cache`).
* Close Chrome and other heavy apps while it trains. They eat the RAM.

## 1. Install PyTorch for your GPU (once)

In VS Code: Terminal → New Terminal, then:

```powershell
.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
cd training
pip install -r requirements.txt
python train_local.py check
```

`check` must show your GPU, for example `GPU: NVIDIA GeForce GTX 1650, 4.0 GB`.
If it says *No GPU found*: update the driver from https://www.nvidia.com/drivers, restart the laptop, and run `check` again.

## 2. Download the images (once, about 1–2 hours depending on internet)

```powershell
python train_local.py prepare --kaggle-token PASTE_YOUR_KAGGLE_TOKEN
```

The token is saved, so you never type it again. At the end it prints a table of
how many images each class got.

## 3. Train the scratch model

```powershell
python train_local.py all --model scratch
```

This trains, tests and exports. Every 100 steps it prints a line like
`epoch 1 step 300/1666 ... 180 img/s`. To estimate the total time:
**40,000 ÷ img/s = seconds per epoch**, times 12 epochs.
On a GTX 1650 expect roughly 1–2 hours.

## 4. Train the fine-tuned model

```powershell
python train_local.py all --model finetuned
```

Roughly 1–1.5 hours (8 epochs).

## 5. Combine the two (optional) and install them

```powershell
python train_local.py ensemble
```

Then copy these files into `backend\models\` and restart the server:

* `training\runs\scratch\scratch_v2.onnx` and `scratch_v2.json`
* `training\runs\finetuned\finetuned_v2.onnx` and `finetuned_v2.json`
* `training\runs\ensemble.json`

## If something stops

| What happened | What to do |
|---|---|
| Laptop slept, closed VS Code, crash, power cut | Run the **same command again**. It continues from the last finished epoch. |
| `GPU ran out of memory` | Nothing: it halves the batch size by itself and carries on. |
| Whole laptop freezes or "out of memory" from Windows | Close other apps, then add `--workers 1` (or `--workers 0`) to the command. |
| Download step stopped halfway | Run `prepare` again. It starts the images fresh (Kaggle files are cached, so it's faster the second time). |
| Training is too slow | Use fewer images: `prepare --per-class 6000` and the same `--per-class 6000` on the train commands. |
| `Loss became NaN` | Add `--no-amp` to the command. |

Why it won't crash like before:
* Images from Hugging Face stay compressed in memory while streaming (this was the RAM hog).
* Small batches (24) and 2 loader workers keep RAM under about 5 GB.
* GTX 16xx cards are run in full precision automatically (they produce errors in half precision).
* A checkpoint is saved after every epoch.
