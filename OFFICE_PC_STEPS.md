# DeepScan: everything to run, step by step

Part 1 is for the **office PC** (RTX 3090) to train the models.
Part 2 is for **your laptop** to open the app (works right now, before training).
Copy each grey box into the VS Code terminal one line at a time and press Enter.

**Updating from an older zip?** After replacing the folder, run `pip install -r backend\requirements.txt` once more
(the app now reads Content Credentials). Why the models missed your Magnific/Flow images: `docs\IMPROVE_ACCURACY.md`.

---

## Part 1: train the models on the office PC

### 1.1 Get the project there
Copy `deepscan.zip` to the office PC (pen drive, Drive or WhatsApp Web), right-click → **Extract All**,
for example to `C:\deepscan`. Open VS Code → **File → Open Folder** → choose the inner `deepscan` folder
(the one that contains `backend`, `frontend`, `training`). Then **Terminal → New Terminal**.

### 1.2 Install Python 3.11 (skip if `py -3.11 --version` already works)
```
winget install -e --id Python.Python.3.11
```
Close VS Code completely, open it again on the same folder, open a new terminal.

### 1.3 Create the environment and install everything (once, 5–10 minutes)
```
py -3.11 -m venv .venv
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
cd training
pip install -r requirements.txt
python train_local.py check
```
`check` must show **NVIDIA GeForce RTX 3090, 24.0 GB**. If it says *No GPU found*, update the NVIDIA driver and restart the PC.

### 1.4 Collect your own images automatically (most important step for accuracy)
`sort_my_images.py` scans your work folders and Google Drive and **copies** images into `my_images`
(your originals are never moved or changed). It sorts only when the evidence is clear: signed AI labels
inside the file (Google Flow / Gemini / Nano Banana, Magnific, OpenAI, Adobe), AI tool names in the file or
folder name, or camera data (Canon, Sony, iPhone ...) for real photos. Unclear images are skipped.

Google Drive: install **Google Drive for Desktop**; your Drive then appears as a drive letter (usually `G:\My Drive`).
Right-click the folders you want → **Available offline** first, otherwise scanning is very slow.

From the `training` folder:
```
python sort_my_images.py --src "D:\Work" --src "G:\My Drive" --dry-run
python sort_my_images.py --src "D:\Work" --src "G:\My Drive" --out ..\my_images
```
The first line only counts; the second copies. Use your real folder paths.

Folders you **know** are all one kind (e.g. a Magnific exports folder, a shoot folder) can be added directly:
```
python sort_my_images.py --src "D:\Work\Magnific exports" --as ai_generated --out ..\my_images
python sort_my_images.py --src "D:\Shoots\Client X raw" --as real --out ..\my_images
```
Then open each `my_images` folder, delete anything in the wrong place (the reason for every file is in
`my_images\sort_log.txt`), and add them:
```
python train_local.py prepare --extra ..\my_images
```
Keep 20–30 images of each kind **outside** `my_images` to test the app with afterwards.

### 1.5 Download and prepare all the images (about 3–5 hours, needs about 40 GB free)
This builds the full v3 dataset: the old sources plus **Community Forensics** (thousands of AI generators,
including commercial ones), **Semi-Truths** (real photos and AI-edited versions of them), **Unsplash Lite**
(25,000 modern real photos, so sharp real photos aren't mistaken for AI) and your `my_images`.

**Updating the code while a download is running:** stop it (trash-bin icon on the terminal), copy the new files
over the old folder (Replace), then run the prepare line again **without** `--fresh`. Finished datasets are skipped;
the one that was running starts again but skips every image it already saved.
The Kaggle part comes from the copy already on the PC; the rest streams from Hugging Face.
Make a **new** Kaggle token first: kaggle.com → profile picture → Settings → API → Generate New Token.
```
python train_local.py prepare --fresh --kaggle-token PASTE_YOUR_TOKEN --per-class 30000 --extra ..\my_images
```
If it stops (internet drop, closed window): run the same line again **without** `--fresh`. It continues where it stopped.
If one dataset keeps failing for more than 15 minutes: kill the terminal (trash-bin icon), open a new one, and add `--skip NAME`
(e.g. `--skip openfake_edit`). The name is in the last `Downloading ...` line.

**Modern face swaps (DF40, optional but recommended).** Download it by hand from https://github.com/YZY-stack/DF40
(the links are in its README). Sort the images into `deepscan\more_data\face_swap` (face-swap and reenactment methods),
`more_data\ai_generated` (entire face synthesis), `more_data\ai_edited` (face editing) and `more_data\real`. Then:
```
python train_local.py prepare --more ..\more_data
```

**Redo one dataset without touching the rest** (deletes what it saved and downloads it again):
```
python train_local.py prepare --redo ff,semitruths
```

**Fill every class back up to its total** (keeps what is there, downloads only what's missing):
```
python train_local.py prepare --refill --per-class 30000
```

**Continue a dataset that stopped early** (keeps what it saved):
```
python train_local.py prepare --continue-source ff,semitruths
```

**Adding more of your own images later** (no download, minutes):
```
python train_local.py prepare --extra ..\my_images
```
Then retrain (1.6).

### 1.6 Train the two models (roughly 1.5–2 hours each)
These settings leave room for Photoshop and Chrome: at most 60 % of the GPU memory and 4 CPU workers.
`--fresh` starts a new model instead of continuing the old v2 one.
```
python train_local.py all --fresh --model scratch --batch 64 --workers 4 --vram-limit 0.6
python train_local.py all --fresh --model finetuned --arch vit_base_patch16_clip_224.openai --batch 48 --workers 4 --vram-limit 0.6
python train_local.py ensemble
```
If the PC is free (nobody using Photoshop), drop `--vram-limit 0.6` and use `--workers 8` to go faster.
Stopped halfway? Run the same line again **without** `--fresh`: it resumes from the last finished epoch.

Each run prints the **test accuracy** and, separately, **YOUR IMAGES** accuracy (only your own pictures).
The second number is the one that tells you if it works on Magnific / Higgsfield / Flow images. Screenshot both.

### 1.7 Install the new models
From `training\runs\` take these 5 files:
```
training\runs\scratch\scratch_v3.onnx
training\runs\scratch\scratch_v3.json
training\runs\finetuned\finetuned_v3.onnx
training\runs\finetuned\finetuned_v3.json
training\runs\ensemble.json
```
Paste them into `backend\models\` (replace `ensemble.json`), delete any old `*_v2.*` files there, and restart the app (Part 2).
Also worth keeping for the report: the two `confusion_matrix.png` and `test_metrics.json` files.

---

## Part 2: open the app on your laptop

Works now with the original (v1) models, and with v3 once you copy them in. They are weak, so results will look random until the new models are in,
but every screen works: landing page, scanning, camera, settings, history and PDF report.

### First time only (after replacing the old folder)
Delete the old `deepscan` folder, extract this zip in the same place, open the inner `deepscan` folder in VS Code,
then **Terminal → New Terminal** and run (Python 3.11 is already installed on the laptop):
```
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend\requirements.txt
```
The laptop does not need PyTorch just to open the app. If you had a Groq key in the old `backend\.env`,
copy that file into the new `backend` folder before deleting the old one.

### Every time you want to open it
```
cd C:\Users\sanja\Downloads\deepscan\deepscan
.venv\Scripts\Activate.ps1
cd backend
uvicorn app.main:app --reload --port 7860
```
Wait for `Uvicorn running on http://127.0.0.1:7860`, then open **http://localhost:7860** in Chrome.

* Landing page: http://localhost:7860
* The app: http://localhost:7860/app.html
* Server check: http://localhost:7860/api/health
* Upload: the paperclip (or the buttons in the middle) offers **Upload a photo**, **Upload a video** (up to 500 MB) and **Use the camera**.
* Sidebar: **Back to home page**, and the **⋯** next to each scan to rename or delete it.
* Text size: Settings → Appearance → Text size (Small / Default / Large / Extra large).
* Stop the server: click in the terminal and press **Ctrl + C**.

If `uvicorn` is not recognised, install the app's packages once (inside the `deepscan` folder, with `(.venv)` showing):
```
pip install -r backend\requirements.txt
```

Optional: for the written explanation in reports, add a free Groq key from https://console.groq.com/keys,
either in the app (Settings → Groq API key) or in `backend\.env` as `GROQ_API_KEY=...`.

---

More detail: `docs\LOCAL_SETUP.md` (app), `docs\TRAIN_ON_LAPTOP.md` (training problems), `docs\DEPLOY.md` (putting it online).
