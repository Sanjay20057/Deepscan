# Put DeepScan online (free, no card)

DeepScan now runs on the user's own phone or computer. You need three free things:

| Where | What goes there | Cost |
|---|---|---|
| **Hugging Face model repo** `sanjay72005/deepscan-models` | The 3 model files + `models.json` (made in part A) | Free |
| **GitHub** (your existing repo) | Everything in this project folder (code, no models, no `.env`) | Free |
| **Netlify** (your existing site) | Builds the site from GitHub. Holds the Groq key as a secret setting | Free |

You no longer need the Hugging Face **Space** (the paid Docker one). You can delete it at the end.

---

## Part A: make the small models (once, on the office PC)

1. Open the project folder in VS Code. Open a terminal (**Terminal > New Terminal**).
2. Turn on the Python environment:
   ```powershell
   .venv\Scripts\Activate.ps1
   ```
3. Install the shrinking tool (one time):
   ```powershell
   pip install onnx onnxruntime
   ```
4. Make sure `backend\models\` has `scratch_v3.onnx`, `scratch_v3.json`, `finetuned_v3.onnx`,
   `finetuned_v3.json`, `ensemble.json` and `face_detector_yunet.onnx`.
5. Make the small models:
   ```powershell
   python tools\make_web_models.py --models backend\models --out web_models --version 3.0 --notes "First on-device release"
   ```
   After about a minute you have a new folder `web_models\` with 4 files:
   `face_detector_yunet.onnx`, `scratch_v3_0_int8.onnx`, `finetuned_v3_0_int8.onnx`, `models.json` (about 95 MB in total).
6. Optional, for your report: compare the small models with the full ones on your test set:
   ```powershell
   python tools\compare_int8.py --data training\data\test --full backend\models --small web_models
   ```

`web_models\` is not uploaded to GitHub (it's in `.gitignore`). It goes to Hugging Face in part B.

---

## Part B: the Hugging Face model repo (where the app downloads the models)

1. Go to **huggingface.co** and log in as `sanjay72005`.
2. Top right, click your picture, then **+ New Model**.
3. Fill in:
   - Owner: `sanjay72005`
   - Model name: `deepscan-models`
   - License: any (for example `mit`)
   - Visibility: **Public** (the app must be able to download without a password)
4. Click **Create model**.
5. Open the **Files and versions** tab, then **+ Contribute > Upload files**.
6. Drag in all 4 files from `web_models\`. At the bottom, click **Commit changes to main**. Wait until all 4 show in the list (the 87 MB file takes a minute or two).
7. Check it works: open this address in your browser. You should see text starting with `{"version": "3.0"`:
   `https://huggingface.co/sanjay72005/deepscan-models/resolve/main/models.json`

If you used a different Hugging Face username or repo name, change the one line in
`frontend/static/js/config.js` (`MODEL_BASE`) to match.

---

## Part C: GitHub (the code)

1. Unzip the new project zip. **Don't** copy `.venv`, `backend\.env`, `training\data`, `training\runs` or `web_models` into it.
2. Open your repo on github.com.
3. Delete the old automatic Space upload, which is no longer used: open
   `.github/workflows/deploy-backend.yml`, click the **…** menu (top right of the file), **Delete file**, then **Commit changes**.
   (You can also delete the `HF_TOKEN` secret in **Settings > Secrets and variables > Actions**.)
4. Click **Add file > Upload files**. Drag in **everything inside** the unzipped project folder
   (the folders `frontend`, `backend`, `training`, `tools`, `docs` and the files `README.md`,
   `.gitignore`, `.gitattributes`, `OFFICE_PC_STEPS.md`). Same-named files are replaced.
5. Commit message: `On-device detection (v3)`, then **Commit changes**.

The biggest file is `frontend/static/vendor/ort/ort-wasm-simd-threaded.wasm` (15 MB). That's
under GitHub's 25 MB upload limit, so it uploads normally.

**New files in this version** (so you know they must be there):
- `frontend/static/js/engine/` (5 files: `core.js`, `pipeline.js`, `worker.js`, `local.js`, `models.js`)
- `frontend/static/js/setup.js` and `frontend/static/css/setup.css`
- `frontend/static/vendor/ort/` (3 files)
- `frontend/netlify/functions/api.mjs`
- `tools/` (3 files)

---

## Part D: Netlify (the website)

Your site is already connected to the GitHub repo with **Base directory = `frontend`**. If it isn't yet:
**Add new site > Import an existing project > GitHub >** pick the repo, set **Base directory** to `frontend`,
leave the rest empty, and click **Deploy**.

1. Add the Groq key as a secret (never put it in the code):
   **Site configuration > Environment variables > Add a variable > Add a single variable**
   - Key: `GROQ_API_KEY`
   - Value: your Groq key (starts with `gsk_`)
   - Scopes: All (or at least **Functions**)
   - Click **Create variable**.
2. **Deploys > Trigger deploy > Clear cache and deploy site**. Wait for **Published** (about a minute).
3. Check the explanation service: open `https://YOUR-SITE.netlify.app/api/status`.
   It should show `{"groq":true,"on_device":true}`.

Optional limits (same names as before, add them the same way): `EXPLAIN_PER_HOUR` (default 30 per visitor),
`EXPLAIN_PER_DAY_TOTAL` (default 1500 for everyone).

---

## Part E: try it on your phone

1. Open `https://YOUR-SITE.netlify.app` on your phone, then **Start a scan**.
2. The **Set up DeepScan** screen appears. Tap **Download models** (use Wi-Fi: about 95 MB).
3. Watch the logo build itself to 100%, then tap **Start scanning**.
4. Scan a photo. Turn on airplane mode and scan again: it still works.
5. Install it: Chrome menu > **Install app** (Android), or Share > **Add to Home Screen** (iPhone).

When everything works, you can delete the old Space: huggingface.co > the `deepscan` Space > **Settings > Delete this Space**.

---

## Part F: release a better model later

1. Train and export as usual, so `backend\models\` has the new `scratch_v4.*` / `finetuned_v4.*` files.
2. Make the small models with a **new version number** and a one-line note:
   ```powershell
   python tools\make_web_models.py --models backend\models --out web_models --version 4.0 --notes "Better at spotting face swaps"
   ```
3. Upload the 3 new `.onnx` files and the new `models.json` to the same Hugging Face repo (part B, steps 5-6).
   `models.json` replaces the old one.
4. That's all. Next time anyone opens the app, they see **New AI model available**. Tapping
   **Update now** downloads it in the background; the old model keeps working until the new one is ready.
5. A week later, delete the old `*_v3_0_int8.onnx` files from Hugging Face.

## Part G: update the app itself

Change any code, upload it to GitHub (part C, step 4). Netlify rebuilds by itself, and installed
apps update themselves the next time they open. The downloaded models are kept, so nobody
downloads them again unless the model version changes.

---

## If something goes wrong

| What you see | Fix |
|---|---|
| Setup screen says you're offline, but you aren't | `models.json` isn't reachable. Open the address in part B step 7. If it fails, check the repo is **Public** and the file name is exactly `models.json`. |
| Download stops at the same file every time | Delete that file on Hugging Face and upload it again. |
| No written explanation under results | `/api/status` shows `"groq":false`: add `GROQ_API_KEY` (part D) and redeploy. |
| "This browser can't open HEIC photos" | Chrome on Android/PC can't read iPhone HEIC files. Use Safari on iPhone, or share the photo as JPEG. |
| Video "can't be played in this browser" | Export as MP4 (H.264). Firefox can't play some phone formats. |
| Want to start over on a device | Settings > AI models > **Download the models again**. |
