# Run DeepScan on your computer (VS Code)

This gets the whole app running at **http://localhost:7860**. The backend also
serves the website, so there is only one thing to start.

Commands are shown for **Windows (PowerShell)**. Mac and Linux versions are in
the grey notes.

---

## Part A: install the tools (once)

1. **Python 3.11**
   Download from https://www.python.org/downloads/release/python-3119/ (scroll to *Windows installer (64-bit)*).
   On the first installer screen **tick "Add python.exe to PATH"**, then click *Install Now*.
   Python 3.12 also works. Don't use 32-bit Python: the model library needs 64-bit.

2. **VS Code**
   Download from https://code.visualstudio.com and install it.
   Open VS Code → Extensions (the four-squares icon on the left) → search **Python** → install the one by Microsoft.

3. **Git** (optional, only needed to push to GitHub or Hugging Face)
   https://git-scm.com/download/win → install with the default options.

## Part B: open the project

1. Unzip `deepscan.zip` somewhere simple, for example `C:\Projects\deepscan`.
   Avoid folders with spaces or OneDrive sync if you can.
2. In VS Code: **File → Open Folder…** → choose the `deepscan` folder.
   If VS Code asks "Do you trust the authors?", click *Yes*.
3. Open a terminal inside VS Code: **Terminal → New Terminal** (or press <kbd>Ctrl</kbd> + <kbd>`</kbd>).
   You should see a prompt ending in `\deepscan>`.

## Part C: create the Python environment (once)

Type these in the VS Code terminal, one line at a time:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

You now see `(.venv)` at the start of the line. That means it worked.

> **If you get "running scripts is disabled on this system":** run this once, then try the Activate line again:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```
> Mac / Linux: `python3 -m venv .venv` then `source .venv/bin/activate`

Install the backend's packages (takes 1–3 minutes):

```powershell
pip install -r backend\requirements.txt
```

Tell VS Code to use this environment: press <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>P</kbd> → type **Python: Select Interpreter** → pick the one that shows `.venv`.

## Part D: add your Groq key (optional)

The written explanation in reports comes from Groq. Without a key, everything
else still works.

1. Get a free key at https://console.groq.com/keys (sign in → *Create API Key* → copy it).
2. In VS Code, open the `backend` folder, right-click `.env.example` → *Copy*, then right-click `backend` → *Paste*. Rename the copy to `.env`.
3. Open `.env` and paste your key after `GROQ_API_KEY=` like this: `GROQ_API_KEY=gsk_abc123...`. Save.

Never upload `.env` to GitHub. The repo's `.gitignore` already keeps it out.

## Part E: start the app

Every time you want to run DeepScan:

```powershell
.venv\Scripts\Activate.ps1      # skip if you already see (.venv)
cd backend
uvicorn app.main:app --reload --port 7860
```

Wait for `DeepScan ready. Models: …` and `Uvicorn running on http://127.0.0.1:7860`.

Now open **http://localhost:7860** in Chrome or Edge. The landing page appears;
click **Start a scan**, then drop in a photo or video.

To stop the server, click in the terminal and press <kbd>Ctrl</kbd>+<kbd>C</kbd>.

`--reload` restarts the server automatically when you edit a Python file. Website
files (HTML, CSS, JS) just need a browser refresh (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>R</kbd>).

## Part F: check that everything works

In a second terminal (click **+** in the terminal panel):

```powershell
.venv\Scripts\Activate.ps1
cd backend
pip install pytest
python -m pytest -q
```

You should see `8 passed`.

Quick manual check list:

| Try this | You should see |
|---|---|
| http://localhost:7860/api/health | `"status": "ok"` and two models |
| Upload a photo | A verdict card within a few seconds |
| Upload a video bigger than 3 MB | It uploads with a progress bar and finishes (up to 500 MB works) |
| Click the camera button | Chrome asks for camera permission, then the scan screen opens |
| Download report | A 3-page PDF |
| Settings → Light | The whole app switches to light mode |

## Part G: try it on your phone

The camera only works on secure pages (`https://`) or on `localhost`. Your
phone can't reach your laptop's `localhost`, so:

* **Easiest:** deploy to Netlify and Hugging Face (see `DEPLOY.md`) and open the Netlify link on your phone. It's https, so the camera works and you can tap *Install app*.
* **Without deploying (Android + Chrome):** connect phone and laptop to the same Wi-Fi, find your laptop's address with `ipconfig` (the *IPv4 Address*, e.g. `192.168.1.5`), start the server with
  `uvicorn app.main:app --host 0.0.0.0 --port 7860`, and open `http://192.168.1.5:7860` on the phone. Uploads work; for the camera, open `chrome://flags/#unsafely-treat-insecure-origin-as-secure` on the phone, add `http://192.168.1.5:7860`, and restart Chrome. Windows Firewall may ask to allow Python: click *Allow*.

## Part H: put in the new models after training

When the training notebook is done you get `scratch_v2.onnx`, `scratch_v2.json`,
`finetuned_v2.onnx`, `finetuned_v2.json` and (optionally) `ensemble.json`.
Copy them into `backend\models\`, then restart the server (<kbd>Ctrl</kbd>+<kbd>C</kbd>, then the `uvicorn` line again).
Settings → Server should now show `scratch v2.0, finetuned v2.0`.

## Common problems

| Problem | Fix |
|---|---|
| `'py' is not recognized` | Python isn't on PATH. Reinstall Python and tick *Add python.exe to PATH*, then reopen VS Code. |
| `pip install` fails on `onnxruntime` | You have 32-bit Python or Python 3.14+. Install 64-bit Python 3.11. |
| `[Errno 10048]` / address already in use | Another server is running. Close the other terminal, or use `--port 7861` and open that port. |
| Page says *Offline* | The server isn't running, or Settings → Backend address points somewhere else. Clear that box. |
| *No models* | `backend\models` is missing files. Re-unzip the project. |
| Camera says *blocked* | Click the camera icon in the address bar → Allow, then reload. |
| Explanation says no Groq key | Add it to `backend\.env` and restart, or paste it in Settings → Groq API key. |
