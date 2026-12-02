<p align="center"><img src="frontend/static/icons/icon-192.png" width="72" alt="DeepScan logo"></p>

# DeepScan v3: deepfake and AI-image detection, on your own device

Upload a photo or video or use the camera. DeepScan says whether it's **real**,
a **face swap**, **AI-edited** or **AI-generated**, shows each model's score and a
frame timeline, writes a plain-language explanation with Groq, and gives you a
PDF report. It installs as an app on Android, iPhone, Windows and Mac.

**Everything runs on the user's phone or computer.** The app downloads the two
AI models once (about 95 MB), stores them, and checks every file right there,
even offline. Photos and videos are never uploaded. There is no server to pay
for: the website is on Netlify (free), the models are on a Hugging Face model
repo (free), and only the optional written explanation goes through a small
free Netlify Function that keeps the Groq key secret.

## Start here

| I want to… | Read |
|---|---|
| **Put it online (step by step)** | [docs/DEPLOY.md](docs/DEPLOY.md) |
| All commands for the office PC and laptop | [OFFICE_PC_STEPS.md](OFFICE_PC_STEPS.md) |
| Train the two models | [docs/TRAINING.md](docs/TRAINING.md), [docs/TRAIN_ON_LAPTOP.md](docs/TRAIN_ON_LAPTOP.md) |
| Make the Android app (APK) | [docs/ANDROID_APP.md](docs/ANDROID_APP.md) |
| Release a new model version to every installed app | [docs/DEPLOY.md](docs/DEPLOY.md), part F |
| Understand the models (for the report) | [docs/MODEL_REPORT.md](docs/MODEL_REPORT.md) |

## What's in the box

```
frontend/                      the app (Netlify), installable PWA
  index.html, app.html         landing page and the app
  static/js/engine/            the detection engine that runs on the device
    core.js                    image maths: resizing, tiles, faces, watermarks, metadata
    pipeline.js                runs the models and builds the result
    worker.js                  background thread (keeps the app smooth)
    models.js                  downloads, stores and updates the models
    local.js                   reads photos and video frames, talks to the worker
  static/js/setup.js           first-run download screen and model updates
  static/vendor/ort/           ONNX Runtime Web (runs the models in the browser)
  netlify/functions/api.mjs    Groq explanations (the only server code)
tools/
  make_web_models.py           shrinks the models (int8) and writes models.json
  compare_int8.py              accuracy of the small models vs the full ones
  test_engine.mjs              runs the browser engine in Node (tests)
backend/                       the old Python server: same logic, kept for
                               research and local tests (not deployed)
training/                      data download, models, training, export
docs/                          the guides
```

## Models (v3)

| Role | Model | Test accuracy (real vs fake) | On the device |
|---|---|---|---|
| Scratch | our own CNN (RGB + SRM + NPR branches), trained from zero | 82.9% | 7.6 MB (int8) |
| Fine-tuned | CLIP ViT-B/16, fine-tuned | 91.6% | 87 MB (int8) |
| Ensemble | weights learned on the validation set (0.05 / 0.95) | 90.4% (validation) | |

The int8 copies give the same real/fake answer as the full models on our checks
(`tools/compare_int8.py` gives the numbers on your full test set).

## Data sources

[Deepfake and Real Images](https://www.kaggle.com/datasets/manjilkarki/deepfake-and-real-images) ·
[140k Real and Fake Faces](https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces) ·
[FaceForensics++ frames](https://huggingface.co/datasets/terrich1/ff-images-dataset) ·
[OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake) ·
[Nano Banana](https://huggingface.co/datasets/bitmind/nano-banana) ·
face detector [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet).
Several of these are licensed for non-commercial research use only, which covers a college project.

## Limits

Scores are probabilities, not proof. New generators can fool any detector.
Watermark checks only see metadata that survived sharing. On the device, Content
Credentials (C2PA) are read but their signature isn't verified, so a C2PA label
counts as strong evidence ("High"), not "Certain".
