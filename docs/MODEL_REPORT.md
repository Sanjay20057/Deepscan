# What was wrong, what changed, and how it was checked

A summary you can reuse in your project report and viva.

## 1. Why uploads over about 3 MB failed

| Cause | Where | Fix |
|---|---|---|
| Hard 3 MB check in the browser | `app.js` line 190 | Limits now 50 MB for photos, 500 MB for videos, read from the server |
| 5 MB `MAX_CONTENT_LENGTH` | `flask_app.py` | Removed Flask; FastAPI streams the upload to disk in 1 MB chunks |
| Gunicorn killed workers after 30 s | `start.sh` (default `--timeout 30`) | One Uvicorn process with no worker timeout; scans queue one at a time |
| Each file held in memory twice (Flask, then FastAPI) | proxy hop | Single service, file goes straight to disk |
| `sleep 20` and hoping the models had loaded | `start.sh` | Models load before the server accepts requests |
| Errors replaced by random "demo" results | `app.js` `buildDemoResult` | Removed. Errors are shown as errors |

**Checked:** a 477 MB 1080p video uploads and is analysed in about 32 s locally, with server memory peaking at about 740 MB. A 600 MB file is refused immediately with a clear message.

## 2. Why the old models gave poor results

| Problem | Evidence |
|---|---|
| Video model got the wrong pixel scale | Trained on pixels / 255 (0..1), but the server fed MobileNet's −1..1 scaling |
| Video verdicts were flipped | Trained with Real = 0, Fake = 1, but the server set `VIDEO_INVERT_SIGMOID = true` |
| Image verdicts leaned to "fake" | `max(CNN, ViT)` with a 0.35 threshold |
| No face cropping | Whole frames squashed to 128 or 224 px, so face-swap seams disappear |
| Overfitting | Scratch model: 97 % train vs 80 % validation accuracy |
| Old, narrow data | 2019–2021 GAN and face-swap data; no modern generators |

**Baseline on your own files** (20 real photos, 3 AI images, 5 AI videos = 53 test items including video frames), measured with the old models converted to ONNX:

| Old model | Setting | Accuracy | Mean score real / fake |
|---|---|---|---|
| Scratch CNN | full image, /255 | 68 % | 0.36 / 0.62 |
| Fine-tuned MobileNetV2 | full image, /255 | 43 % | 0.26 / 0.27 |
| Fine-tuned MobileNetV2 | face crop, −1..1 | 53 % | 0.95 / 0.82 |

The fine-tuned model couldn't separate real from fake at all on these files
(the same mean score for both). The scratch model separates them a little.
This is the honest starting point the new models are compared against.

The old models still ship as `v1-legacy`, correctly wired, so the app works
end to end before you train. The new `v2` models replace them automatically.

## 3. The new system

**Four classes** instead of two: real, face swap, AI-edited, AI-generated.

**Pipeline for each photo or video frame:**
1. Find faces with YuNet (OpenCV).
2. Run each model on the full picture **and** on the face crop. Average the two views, but let the face view decide the face-swap score.
3. Combine the scratch and fine-tuned models with weights learned on the validation set.
4. Videos: 32 frames sampled across the clip; the verdict uses the average, and the timeline shows every frame.
5. Separate file checks: SHA-256, camera metadata, Content Credentials (C2PA), AI-tool tags in metadata.

**Scratch model** (from zero, no pretrained weights): two branches.
The RGB branch looks at the image. The noise branch first applies three fixed
SRM high-pass filters (from image forensics) to remove the picture content,
then learns from the leftover noise, which is where generators, upscalers and
blending leave traces. 5.9 M parameters, 1.4 GFLOPs.

**Fine-tuned model:** ConvNeXt-Tiny pretrained on ImageNet-22k with a new 4-class head.

**Data:** Deepfake and Real Images (OpenForensics), 140k Real and Fake Faces,
FaceForensics++ frames, OpenFake (Flux, Midjourney v6/v7, Imagen, GPT Image,
Ideogram…), OpenFake's real AI-edit set (FLUX.2, Qwen-Image-Edit…), Nano Banana,
plus synthetic edits (upscaling, retouching, splicing, inpainting, relighting)
and your own images.

## 4. Honest limits

* Accuracy is measured on held-out test images from the same sources. Images from brand-new generators may score lower.
* Higgsfield's own Soul model has no public dataset; it's covered only if you add your own images.
* Small Photoshop edits are much harder to catch than fully generated images; expect the AI-edited class to score lowest.
* Watermark checks only find metadata that's still in the file. WhatsApp, Instagram and screenshots remove it. Google's SynthID can't be read by third-party apps, so the report links to synthid.com instead.
* The output is a probability, not proof.
