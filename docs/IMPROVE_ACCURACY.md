# Why Magnific / Higgsfield / Flow images passed as "real", and how to fix it

## What went wrong

1. **The models never saw pictures like yours.** The training data is mostly older fakes: StyleGAN faces
   (2019–2021), FaceForensics++ face swaps from compressed 2019 videos, and an OpenFake mix. Modern
   Magnific, Seedream, Nano Banana and Higgsfield images are sharper and cleaner than anything in it,
   so the models treat them as "a good photo". A detector only spots what it has been shown.
2. **Fine detail was thrown away.** v2 saved every training image at 288 px and the server shrank
   every upload to 224 px. A 2560 × 1440 picture lost 90 % of its pixels, including the tiny
   patterns that give generators and upscalers away.
3. **The face-swap class only knows 2019-style swaps.** Tools like Flow "replace face" redraw the
   whole picture, so that is really an AI edit. And there were no modern face swaps in the data at all.
4. **The app ignored the signed label inside the file.** Google and Magnific write a signed
   "made with AI" record (C2PA) into every download. The app read it but didn't use it for the verdict.

## What the update changes

| Fix | Needs retraining? |
|---|---|
| Signed Content Credentials (Google, Magnific, OpenAI, Adobe and others) now decide the verdict: "AI-generated" or "AI-edited", confidence *Certain* | No, works now |
| Training images kept at 512 px; half the training views are cut at full resolution instead of shrunk | Yes (v3) |
| The server also scores 4 full-resolution tiles of each photo (2 per video frame) and averages them with the whole picture | Yes (v3 models switch it on) |
| Your own images go in first, are never capped, and are shown 3 × more often in training | Yes (v3) |
| Test results now show a separate score for **your images only** | Yes (v3) |

The signed label only survives if the file is the original download. WhatsApp, Instagram,
screenshots and most editors remove it. Then only the models can decide, so you still need retraining.

## Public datasets the pipeline now downloads for you

| Dataset | Gives | Class |
|---|---|---|
| Community Forensics (Small) | AI images from thousands of different generators, plus matching real photos | ai_generated, real |
| Community Forensics, commercial split | Images from closed commercial generators | ai_generated |
| Semi-Truths (evaluation set: faces, people, everyday scenes) | Real photos and the same photos with one area changed by AI | real, ai_edited |
| Unsplash Lite | 25,000 modern, high-quality real photos, so "sharp" never means "AI" | real |
| DF40 (you download it, see OFFICE_PC_STEPS 1.5) | 40 modern face swap, reenactment and face-editing methods | face_swap, ai_edited, ai_generated |

The public data teaches the general patterns of many generators. Your own images teach the exact tools you care about.
You need both.

## Pixel watermarks

The app reads the invisible Stable Diffusion / SDXL watermark straight from the pixels, offline, with no API.
It works even if the file was renamed or its metadata was removed. Google's SynthID is also in the pixels, but only
Google's own detector can read it, so DeepScan leaves it out. Magnific, Higgsfield, Midjourney and Seedream add no
public pixel watermark, so for those the trained models decide.

## The data to collect (this matters more than anything else)

Put the files in `deepscan\my_images\<class>\`. Any format, any size. Original exports, not screenshots.

| Folder | What goes in | Aim for | Minimum |
|---|---|---|---|
| `ai_generated` | Finished stills from Magnific, Higgsfield (Soul and others), Flow / Nano Banana, Seedream, Midjourney, Freepik. Mostly people, the kind of work you actually make. | 3,000 | 1,000 |
| `real` | **Real camera photos of similar scenes**: shoot stills, BTS, phone photos of people on beaches, streets, studios, at high resolution. | 3,000 | 1,000 |
| `ai_edited` | Real photos changed with AI: Flow / Nano Banana face replace or object edits, Photoshop Generative Fill, Magnific upscales of real photos, AI relighting. | 1,500 | 500 |
| `face_swap` | Real photos where only the face was swapped: Higgsfield Face Swap, FaceFusion, Roop, InsightFace swaps. | 1,000 | 300 |

Rules that decide whether it works:

* **The real folder is as important as the AI one.** If every sharp, professional-looking picture
  in training is AI, the model learns "sharp = AI" and starts calling your real shoot photos fake.
  Real and AI pictures should look alike in subject, framing and quality.
* **Pairs are best.** When you edit or upscale a real photo, put the original in `real` and the
  result in `ai_edited`. The model then learns the edit itself, not the scene.
* **Variety beats volume.** 50 different shoots are better than 1,000 frames from one shoot.
  Mix people, skin tones, lighting, indoor and outdoor, close-ups and wide shots.
* **No near-duplicates.** Don't put 20 variations of the same prompt in. Pick 2–3.
* **Keep a test set aside.** 20–30 of each kind that never go into `my_images`, to check the app
  honestly after training. The images in this chat (Morjim beach, face replace, the pose test) are good ones to keep aside.
* Frames from AI videos (Seedance, Kling, Veo) can go in `ai_generated` too: export 3–5 frames per clip.

## What to expect

* With 1,000+ of your own images per class, expect a big jump on your kind of pictures. The
  "YOUR IMAGES" line in the training output tells you how big, on pictures the model didn't train on.
* No detector catches everything. A brand-new generator, or a heavily compressed WhatsApp copy, can
  still get through. The app says "probability, not proof" for that reason. Keep it in the report.
* Each new generator you care about (a new Higgsfield model, say) needs a few hundred examples
  added: `python train_local.py prepare --extra ..\my_images`, then retrain.

## Model upgrades in v3

* **Scratch model:** a third branch reads "neighbouring pixel relationships" (NPR, CVPR 2024): the fixed pattern
  that up-sampling leaves between neighbouring pixels in AI images and AI upscales. It sits next to the picture
  branch and the SRM noise branch. Still trained 100 % from zero, so it still counts as a scratch model.
* **Fine-tuned model:** now CLIP ViT-B/16 instead of ConvNeXt. CLIP-based detectors cope best with generators
  they have never seen; the DF40 benchmark found the same. ConvNeXt still works with `--arch convnext_tiny.fb_in22k_ft_in1k`.
* **Both:** an averaged copy of the weights (EMA) is checked every epoch and kept if it scores better, which
  usually makes the model steadier on new pictures.
* **Against bias:** classes are sampled equally, all images are saved as JPEG, compression/resize/blur are applied
  at random, training stops when validation stops improving, and your own images get their own test score.
