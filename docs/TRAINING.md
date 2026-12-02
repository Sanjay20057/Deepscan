# Train the models (Google Colab, step by step)

You train **two** models, one per Google account, because each free Colab
session has limited GPU time:

| | Google account 1 | Google account 2 |
|---|---|---|
| Model | `scratch` (our own CNN) | `finetuned` (ConvNeXt-Tiny) |
| Time | about 30 min data + 2–2.5 h training | about 30 min data + 1–1.5 h training |

You can run both at the same time in two browser windows.

## What you need

* The `training` folder from this repo
* A Kaggle token (see `KAGGLE_TOKEN.md`, 5 minutes)
* About 4 GB free on each Google Drive

## Steps (do these in each account)

1. **Put the code on Drive.** Open https://drive.google.com, create a folder called `DeepScan` in *My Drive*, and drag the repo's `training` folder into it. You should end up with `My Drive/DeepScan/training/deepscan_train/...`.
2. **Open the notebook.** In Drive, open `DeepScan/training/DeepScan_Training.ipynb` → *Open with → Google Colaboratory*.
3. **Turn on the GPU.** *Runtime → Change runtime type → T4 GPU → Save*.
4. **Add your Kaggle token** as a Colab secret named `KAGGLE_API_TOKEN` (key icon on the left, see `KAGGLE_TOKEN.md`).
5. **Choose the model.** In the first code cell set `MODEL = "scratch"` in account 1, `MODEL = "finetuned"` (and `EPOCHS = 8`) in account 2.
6. *(Optional)* **First do a quick test:** set `QUICK_TEST = True`, run everything (about 5 minutes), check there are no red errors, then set it back to `False`.
7. **Run it.** *Runtime → Run all*. Allow Google Drive access when asked.
8. **Look at the data** (cell 7). Check the four rows look right before training continues.
9. **Wait.** Keep the tab open. Colab disconnects if the tab sits idle for a long time, so peek at it now and then.
10. **Read the results** (cell 9): real-vs-fake accuracy, 4-class accuracy, AUC and a confusion matrix. These are the numbers for your project report.
11. **Download the model** (cell 11): in Drive, open `DeepScan/<model>/` and download `<model>_v2.onnx`, `<model>_v2.json` and `val_logits.npz`.

## If Colab disconnects

Nothing is lost. Everything is saved on Drive after each epoch. Open the
notebook again, *Runtime → Run all*. It restores the prepared images from Drive
and continues training from the last finished epoch.

## Combine the two models (optional, recommended)

With both `val_logits.npz` files on your laptop, from the `training` folder:

```powershell
python -m deepscan_train.ensemble scratch_val_logits.npz finetuned_val_logits.npz ensemble.json
```

It prints the accuracy of each model alone and of the best mix, and writes
`ensemble.json`. Copy it to `backend/models/` along with the four model files.

## Add your own images (makes the model better at Higgsfield / Magnific)

Before running, create these folders in `My Drive/DeepScan/extra/` and drop images in:

| Folder | Put in |
|---|---|
| `extra/ai_generated` | Higgsfield Soul, Flow, Midjourney… images you made |
| `extra/ai_edited` | Real photos you upscaled or relit in Magnific, or edited in Photoshop |
| `extra/real` | Untouched phone or camera photos |
| `extra/face_swap` | Face-swapped images, if you have any |

A few hundred per folder makes a real difference. They're mixed into
train/validation/test like the rest.

To test on your own files without training on them, use `My Drive/DeepScan/my_test/real` and `my_test/fake` instead (cell 10).

## Training on your laptop (GTX 1650)

Possible, but slower than Colab, and the 4 GB of GPU memory limits the
fine-tuned model to `efficientnet_b0`.

1. Install the NVIDIA driver (GeForce Experience or nvidia.com/drivers).
2. In the project's `.venv`, install PyTorch with CUDA. Get the exact command from https://pytorch.org/get-started/locally (choose *Stable, Windows, Pip, Python, CUDA 12.x*). It looks like `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.
3. Check: `python -c "import torch; print(torch.cuda.is_available())"` must print `True`.
   Your old TensorFlow notebooks couldn't see the GPU because TensorFlow dropped GPU support on native Windows after version 2.10. PyTorch doesn't have that problem.
4. Then:
   ```powershell
   cd training
   pip install -r requirements.txt
   python train_local.py prepare --kaggle-token YOUR_TOKEN
   python train_local.py all --model scratch --batch 32
   python train_local.py all --model finetuned --arch efficientnet_b0 --batch 32
   ```
   Models land in `training/runs/<model>/`.

## What the training does (for your report)

* **Data:** about 20,000 images per class (real, face swap, AI-edited, AI-generated), from 6 public sources plus synthetic edits, with separate train/validation/test splits. FaceForensics++ frames are split by video so frames of one video never appear in both train and test.
* **Augmentations:** random crops, flips, JPEG re-compression, blur and resizing, so the model works on WhatsApp-quality images rather than learning file-format shortcuts.
* **Balance:** weighted sampling so every class is seen equally often.
* **Scratch model:** two-branch CNN (RGB + SRM noise residuals), 5.9 M parameters, 1.4 GFLOPs.
* **Fine-tuned model:** ConvNeXt-Tiny pretrained on ImageNet-22k, new 4-class head.
* **Optimiser:** AdamW, 1 epoch warm-up then cosine decay, label smoothing 0.05, mixed precision, gradient clipping.
* **Model selection:** best validation real-vs-fake accuracy (plus a quarter of the 4-class accuracy); early stopping after 4 epochs without improvement.
* **Reported numbers:** from the held-out test split only.
