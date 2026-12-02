# Models

The server loads every `*.json` file in this folder. Each JSON file describes
one `.onnx` model: its role (`scratch` or `finetuned`), input size, how pixels
are normalised, what the outputs mean and its test scores. For each role the
highest version wins.

| File | What it is | In GitHub? |
|---|---|---|
| `scratch_v3.onnx` / `.json` | From-scratch CNN (picture + SRM noise + NPR branches), 4 classes | `.json` only |
| `finetuned_v3.onnx` / `.json` | Fine-tuned CLIP ViT-B/16, 4 classes (~340 MB) | `.json` only |
| `ensemble.json` | How much each model counts in Ensemble mode (scratch 0.05, fine-tuned 0.95) | yes |
| `face_detector_yunet.onnx` | OpenCV YuNet face detector (MIT licence) | yes |

The `.onnx` model files are too big for GitHub, so they live only in the
Hugging Face Space (`docs/DEPLOY.md`, step 3) and on your own PC.

Test results (images the models never saw during training):

| Model | Real vs fake | 4 classes | AUC |
|---|---|---|---|
| Fine-tuned v3 | 91.6 % | 89.3 % | 0.942 |
| Scratch v3 | 82.9 % | 76.6 % | 0.855 |
| Ensemble (validation) | 90.4 % | 87.6 % | |

To install newer models: copy the new `.onnx` + `.json` files (and `ensemble.json`)
here, remove the older versions, and restart the server.
