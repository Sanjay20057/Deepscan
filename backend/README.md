---
title: DeepScan API
emoji: 🔍
colorFrom: gray
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# DeepScan backend

FastAPI service that runs the DeepScan models. The block above is read by
Hugging Face Spaces; keep it at the top of this file.

| Endpoint | What it does |
|---|---|
| `GET /api/health` | Status, installed models, upload limits |
| `POST /api/analyse` | Form fields `file`, `mode` (ensemble, scratch, finetuned), `threshold`, `frames` |
| `POST /api/explain` | `{"result": {...}}` → plain-language explanation from Groq |
| `POST /api/ask` | `{"result": {...}, "question": "..."}` → short answer from Groq |

Run locally: see `docs/LOCAL_SETUP.md` in the repo root.
