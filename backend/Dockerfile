# Hugging Face Spaces (Docker SDK). Also works anywhere Docker runs.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TEMP_DIR=/tmp/deepscan FRONTEND_DIR=/app/frontend-disabled

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 && rm -rf /var/lib/apt/lists/*

# HF Spaces run as user 1000
RUN useradd -m -u 1000 user
WORKDIR /app

COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user app ./app
COPY --chown=user models ./models

USER user
EXPOSE 7860
# One worker: the models are loaded once and scans queue up instead of
# fighting for the free Space's 2 CPUs and 16 GB of memory.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--timeout-keep-alive", "120", "--proxy-headers"]
