"""Plain-language explanation of a scan, written by an LLM on Groq.

The LLM only describes the numbers it is given. It never changes the verdict."""
from __future__ import annotations

import json
import logging

import httpx

from .config import GROQ_API_KEY, GROQ_MODELS

log = logging.getLogger("deepscan.explain")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM = (
    "You are the report writer for DeepScan, a deepfake detection tool. You receive the JSON results of one scan. "
    "Explain them to a non-expert in plain English. Rules: use only facts present in the JSON; never invent "
    "scores, tools or evidence; never change or contradict the verdict; say clearly that the result is a probability, "
    "not proof; if the models disagree or confidence is Low, say so. Keep it short. "
    'Reply with JSON only: {"summary": "2-3 sentences", "evidence": ["3 to 5 short bullet points"], '
    '"meaning": "1-2 sentences on what the reader should do with this result"}'
)


def _facts(result: dict) -> dict:
    """Only the fields the writer needs (no thumbnails, keeps the prompt small)."""
    keep = {k: result.get(k) for k in ("media_type", "verdict", "classes", "models", "mode", "face", "frames", "signals")}
    f = result.get("file", {})
    keep["file"] = {k: f.get(k) for k in ("format", "width", "height", "duration_sec", "camera", "software")}
    tl = result.get("timeline") or []
    if tl:
        keep["timeline_fake_probabilities"] = [t["fake_probability"] for t in tl]
    return keep


async def explain(result: dict, language: str = "English") -> dict:
    key = GROQ_API_KEY
    if not key:
        raise RuntimeError("Written explanations aren't set up on this server yet.")
    messages = [{"role": "system", "content": SYSTEM + f" Write in {language}."},
                {"role": "user", "content": json.dumps(_facts(result))}]
    last_error = "Groq did not answer"
    async with httpx.AsyncClient(timeout=40) as client:
        for model in GROQ_MODELS:
            body = {"model": model, "messages": messages, "temperature": 0.3, "max_completion_tokens": 900,
                    "response_format": {"type": "json_object"}}
            if "gpt-oss" in model:
                body["reasoning_effort"] = "low"
            try:
                r = await client.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, json=body)
            except httpx.HTTPError as exc:
                last_error = f"Couldn't reach Groq ({exc.__class__.__name__})"
                continue
            if r.status_code == 401:
                raise RuntimeError("Explanations are unavailable right now. Please try again later.")
            if r.status_code == 429:
                raise RuntimeError("Groq's rate limit was reached. Try again in a minute.")
            if r.status_code >= 400:
                last_error = f"Groq error {r.status_code} on {model}"
                log.warning("%s: %s", last_error, r.text[:300])
                continue
            try:
                text = r.json()["choices"][0]["message"]["content"]
                data = json.loads(text)
                return {"summary": str(data.get("summary", "")).strip(),
                        "evidence": [str(x).strip() for x in data.get("evidence", [])][:6],
                        "meaning": str(data.get("meaning", "")).strip(),
                        "model": model}
            except Exception:
                last_error = f"Groq returned an unreadable answer on {model}"
                continue
    raise RuntimeError(last_error)


ASK_SYSTEM = (
    "You answer questions about one DeepScan deepfake scan, using only the JSON results you are given. "
    "Be brief (at most 4 sentences), plain and honest. If the answer isn't in the results, say so. "
    "Never claim certainty: the scores are probabilities, not proof. Don't change the verdict."
)


async def ask(result: dict, question: str, language: str = "English") -> str:
    key = GROQ_API_KEY
    if not key:
        raise RuntimeError("Written explanations aren't set up on this server yet.")
    messages = [{"role": "system", "content": ASK_SYSTEM + f" Answer in {language}."},
                {"role": "user", "content": f"Scan results: {json.dumps(_facts(result))}\n\nQuestion: {question[:600]}"}]
    last_error = "Groq did not answer"
    async with httpx.AsyncClient(timeout=40) as client:
        for model in GROQ_MODELS:
            body = {"model": model, "messages": messages, "temperature": 0.3, "max_completion_tokens": 500}
            if "gpt-oss" in model:
                body["reasoning_effort"] = "low"
            try:
                r = await client.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, json=body)
            except httpx.HTTPError as exc:
                last_error = f"Couldn't reach Groq ({exc.__class__.__name__})"
                continue
            if r.status_code == 401:
                raise RuntimeError("Explanations are unavailable right now. Please try again later.")
            if r.status_code == 429:
                raise RuntimeError("Groq's rate limit was reached. Try again in a minute.")
            if r.status_code >= 400:
                last_error = f"Groq error {r.status_code} on {model}"
                continue
            try:
                return r.json()["choices"][0]["message"]["content"].strip()
            except Exception:
                last_error = f"Groq returned an unreadable answer on {model}"
    raise RuntimeError(last_error)
