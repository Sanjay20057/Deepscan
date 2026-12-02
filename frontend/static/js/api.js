// The app's "backend". Scans run on this device (engine/), and only the
// optional written explanation goes over the internet, to a small Netlify
// function that keeps the Groq key secret (netlify/functions/).
import { getSettings } from './store.js';
import * as local from './engine/local.js';
import * as models from './engine/models.js';

export class ApiError extends Error {
  constructor(message, status = 0) { super(message); this.status = status; }
}

let groq = null;   // is the explanation service set up? (asked once per session)
async function explainStatus() {
  if (groq !== null) return groq;
  try {
    const r = await fetch('/api/status', { cache: 'no-store' });
    groq = r.ok ? !!(await r.json()).groq : false;
  } catch { return false; }   // offline: ask again next time
  return groq;
}

export async function health() {
  const m = models.installed();
  const ok = !!m && (await models.hasFiles(m));
  return {
    status: ok ? 'ok' : 'setup',
    on_device: true,
    version: m?.version || null,
    models: ok ? local.modelInfo(m) : [],
    groq_configured: await explainStatus(),
    limits: { image_mb: 50, video_mb: 500 },
  };
}

// Same shape as the old server's /api/analyse. onUpload now reports scan progress (0..1).
export async function analyse(file, { onUpload, signal, kind } = {}) {
  const s = getSettings();
  try {
    return await local.analyse(file, kind, s, { onProgress: onUpload, signal });
  } catch (e) {
    throw new ApiError(e.message || String(e));
  }
}

function slim(result) {
  // Thumbnails are not needed for the written explanation.
  if (!result) return null;
  const { preview_b64, ...rest } = result;
  if (rest.timeline) rest.timeline = rest.timeline.map(({ thumb_b64, ...t }) => t);
  return rest;
}

async function post(path, body, what) {
  let r;
  try {
    r = await fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  } catch {
    throw new ApiError('You\'re offline. The scan worked, but the written explanation needs internet.');
  }
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new ApiError(data.error || `${what} failed (${r.status}).`, r.status);
  return data;
}

export async function explain(result) {
  return post('/api/explain', { result: slim(result), language: getSettings().language }, 'Explanation');
}

export async function ask(result, question) {
  const d = await post('/api/ask', { result: slim(result), question, language: getSettings().language }, 'Answer');
  return d.answer;
}
