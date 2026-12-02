// Downloads the AI models once and keeps them on the device (Cache API).
// Big files come in 8 MB pieces, so a dropped connection resumes from the last
// finished piece instead of starting over. A new model version downloads next to
// the old one, and only replaces it once every file has arrived and checks out.
import { MODEL_BASE } from '../config.js';

const CACHE = 'deepscan-models';
const KEY = 'deepscan.models';
const CHUNK = 8 * 1024 * 1024;

// (localStorage 'deepscan.modelBase' overrides it, for testing models on your own PC)
export const base = () => ((typeof localStorage !== 'undefined' && localStorage.getItem('deepscan.modelBase')) || MODEL_BASE).replace(/\/+$/, '');
const url = (file) => `${base()}/${file}`;

export function installed() {
  try { return JSON.parse(localStorage.getItem(KEY) || 'null'); } catch { return null; }
}

export const totalSize = (m) => m.files.reduce((s, f) => s + (f.size || 0), 0);

// The newest models.json on Hugging Face, or null when offline.
export async function remote(timeoutMs = 8000) {
  const ctrl = new AbortController();
  const t = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    const r = await fetch(`${url('models.json')}?t=${Date.now()}`, { cache: 'no-store', signal: ctrl.signal });
    if (!r.ok) return null;
    const m = await r.json();
    return m && Array.isArray(m.files) ? m : null;
  } catch { return null; } finally { clearTimeout(t); }
}

export async function hasFiles(m) {
  if (!m || !('caches' in self)) return false;
  const c = await caches.open(CACHE);
  for (const f of m.files) if (!(await c.match(url(f.file)))) return false;
  return true;
}

export const isNewer = (m, cur = installed()) => !!m && (!cur || String(m.version) !== String(cur.version));

async function enoughSpace(bytes) {
  try {
    const { quota = 0, usage = 0 } = await navigator.storage.estimate();
    return !quota || quota - usage > bytes * 1.2;
  } catch { return true; }
}

// onProgress({ done, total, speed, files: [{ label, size, done }] })
export async function download(m, { onProgress, signal } = {}) {
  if (!('caches' in self)) throw new Error('This browser can\'t store the AI models. Try Chrome, Edge, Safari or Firefox.');
  const total = totalSize(m);
  if (!(await enoughSpace(total))) throw new Error(`Not enough free space on this device. DeepScan needs about ${Math.ceil(total / 1e6)} MB.`);
  try { await navigator.storage?.persist?.(); } catch { /* the browser may say no; models still work */ }
  const cache = await caches.open(CACHE);
  const files = m.files.map((f) => ({ label: f.label || f.id, size: f.size || 0, done: 0 }));
  let done = 0, last = { t: Date.now(), d: 0 }, speed = 0;
  const report = (i, n) => {
    files[i].done += n; done += n;
    const now = Date.now();
    if (now - last.t > 700) { speed = 0.6 * speed + 0.4 * ((done - last.d) / ((now - last.t) / 1000)); last = { t: now, d: done }; }
    onProgress && onProgress({ done, total, speed, files });
  };
  for (let i = 0; i < m.files.length; i++) await getFile(cache, m.files[i], (n) => report(i, n), signal);
  onProgress && onProgress({ done: total, total, speed, files: files.map((f) => ({ ...f, done: f.size })) });
}

async function getFile(cache, f, report, signal) {
  const key = url(f.file);
  if (await cache.match(key)) { report(f.size); return; }
  const n = Math.max(1, Math.ceil(f.size / CHUNK));
  const parts = [];
  for (let i = 0; i < n; i++) {
    const pk = `${key}?part=${i}`;
    parts.push(pk);
    const have = await cache.match(pk);
    if (have) { report(Number(have.headers.get('X-Size')) || CHUNK); continue; }
    const start = i * CHUNK, end = Math.min(f.size, start + CHUNK) - 1;
    let res;
    try {
      res = await fetch(key, { headers: n > 1 ? { Range: `bytes=${start}-${end}` } : {}, signal, cache: 'no-store' });
    } catch (e) {
      if (signal?.aborted) throw new DOMException('Paused', 'AbortError');
      throw new Error('The download stopped. Check your internet connection and tap Resume.');
    }
    if (res.status === 200 && n > 1) {              // the server ignored the range: take the whole file in one go
      parts.length = 0;
      const body = await read(res, report, signal);
      await finish(cache, key, f, [new Blob([body])], []);
      return;
    }
    if (!res.ok) throw new Error(`Couldn't download ${f.file} (error ${res.status}).`);
    const body = await read(res, report, signal);
    await cache.put(pk, new Response(body, { headers: { 'X-Size': String(body.byteLength) } }));
  }
  const blobs = [];
  for (const pk of parts) blobs.push(await (await cache.match(pk)).blob());
  await finish(cache, key, f, blobs, parts);
}

async function read(res, report, signal) {
  if (!res.body) { const b = await res.arrayBuffer(); report(b.byteLength); return b; }
  const reader = res.body.getReader(), chunks = [];
  let size = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); size += value.length; report(value.length);
    }
  } catch (e) {
    report(-size);                                  // this piece will be fetched again
    if (signal?.aborted) throw new DOMException('Paused', 'AbortError');
    throw new Error('The download stopped. Check your internet connection and tap Resume.');
  }
  const out = new Uint8Array(size);
  let p = 0;
  for (const c of chunks) { out.set(c, p); p += c.length; }
  return out.buffer;
}

async function finish(cache, key, f, blobs, parts) {
  const blob = new Blob(blobs, { type: 'application/octet-stream' });
  if (f.size && blob.size !== f.size) {
    for (const pk of parts) await cache.delete(pk);
    throw new Error(`${f.file} arrived damaged. Tap Resume to try again.`);
  }
  if (f.sha256 && crypto.subtle) {
    const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', await blob.arrayBuffer()))].map((b) => b.toString(16).padStart(2, '0')).join('');
    if (hash !== f.sha256) {
      for (const pk of parts) await cache.delete(pk);
      throw new Error(`${f.file} didn't match its fingerprint. Tap Resume to download it again.`);
    }
  }
  await cache.put(key, new Response(blob));
  for (const pk of parts) await cache.delete(pk);
}

// Switch the app to this version and delete files no longer needed.
export async function activate(m) {
  localStorage.setItem(KEY, JSON.stringify(m));
  const keep = new Set(m.files.map((f) => url(f.file)));
  const cache = await caches.open(CACHE);
  for (const req of await cache.keys()) {
    const u = req.url.split('?part=')[0];
    if (!keep.has(u) && !req.url.includes('?part=')) await cache.delete(req);
  }
}

export async function removeAll() {
  localStorage.removeItem(KEY);
  await caches.delete(CACHE);
}
