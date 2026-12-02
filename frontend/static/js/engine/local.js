// Runs a scan on this device: reads the photo or video in the page, then hands
// the pixels to the background worker (worker.js) that runs the models.
import * as models from './models.js';

let worker = null, ready = null, seq = 0, offscreen = false;
const pending = new Map();
const MAX_PIXELS = 40e6;          // bigger photos are scaled down to 40 MP first

// Phones with little memory or few cores skip some of the extra close-up checks.
export const lightDevice = () => (navigator.deviceMemory && navigator.deviceMemory <= 3) || (navigator.hardwareConcurrency || 4) <= 4;

function call(type, data = {}, transfer = [], onProgress) {
  const id = ++seq;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, type, ...data }, transfer);
  });
}

function spawn() {
  worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  worker.onmessage = (e) => {
    const p = pending.get(e.data.id);
    if (!p) return;
    if ('progress' in e.data) { p.onProgress && p.onProgress(e.data.progress); return; }
    pending.delete(e.data.id);
    if (e.data.ok) p.resolve(e.data); else p.reject(new Error(e.data.error));
  };
  worker.onerror = (e) => {
    for (const p of pending.values()) p.reject(new Error(e.message || 'The detection engine stopped. Reload the app.'));
    pending.clear();
    stop();
  };
}

// Loads the installed models into the worker (a second or two, once per session).
export function start() {
  if (ready) return ready;
  const m = models.installed();
  if (!m) return Promise.reject(new Error('Download the AI models first.'));
  spawn();
  ready = call('init', { manifest: m, base: models.base() }).then((r) => { offscreen = r.offscreen; return r; })
    .catch((e) => { stop(); throw e; });
  return ready;
}

export function stop() {
  worker?.terminate();
  worker = null; ready = null;
}

// What the settings screen shows about the installed models.
export function modelInfo(m = models.installed()) {
  if (!m) return [];
  return m.files.filter((f) => f.meta).map((f) => ({
    role: f.id, version: String(f.meta.version), test_metrics: f.meta.test_metrics || {}, int8: !!f.meta.int8,
  }));
}

// ── reading files ─────────────────────────────────────────────────────────
async function headTail(file, n = 4 * 1024 * 1024) {
  if (file.size <= 2 * n) return new Uint8Array(await file.arrayBuffer());
  const [a, b] = await Promise.all([file.slice(0, n).arrayBuffer(), file.slice(file.size - n).arrayBuffer()]);
  const out = new Uint8Array(2 * n);
  out.set(new Uint8Array(a)); out.set(new Uint8Array(b), n);
  return out;
}

async function sha256(file) {
  if (!crypto.subtle || file.size > 150 * 1048576) return null;
  const h = await crypto.subtle.digest('SHA-256', await file.arrayBuffer());
  return [...new Uint8Array(h)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

function formatOf(head) {
  const s = (a, b) => String.fromCharCode(...head.subarray(a, b));
  if (head[0] === 0xff && head[1] === 0xd8) return 'JPEG';
  if (s(1, 4) === 'PNG') return 'PNG';
  if (s(0, 4) === 'RIFF' && s(8, 12) === 'WEBP') return 'WEBP';
  if (s(0, 3) === 'GIF') return 'GIF';
  if (s(0, 2) === 'BM') return 'BMP';
  if (['ftypheic', 'ftypheix', 'ftypmif1', 'ftypmsf1', 'ftypheim', 'ftyphevc'].includes(s(4, 12))) return 'HEIC';
  if (s(4, 8) === 'ftyp') return s(8, 12).trim().toUpperCase() === 'QT' ? 'MOV' : 'MP4';
  if (head[0] === 0x1a && head[1] === 0x45) return 'WEBM';
  return null;
}

function canvas(w, h) {
  if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
  const c = document.createElement('canvas'); c.width = w; c.height = h; return c;
}

async function jpegB64(src, side, quality = 0.82) {
  const w = src.width || src.videoWidth, h = src.height || src.videoHeight;
  const s = Math.min(1, side / Math.max(w, h));
  const c = canvas(Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s)));
  c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
  const blob = c.convertToBlob ? await c.convertToBlob({ type: 'image/jpeg', quality }) : await new Promise((r) => c.toBlob(r, 'image/jpeg', quality));
  const bytes = new Uint8Array(await blob.arrayBuffer());
  let bin = '';
  for (let i = 0; i < bytes.length; i += 8192) bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  return btoa(bin);
}

function rgbaOf(bitmap) {
  const c = canvas(bitmap.width, bitmap.height);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0);
  return g.getImageData(0, 0, c.width, c.height).data;
}

async function pixelsMsg(bitmap) {
  // Hand the picture over to the worker without copying it when the worker can draw it itself.
  if (offscreen) return { msg: { bitmap, w: bitmap.width, h: bitmap.height }, transfer: [bitmap] };
  const rgba = rgbaOf(bitmap);
  const msg = { rgba, w: bitmap.width, h: bitmap.height };
  bitmap.close?.();
  return { msg, transfer: [rgba.buffer] };
}

async function decodeImage(file, format) {
  let bitmap;
  try { bitmap = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch {
    if (format === 'HEIC') throw new Error('This browser can\'t open HEIC photos. On iPhone use Safari, or share the photo as JPEG (Settings > Camera > Formats > Most Compatible).');
    throw new Error('This image couldn\'t be opened. It may be damaged or in an unusual format.');
  }
  const px = bitmap.width * bitmap.height;
  if (px > MAX_PIXELS) {
    const s = Math.sqrt(MAX_PIXELS / px);
    const small = await createImageBitmap(bitmap, { resizeWidth: Math.round(bitmap.width * s), resizeHeight: Math.round(bitmap.height * s), resizeQuality: 'high' });
    bitmap.close?.();
    bitmap = small;
  }
  return bitmap;
}

function waitFor(el, ev, ms) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => { cleanup(); reject(new Error('timeout')); }, ms);
    const ok = () => { cleanup(); resolve(); };
    const bad = () => { cleanup(); reject(new Error('error')); };
    const cleanup = () => { clearTimeout(t); el.removeEventListener(ev, ok); el.removeEventListener('error', bad); };
    el.addEventListener(ev, ok, { once: true });
    el.addEventListener('error', bad, { once: true });
  });
}

async function sampleVideo(file, n, onProgress, signal) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true; v.preload = 'auto';
  const src = URL.createObjectURL(file);
  v.src = src;
  try {
    try { await waitFor(v, 'loadeddata', 20000); }
    catch { throw new Error('This video can\'t be played in this browser. Try exporting it as MP4 (H.264).'); }
    try { await v.play(); v.pause(); } catch { /* autoplay may be blocked; seeking still works */ }
    const dur = Number.isFinite(v.duration) ? v.duration : 0;
    const times = dur > 0.2 ? Array.from({ length: n }, (_, i) => (n === 1 ? dur / 2 : (i * (dur - 0.1)) / (n - 1))) : [0];
    const frames = [], thumbs = [];
    let mid = null;
    for (let i = 0; i < times.length; i++) {
      if (signal?.aborted) throw new Error('Scan cancelled.');
      if (Math.abs(v.currentTime - times[i]) > 0.01) {
        v.currentTime = times[i];
        try { await waitFor(v, 'seeked', 6000); } catch { continue; }
      }
      if (!v.videoWidth) continue;
      const bitmap = await createImageBitmap(v);
      thumbs.push(await jpegB64(bitmap, 160, 0.72));
      if (i === Math.floor(times.length / 2)) mid = await jpegB64(bitmap, 640);
      frames.push({ bitmap, t: times[i] });
      onProgress && onProgress(0.25 * (i + 1) / times.length);
    }
    if (!frames.length) throw new Error('No frames could be read from this video.');
    return {
      frames, thumbs, preview: mid || thumbs[0],
      info: { width: v.videoWidth, height: v.videoHeight, fps: null, frame_count: null, duration_sec: dur ? Math.round(dur * 100) / 100 : null },
    };
  } finally {
    v.removeAttribute('src'); v.load();
    URL.revokeObjectURL(src);
  }
}

// ── the scan ──────────────────────────────────────────────────────────────
// settings: { mode, threshold, frames }   onProgress(0..1)
export async function analyse(file, kind, settings, { onProgress, signal } = {}) {
  const onAbort = () => { stop(); };
  signal?.addEventListener('abort', onAbort);
  try {
    await start();
    const bytes = await headTail(file);
    const format = formatOf(bytes);
    const light = lightDevice();
    const base = { mode: settings.mode, threshold: Number(settings.threshold) };
    const info = { name: file.name || 'capture', size: file.size, format: format || (file.name.split('.').pop() || '').toUpperCase(), sha256: await sha256(file) };
    if (kind === 'image') {
      const bitmap = await decodeImage(file, format);
      const preview = await jpegB64(bitmap, 1600, 0.85);
      onProgress && onProgress(0.1);
      const { msg, transfer } = await pixelsMsg(bitmap);
      const r = await call('image', { ...msg, bytes, info, settings: { ...base, maxTiles: light ? 2 : 4 } }, transfer,
        (p) => onProgress && onProgress(0.1 + 0.9 * p));
      return { ...r.result, preview_b64: preview };
    }
    const n = Math.max(4, Math.min(64, Number(settings.frames) || 16));
    const vid = await sampleVideo(file, n, onProgress, signal);
    const frames = [], transfer = [];
    for (const f of vid.frames) {
      const { msg, transfer: t } = await pixelsMsg(f.bitmap);
      frames.push({ ...msg, t: f.t }); transfer.push(...t);
    }
    const r = await call('video', { frames, bytes, info: { ...info, video: vid.info }, settings: { ...base, maxTiles: light ? 0 : 2 } }, transfer,
      (p) => onProgress && onProgress(0.25 + 0.75 * p));
    const result = r.result;
    result.timeline.forEach((t, k) => { t.thumb_b64 = vid.thumbs[k]; });
    result.preview_b64 = vid.preview;
    return result;
  } catch (e) {
    if (signal?.aborted) throw new Error('Scan cancelled.');
    throw e;
  } finally {
    signal?.removeEventListener('abort', onAbort);
  }
}
