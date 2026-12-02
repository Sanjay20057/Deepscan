// Background thread that runs the AI models, so the app never freezes.
// It reads the downloaded models from the browser's storage (Cache API),
// runs them with ONNX Runtime (WebAssembly, several CPU threads when the page
// is cross-origin isolated) and sends back the finished result.
import * as ort from '../../vendor/ort/ort.wasm.min.mjs';
import { Engine } from './pipeline.js';

const MODEL_CACHE = 'deepscan-models';
let engine = null;
let loading = null;

ort.env.wasm.wasmPaths = new URL('../../vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(4, (navigator.hardwareConcurrency || 2) - 1)) : 1;
ort.env.logLevel = 'error';

async function modelBytes(base, file) {
  const cache = await caches.open(MODEL_CACHE);
  const res = await cache.match(`${base}/${file}`);
  if (!res) throw new Error(`Model file ${file} is missing. Open Settings and download the models again.`);
  return new Uint8Array(await res.arrayBuffer());
}

async function init(manifest, base) {
  const opts = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  const sessions = {};
  for (const f of manifest.files) {
    sessions[f.id] = await ort.InferenceSession.create(await modelBytes(base, f.file), opts);
  }
  engine = new Engine(ort, sessions, manifest);
  return { models: engine.info(), threads: ort.env.wasm.numThreads };
}

function pixels(bitmap) {
  const c = new OffscreenCanvas(bitmap.width, bitmap.height);
  const g = c.getContext('2d', { willReadFrequently: true });
  g.drawImage(bitmap, 0, 0);
  bitmap.close?.();
  return g.getImageData(0, 0, c.width, c.height).data;
}

self.onmessage = async (e) => {
  const { id, type } = e.data;
  const reply = (msg, transfer) => self.postMessage({ id, ...msg }, transfer || []);
  try {
    if (type === 'init') {
      loading = init(e.data.manifest, e.data.base);
      reply({ ok: true, ...(await loading), offscreen: typeof OffscreenCanvas !== 'undefined' });
      return;
    }
    if (loading) await loading;
    if (!engine) throw new Error('The AI models are not loaded yet.');
    const onProgress = (p) => reply({ progress: p });
    const settings = { ...e.data.settings, runtime: `on-device, ${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? 's' : ''}` };
    if (type === 'image') {
      const d = e.data;
      const rgba = d.bitmap ? pixels(d.bitmap) : d.rgba;
      const result = await engine.analyseImage({ rgba, w: d.w, h: d.h, bytes: d.bytes, info: d.info, settings, onProgress });
      reply({ ok: true, result });
    } else if (type === 'video') {
      const frames = e.data.frames.map((f) => ({ rgba: f.bitmap ? pixels(f.bitmap) : f.rgba, w: f.w, h: f.h, t: f.t }));
      const result = await engine.analyseVideo({ frames, bytes: e.data.bytes, info: e.data.info, settings, onProgress });
      reply({ ok: true, result });
    } else if (type === 'release') {
      for (const s of Object.values(engine.sessions)) await s.release?.();
      engine = null; loading = null;
      reply({ ok: true });
    }
  } catch (err) {
    reply({ ok: false, error: String(err?.message || err) });
  }
};
