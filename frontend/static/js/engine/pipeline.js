// Turns pixels into a DeepScan result (the same JSON the old server returned).
// The ONNX runtime is passed in, so this file runs both in the browser's worker
// (onnxruntime-web) and in Node for the tests (onnxruntime-node).
import {
  CLASSES, rgbaToRgb, limit, toTensor, toClasses, runModels, verdict, applyCredentials, classDict,
  faceInput, decodeFaces, faceCrop, checkWatermarks, metadataSignals, readExif, resize,
} from './core.js';

const r4 = (v) => Math.round(v * 10000) / 10000;

export class Engine {
  // sessions: { face, scratch, finetuned } ONNX sessions; manifest: models.json
  constructor(ort, sessions, manifest) {
    this.ort = ort;
    this.sessions = sessions;
    this.manifest = manifest;
    this.metas = {};
    for (const f of manifest.files) if (f.meta && sessions[f.id]) this.metas[f.id] = f.meta;
    this.weights = manifest.ensemble || {};
  }

  rolesFor(mode) {
    return this.metas[mode] ? { [mode]: this.metas[mode] } : this.metas;
  }

  async predict(role, imgs, batch = 4) {
    const meta = this.metas[role], sess = this.sessions[role], out = [];
    const name = sess.inputNames[0], s = meta.input_size;
    for (let i = 0; i < imgs.length; i += batch) {
      const part = imgs.slice(i, i + batch);
      const t = new this.ort.Tensor('float32', toTensor(part, meta), [part.length, 3, s, s]);
      const res = await sess.run({ [name]: t });
      const raw = res[sess.outputNames[0]].data;
      out.push(...toClasses(raw instanceof Float32Array ? raw : Float32Array.from(raw), part.length, meta));
      t.dispose?.();
    }
    return out;
  }

  async findFaces(img) {
    const sess = this.sessions.face;
    if (!sess) return [];
    const { tensor, scale } = faceInput(img);
    const res = await sess.run({ [sess.inputNames[0]]: new this.ort.Tensor('float32', tensor, [1, 3, 640, 640]) });
    const outs = {};
    for (const k of sess.outputNames) outs[k] = res[k].data;
    return decodeFaces(outs, scale);
  }

  async views(img) {
    const faces = await this.findFaces(img);
    if (!faces.length) return { crop: null, face: null };
    const f = faces[0];
    const [x, y, bw, bh] = f.box;
    return {
      crop: faceCrop(img, f),
      face: { count: faces.length, box: [x / img.w, y / img.h, bw / img.w, bh / img.h], score: Math.round(f.score * 1000) / 1000 },
    };
  }

  // rgba: full-resolution pixels; bytes: head and tail of the file; info: { name, size, format }
  async analyseImage({ rgba, w, h, bytes, info, settings, onProgress }) {
    const t0 = Date.now();
    const step = progress(onProgress, 9);
    let marks = [];
    try { marks = checkWatermarks(rgba, w, h); } catch { marks = []; }
    step();
    const img = limit(rgbaToRgb(rgba, w, h));
    const { crop, face } = await this.views(img);
    step();
    const metas = this.rolesFor(settings.mode);
    const res = await runModels((r, x) => this.predict(r, x), metas, this.weights, [img], [crop], settings.maxTiles ?? 4, step);
    const probs = res.combined[0];
    const multiclass = Object.values(metas).every((m) => m.output !== 'sigmoid_fake');
    const signals = metadataSignals(bytes);
    signals.watermarks = marks;
    const exif = readExif(bytes);
    return {
      media_type: 'image',
      filename: info.name,
      verdict: applyCredentials(verdict(probs, settings.threshold, multiclass), signals),
      classes: multiclass ? classDict(probs) : null,
      models: this.modelBlock(res.perModel, (p) => p[0]),
      mode: settings.mode,
      face,
      file: { size_bytes: info.size, format: info.format, width: w, height: h, sha256: info.sha256 || null, ...exif },
      signals,
      seconds: Math.round((Date.now() - t0) / 10) / 100,
      on_device: true,
      runtime: settings.runtime || null,
    };
  }

  // frames: [{ rgba, w, h, t }] sampled from the video
  async analyseVideo({ frames, bytes, info, settings, onProgress }) {
    const t0 = Date.now();
    const step = progress(onProgress, frames.length + 6);
    const fulls = [], crops = [];
    let withFace = 0, firstFace = null;
    for (const f of frames) {
      const img = limit(rgbaToRgb(f.rgba, f.w, f.h));
      const v = await this.views(img);
      fulls.push(img); crops.push(v.crop);
      if (v.face) { withFace++; firstFace = firstFace || v.face; }
      step();
    }
    const metas = this.rolesFor(settings.mode);
    const res = await runModels((r, x) => this.predict(r, x), metas, this.weights, fulls, crops, settings.maxTiles ?? 2, step);
    const comb = res.combined;
    const multiclass = Object.values(metas).every((m) => m.output !== 'sigmoid_fake');
    const mean = [0, 1, 2, 3].map((j) => comb.reduce((s, p) => s + p[j], 0) / comb.length);
    const fakes = comb.map((p) => 1 - p[0]);
    const avg = fakes.reduce((a, b) => a + b, 0) / fakes.length;
    const spread = Math.sqrt(fakes.reduce((s, v) => s + (v - avg) ** 2, 0) / fakes.length);
    const signals = metadataSignals(bytes);
    return {
      media_type: 'video',
      filename: info.name,
      verdict: applyCredentials(verdict(mean, settings.threshold, multiclass), signals),
      classes: multiclass ? classDict(mean) : null,
      models: this.modelBlock(res.perModel, (ps) => [0, 1, 2, 3].map((j) => ps.reduce((s, p) => s + p[j], 0) / ps.length)),
      mode: settings.mode,
      face: firstFace,
      frames: {
        analysed: frames.length, with_face: withFace, flagged_above_0_8: fakes.filter((v) => v >= 0.8).length,
        min_fake: r4(Math.min(...fakes)), max_fake: r4(Math.max(...fakes)), spread: r4(spread),
      },
      timeline: frames.map((f, k) => ({
        frame_index: k, timestamp_sec: Math.round(f.t * 100) / 100, fake_probability: r4(fakes[k]),
        label: verdict(comb[k], settings.threshold, multiclass).label, face: !!crops[k],
      })),
      file: { size_bytes: info.size, format: info.format, sha256: info.sha256 || null, ...info.video },
      signals,
      seconds: Math.round((Date.now() - t0) / 10) / 100,
      on_device: true,
      runtime: settings.runtime || null,
    };
  }

  modelBlock(perModel, reduce) {
    const out = {};
    for (const [role, ps] of Object.entries(perModel)) {
      const m = this.metas[role], v = reduce(ps);
      out[role] = { version: String(m.version), fake_probability: r4(1 - v[0]), classes: m.output !== 'sigmoid_fake' ? classDict(v) : null };
    }
    return out;
  }

  info() {
    return Object.entries(this.metas).map(([role, m]) => ({
      role, name: m.file, version: String(m.version), description: m.description, classes: m.classes || CLASSES,
      multiclass: m.output !== 'sigmoid_fake', input_size: m.input_size, test_metrics: m.test_metrics || {},
    }));
  }
}

function progress(cb, total) {
  let n = 0;
  return () => { n++; cb && cb(Math.min(1, n / total)); };
}

export { resize };
