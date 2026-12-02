// DeepScan's detection logic, run on the user's own device.
// A line-by-line port of backend/app (analyze.py, models.py, faces.py,
// watermarks.py, forensics.py), so the phone gives the same answers the
// Python server gave. Pure JavaScript: no DOM, so it runs in a Web Worker
// and in Node for the tests (tools/test_engine.mjs).
//
// An image here is { w, h, data } with data = Uint8Array of RGB bytes.

export const CLASSES = ['real', 'face_swap', 'ai_edited', 'ai_generated'];
const TITLES = { real: 'Real', face_swap: 'Face swap', ai_edited: 'AI-edited', ai_generated: 'AI-generated', fake: 'Likely fake' };
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
export const MAX_IMAGE_SIDE = 2048;

// ── pixels ────────────────────────────────────────────────────────────────
export function rgbaToRgb(rgba, w, h) {
  const out = new Uint8Array(w * h * 3);
  for (let i = 0, j = 0, n = w * h * 4; i < n; i += 4, j += 3) {
    out[j] = rgba[i]; out[j + 1] = rgba[i + 1]; out[j + 2] = rgba[i + 2];
  }
  return { w, h, data: out };
}

export function crop(img, x0, y0, x1, y1) {
  const w = x1 - x0, h = y1 - y0, out = new Uint8Array(w * h * 3);
  for (let y = 0; y < h; y++) out.set(img.data.subarray(((y0 + y) * img.w + x0) * 3, ((y0 + y) * img.w + x1) * 3), y * w * 3);
  return { w, h, data: out };
}

// Weights for one axis of OpenCV's INTER_AREA (exact pixel-area average when shrinking).
function areaTaps(src, dst) {
  const scale = src / dst, taps = [];
  for (let d = 0; d < dst; d++) {
    const a = d * scale, b = a + scale, list = [];
    for (let s = Math.floor(a); s < Math.min(src, Math.ceil(b)); s++) {
      const wgt = Math.min(b, s + 1) - Math.max(a, s);
      if (wgt > 1e-9) list.push(s, wgt / scale);
    }
    taps.push(list);
  }
  return taps;
}

// Bilinear weights (OpenCV's INTER_AREA falls back to this when enlarging).
function linearTaps(src, dst) {
  const scale = src / dst, taps = [];
  for (let d = 0; d < dst; d++) {
    let f = (d + 0.5) * scale - 0.5;
    let s0 = Math.floor(f); let t = f - s0;
    if (s0 < 0) { s0 = 0; t = 0; }
    if (s0 >= src - 1) { s0 = src - 1; t = 0; }
    taps.push(t ? [s0, 1 - t, s0 + 1, t] : [s0, 1]);
  }
  return taps;
}

// Same result as cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA), to within rounding.
export function resize(img, dw, dh) {
  if (dw === img.w && dh === img.h) return img;
  const shrink = dw <= img.w && dh <= img.h;
  const tx = shrink ? areaTaps(img.w, dw) : linearTaps(img.w, dw);
  const ty = shrink ? areaTaps(img.h, dh) : linearTaps(img.h, dh);
  const tmp = new Float32Array(img.h * dw * 3);
  const src = img.data;
  for (let y = 0; y < img.h; y++) {
    const row = y * img.w * 3, orow = y * dw * 3;
    for (let x = 0; x < dw; x++) {
      const t = tx[x]; let r = 0, g = 0, b = 0;
      for (let k = 0; k < t.length; k += 2) { const p = row + t[k] * 3, wt = t[k + 1]; r += src[p] * wt; g += src[p + 1] * wt; b += src[p + 2] * wt; }
      const o = orow + x * 3; tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b;
    }
  }
  const out = new Uint8Array(dw * dh * 3);
  for (let y = 0; y < dh; y++) {
    const t = ty[y], orow = y * dw * 3;
    for (let x = 0; x < dw * 3; x++) {
      let v = 0;
      for (let k = 0; k < t.length; k += 2) v += tmp[t[k] * dw * 3 + x] * t[k + 1];
      out[orow + x] = v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
    }
  }
  return { w: dw, h: dh, data: out };
}

export function limit(img, side = MAX_IMAGE_SIDE) {
  if (Math.max(img.w, img.h) <= side) return img;
  const s = side / Math.max(img.w, img.h);
  return resize(img, Math.trunc(img.w * s), Math.trunc(img.h * s));
}

// ── models ────────────────────────────────────────────────────────────────
// Turns images into the network's input (NCHW float, ImageNet normalisation).
export function toTensor(imgs, meta) {
  const s = meta.input_size, plane = s * s, out = new Float32Array(imgs.length * 3 * plane);
  imgs.forEach((im, n) => {
    const r = resize(im, s, s).data, base = n * 3 * plane;
    for (let i = 0; i < plane; i++) {
      for (let c = 0; c < 3; c++) {
        let v = r[i * 3 + c] / 255;
        if (meta.normalize === 'imagenet') v = (v - MEAN[c]) / STD[c];
        else if (meta.normalize === 'minus_one_one') v = v * 2 - 1;
        out[base + c * plane + i] = v;
      }
    }
  });
  return out;
}

// Raw network output (N x K) -> N arrays of the four CLASSES probabilities.
export function toClasses(raw, n, meta) {
  const k = raw.length / n, out = [];
  for (let i = 0; i < n; i++) {
    const row = Array.from(raw.subarray(i * k, i * k + k));
    const p = [0, 0, 0, 0];
    if (meta.output === 'sigmoid_fake') { p[0] = 1 - row[0]; p[3] = row[0]; out.push(p); continue; }
    let probs = row;
    if (meta.output === 'logits') {
      const m = Math.max(...row), e = row.map((v) => Math.exp(v - m)), sum = e.reduce((a, b) => a + b, 0);
      probs = e.map((v) => v / sum);
    }
    (meta.classes || CLASSES).forEach((cls, j) => { const at = CLASSES.indexOf(cls); if (at >= 0) p[at] = probs[j]; });
    out.push(p);
  }
  return out;
}

// Same tile positions as training (training/deepscan_train/data.py).
export function tileBoxes(w, h, size, maxTiles = 4) {
  if (w < size || h < size) return [];
  const xs = w < size * 1.5 ? [Math.trunc((w - size) / 2)] : [0.2, 0.8].map((f) => pyRound((w - size) * f));
  const ys = h < size * 1.5 ? [Math.trunc((h - size) / 2)] : [0.2, 0.8].map((f) => pyRound((h - size) * f));
  const out = [];
  for (const y of ys) for (const x of xs) out.push([x, y, x + size, y + size]);
  return out.slice(0, maxTiles);
}

function pyRound(v) {   // Python's round(): halves go to the even number
  const f = Math.floor(v), d = v - f;
  if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1;
  return Math.round(v);
}

export function tilesOf(img, size, shortSide, maxTiles) {
  const s = shortSide / Math.min(img.w, img.h);
  let im = img;
  if (s < 1) im = resize(img, Math.max(1, pyRound(img.w * s)), Math.max(1, pyRound(img.h * s)));
  return tileBoxes(im.w, im.h, size, maxTiles).map(([x0, y0, x1, y1]) => crop(im, x0, y0, x1, y1));
}

const mix = (a, b, wa = 0.5) => a.map((v, i) => wa * v + (1 - wa) * b[i]);
const meanOf = (rows) => rows[0].map((_, j) => rows.reduce((s, r) => s + r[j], 0) / rows.length);

// predict(role, images) -> Promise<array of 4-probability arrays>
export async function runModels(predict, metas, weights, fulls, crops, maxTiles, onStep) {
  const perModel = {};
  for (const role of Object.keys(metas)) {
    const m = metas[role];
    let pFull = await predict(role, fulls);
    onStep && onStep();
    if (m.tiles && maxTiles) {
      const groups = fulls.map((f) => tilesOf(f, m.input_size, m.tile_short_side || 512, maxTiles));
      const flat = groups.flat();
      if (flat.length) {
        const pt = await predict(role, flat);
        let k = 0;
        pFull = pFull.map((p, i) => {
          const g = groups[i];
          if (!g.length) return p;
          const r = mix(p, meanOf(pt.slice(k, k + g.length)));
          k += g.length;
          return r;
        });
      }
      onStep && onStep();
    }
    let p = pFull;
    const idx = crops.map((c, i) => (c ? i : -1)).filter((i) => i >= 0);
    if ((m.views || 'both') === 'both' && idx.length) {
      const pFace = await predict(role, idx.map((i) => crops[i]));
      p = pFull.map((x) => x.slice());
      idx.forEach((i, k) => {
        const row = mix(pFull[i], pFace[k]);
        row[1] = Math.max(pFull[i][1], pFace[k][1]);
        const s = row.reduce((a, b) => a + b, 0);
        p[i] = row.map((v) => v / s);
      });
      onStep && onStep();
    }
    perModel[role] = p;
  }
  const roles = Object.keys(perModel);
  let combined;
  if (roles.length === 1) combined = perModel[roles[0]];
  else {
    const total = roles.reduce((s, r) => s + (weights[r] ?? 1), 0) || 1;
    combined = perModel[roles[0]].map((_, i) => [0, 1, 2, 3].map((j) => roles.reduce((s, r) => s + (weights[r] ?? 1) * perModel[r][i][j], 0) / total));
  }
  return { perModel, combined };
}

const r4 = (v) => Math.round(v * 10000) / 10000;

export function verdict(probs, threshold, multiclass = true) {
  const fake = 1 - probs[0];
  let label;
  if (fake < threshold) label = 'real';
  else if (!multiclass) label = 'fake';
  else { let j = 1; for (let k = 2; k < 4; k++) if (probs[k] > probs[j]) j = k; label = CLASSES[j]; }
  const margin = Math.abs(fake - threshold);
  const confidence = margin >= 0.30 ? 'High' : margin >= 0.15 ? 'Medium' : 'Low';
  return { label, title: TITLES[label], fake_probability: r4(fake), confidence, threshold };
}

// A label written into the file by the tool that made it outweighs any model guess.
export function applyCredentials(v, signals) {
  const cr = signals?.credentials;
  const marks = signals?.watermarks || [];
  if (cr && cr.kind && cr.valid) {
    const who = cr.issuer || cr.generator || 'the tool that made it';
    const tool = cr.tools?.length ? ` (${cr.tools.join(', ')})` : '';
    return { ...v, label: cr.kind, title: TITLES[cr.kind], fake_probability: Math.max(v.fake_probability, 0.99), confidence: 'Certain',
      model_fake_probability: v.fake_probability,
      basis: `Signed Content Credentials from ${who}${tool} say this was ${cr.kind === 'ai_generated' ? 'made with generative AI.' : 'changed with generative AI.'}` };
  }
  if (marks.length) {
    return { ...v, label: 'ai_generated', title: TITLES.ai_generated, fake_probability: Math.max(v.fake_probability, 0.97), confidence: 'High',
      model_fake_probability: v.fake_probability,
      basis: `The pixels carry the invisible ${marks[0].name}, which this AI tool adds to everything it makes.` };
  }
  const tags = signals?.ai_tags || [];
  let kind = null, who = '';
  if (cr && cr.kind) { kind = cr.kind; who = cr.issuer || cr.generator || ''; }
  else if (tags.some((t) => t.includes('made by'))) kind = 'ai_generated';
  else if (tags.some((t) => t.includes('edited'))) kind = 'ai_edited';
  if (!kind) return v;
  return { ...v, label: kind, title: TITLES[kind], fake_probability: Math.max(v.fake_probability, 0.9), confidence: 'High',
    model_fake_probability: v.fake_probability,
    basis: `The file is labelled as ${kind === 'ai_generated' ? 'made' : 'changed'} with generative AI${who ? ` by ${who}` : ''}. The label isn't verified, so this is strong evidence, not proof.` };
}

export const classDict = (p) => Object.fromEntries(CLASSES.map((c, i) => [c, r4(p[i])]));

// ── faces (YuNet, the same detector OpenCV uses) ─────────────────────────
const DETECT_SIDE = 640, MARGIN = 0.30;

export function faceInput(img) {
  const scale = Math.min(1, DETECT_SIDE / Math.max(img.w, img.h));
  const small = resize(img, Math.max(1, Math.trunc(img.w * scale)), Math.max(1, Math.trunc(img.h * scale)));
  const plane = 640 * 640, t = new Float32Array(3 * plane);
  for (let y = 0; y < small.h; y++) {
    for (let x = 0; x < small.w; x++) {
      const s = (y * small.w + x) * 3, d = y * 640 + x;
      t[d] = small.data[s + 2]; t[plane + d] = small.data[s + 1]; t[2 * plane + d] = small.data[s];   // BGR
    }
  }
  return { tensor: t, scale };
}

// outputs: { cls_8, obj_8, bbox_8, cls_16, ... } as Float32Arrays
export function decodeFaces(outputs, scale, scoreTh = 0.7, nmsTh = 0.3) {
  const found = [];
  for (const s of [8, 16, 32]) {
    const cols = 640 / s, rows = 640 / s;
    const cls = outputs[`cls_${s}`], obj = outputs[`obj_${s}`], box = outputs[`bbox_${s}`];
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const i = r * cols + c;
        const sc = Math.sqrt(Math.min(1, Math.max(0, cls[i])) * Math.min(1, Math.max(0, obj[i])));
        if (sc < scoreTh) continue;
        const cx = (c + box[i * 4]) * s, cy = (r + box[i * 4 + 1]) * s;
        const w = Math.exp(box[i * 4 + 2]) * s, h = Math.exp(box[i * 4 + 3]) * s;
        found.push({ x: cx - w / 2, y: cy - h / 2, w, h, score: sc });
      }
    }
  }
  found.sort((a, b) => b.score - a.score);
  const keep = [];
  for (const f of found) {
    if (keep.every((k) => iou(k, f) <= nmsTh)) keep.push(f);
    if (keep.length >= 50) break;
  }
  const faces = keep.map((f) => ({ box: [Math.trunc(f.x / scale), Math.trunc(f.y / scale), Math.trunc(f.w / scale), Math.trunc(f.h / scale)], score: f.score }));
  faces.sort((a, b) => b.box[2] * b.box[3] - a.box[2] * a.box[3]);
  return faces;
}

function iou(a, b) {
  const x0 = Math.max(a.x, b.x), y0 = Math.max(a.y, b.y), x1 = Math.min(a.x + a.w, b.x + b.w), y1 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x1 - x0) * Math.max(0, y1 - y0);
  return inter / (a.w * a.h + b.w * b.h - inter);
}

export function faceCrop(img, face) {
  const [x, y, bw, bh] = face.box;
  const side = Math.trunc(Math.max(bw, bh) * (1 + 2 * MARGIN));
  const cx = x + Math.floor(bw / 2), cy = y + Math.floor(bh / 2);
  const x0 = Math.max(0, cx - Math.floor(side / 2)), y0 = Math.max(0, cy - Math.floor(side / 2));
  const x1 = Math.min(img.w, x0 + side), y1 = Math.min(img.h, y0 + side);
  if (x1 - x0 < 8 || y1 - y0 < 8) return null;
  return crop(img, x0, y0, x1, y1);
}

// ── invisible pixel watermarks (Stable Diffusion / SDXL, "invisible-watermark" dwtDct) ──
const SDXL_BITS = '101100111110110010010000011110111011000110011110'.split('').map(Number);
const SD1_BITS = [...'StableDiffusionV1'].flatMap((ch) => ch.charCodeAt(0).toString(2).padStart(8, '0').split('').map(Number));
const MARKS = [['Stable Diffusion XL watermark', SDXL_BITS], ['Stable Diffusion watermark', SD1_BITS]];

// rgba: full-resolution pixels (never resized: resizing destroys the mark).
export function checkWatermarks(rgba, w, h) {
  if (w * h < 256 * 256) return [];
  const found = [];
  // The SD scripts encode BGR; diffusers (SDXL) passes RGB in the same slot. Try both.
  for (const swap of [false, true]) {
    const bits = blockBits(rgba, w, h, swap);
    for (const [name, target] of MARKS) {
      const got = decodeBits(bits, target.length);
      const match = got.reduce((s, b, i) => s + (b === target[i] ? 1 : 0), 0) / target.length;
      if (match >= 0.9 && !found.some((f) => f.name === name)) found.push({ name, match: Math.round(match * 1000) / 1000 });
    }
  }
  return found;
}

function blockBits(rgba, w, h, swap) {
  const H4 = Math.floor(h / 4) * 4, W4 = Math.floor(w / 4) * 4, lh = H4 / 2, lw = W4 / 2;
  const ll = new Float32Array(lh * lw);
  const u = (x, y) => {
    const p = (y * w + x) * 4;
    const R = swap ? rgba[p + 2] : rgba[p], G = rgba[p + 1], B = swap ? rgba[p] : rgba[p + 2];
    const Y = 0.299 * R + 0.587 * G + 0.114 * B;
    const v = Math.round((B - Y) * 0.492 + 128);
    return v < 0 ? 0 : v > 255 ? 255 : v;
  };
  for (let y = 0; y < lh; y++) {
    for (let x = 0; x < lw; x++) {
      ll[y * lw + x] = (u(2 * x, 2 * y) + u(2 * x + 1, 2 * y) + u(2 * x, 2 * y + 1) + u(2 * x + 1, 2 * y + 1)) / 2;
    }
  }
  const r = Math.floor(lh / 4), c = Math.floor(lw / 4), bits = new Uint8Array(r * c);
  for (let br = 0; br < r; br++) {
    for (let bc = 0; bc < c; bc++) {
      let best = -1, bestV = -1;
      for (let k = 1; k < 16; k++) {
        const v = Math.abs(ll[(br * 4 + (k >> 2)) * lw + bc * 4 + (k & 3)]);
        if (v > bestV) { bestV = v; best = k; }
      }
      bits[br * c + bc] = (bestV % 36) > 18 ? 1 : 0;
    }
  }
  return bits;
}

function decodeBits(bits, length) {
  const n = Math.floor(bits.length / length) * length;
  if (!n) return new Array(length).fill(0);
  const groups = n / length, out = [];
  for (let k = 0; k < length; k++) {
    let s = 0;
    for (let g = 0; g < groups; g++) s += bits[g * length + k];
    out.push((s / groups) * 255 > 127 ? 1 : 0);
  }
  return out;
}

// ── file metadata: AI tags, Content Credentials, camera EXIF ─────────────
const AI_MARKERS = [
  ['trainedAlgorithmicMedia', 'IPTC tag: made by a generative AI model'],
  ['compositeWithTrainedAlgorithmicMedia', 'IPTC tag: edited with generative AI'],
  ['Made with Google AI', 'Google AI label'], ['Google AI', 'Google AI label'],
  ['SynthID', 'Mentions SynthID watermark'], ['Adobe Firefly', 'Adobe Firefly'], ['Midjourney', 'Midjourney'],
  ['DALL-E', 'OpenAI DALL-E'], ['DALLÂ·E', 'OpenAI DALL-E'], ['ChatGPT', 'OpenAI ChatGPT'], ['OpenAI', 'OpenAI'],
  ['Stable Diffusion', 'Stable Diffusion'], ['ComfyUI', 'ComfyUI workflow'], ['"prompt":', 'Generator prompt embedded in file'],
  ['Higgsfield', 'Higgsfield'], ['Magnific', 'Magnific'], ['Freepik', 'Freepik AI'], ['Leonardo.Ai', 'Leonardo AI'],
  ['Ideogram', 'Ideogram'], ['Topaz', 'Topaz AI upscaler'],
];
const C2PA_MARKERS = ['c2pa', 'C2PA', 'jumb', 'contentauth'];
const MAKERS = ['Google', 'OpenAI', 'Adobe', 'Microsoft', 'Magnific', 'Freepik', 'Runway', 'Midjourney', 'Meta', 'Samsung', 'Leica', 'Nikon', 'Sony', 'Canon', 'Truepic', 'Higgsfield', 'Stability AI', 'Black Forest Labs', 'Kling', 'TikTok', 'LinkedIn'];
const ACTIONS = /c2pa\.(created|edited|opened|placed|converted|resized|cropped|color_adjustments|filtered|drawing|transcoded|repackaged|published|removed|orientation)/g;

// bytes: the first and last few MB of the file (metadata lives there).
export function metadataSignals(bytes) {
  let text = '';
  for (let i = 0; i < bytes.length; i += 8192) text += String.fromCharCode.apply(null, bytes.subarray(i, i + 8192));
  const tags = [];
  for (const [m, label] of AI_MARKERS) if (text.includes(m) && !tags.includes(label)) tags.push(label);
  if (tags.includes('IPTC tag: edited with generative AI') && !text.includes('/trainedAlgorithmicMedia') && !text.includes('>trainedAlgorithmicMedia')) {
    tags.splice(tags.indexOf('IPTC tag: made by a generative AI model'), 1);
  }
  const c2pa = C2PA_MARKERS.some((m) => text.includes(m));
  return { c2pa_present: c2pa, ai_tags: tags, credentials: c2pa ? readCredentials(text) : null };
}

// Reads what a C2PA manifest says. The phone can't check the cryptographic
// signature, so the result is marked unverified (verdict "High", not "Certain").
function readCredentials(text) {
  const start = Math.max(0, text.indexOf('c2pa'));
  const region = text.slice(start);
  if (!/c2pa\.(actions|claim|signature)/.test(region)) return null;
  let created = false, edited = false;
  for (let i = region.indexOf('c2pa.created'); i >= 0; i = region.indexOf('c2pa.created', i + 1)) {
    const win = region.slice(Math.max(0, i - 300), i + 400);
    if (/[/>"]trainedAlgorithmicMedia|\/algorithmicMedia/.test(win) && !/compositeWith|compositeSynthetic/.test(win)) created = true;
  }
  if (!created && /compositeWithTrainedAlgorithmicMedia|compositeSynthetic|[/>"]trainedAlgorithmicMedia/.test(region)) edited = true;
  const actions = [...new Set([...region.matchAll(ACTIONS)].map((m) => m[1]))].slice(0, 8);
  const maker = MAKERS.find((m) => region.includes(m)) || null;
  return {
    valid: false, verified: false, issuer: maker, generator: maker, tools: [],
    kind: created ? 'ai_generated' : edited ? 'ai_edited' : null, actions, problems: [],
  };
}

// Camera make/model, software and date from a JPEG's EXIF block.
export function readExif(bytes) {
  const out = { camera: null, software: null, taken: null };
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return out;
  let p = 2;
  while (p + 4 < bytes.length && bytes[p] === 0xff) {
    const marker = bytes[p + 1], len = (bytes[p + 2] << 8) | bytes[p + 3];
    if (marker === 0xe1 && String.fromCharCode(...bytes.subarray(p + 4, p + 8)) === 'Exif') {
      try { Object.assign(out, parseTiff(bytes, p + 10)); } catch { /* unreadable EXIF: leave empty */ }
      return out;
    }
    if (marker === 0xda) break;
    p += 2 + len;
  }
  return out;
}

function parseTiff(b, t) {
  const le = b[t] === 0x49;
  const u16 = (o) => (le ? b[t + o] | (b[t + o + 1] << 8) : (b[t + o] << 8) | b[t + o + 1]);
  const u32 = (o) => (le ? (b[t + o] | (b[t + o + 1] << 8) | (b[t + o + 2] << 16) | (b[t + o + 3] << 24)) >>> 0 : ((b[t + o] << 24) | (b[t + o + 1] << 16) | (b[t + o + 2] << 8) | b[t + o + 3]) >>> 0);
  const str = (o, n) => String.fromCharCode(...b.subarray(t + o, t + o + n)).replace(/\0+$/, '').trim();
  const read = (ifd) => {
    const tags = {}, n = u16(ifd);
    for (let i = 0; i < n; i++) {
      const e = ifd + 2 + i * 12, tag = u16(e), type = u16(e + 2), count = u32(e + 4);
      if (type === 2) tags[tag] = count <= 4 ? str(e + 8, count) : str(u32(e + 8), count);
      else if (type === 4 || type === 3) tags[tag] = type === 4 ? u32(e + 8) : u16(e + 8);
    }
    return tags;
  };
  const ifd0 = read(u32(4));
  const exif = ifd0[0x8769] ? read(ifd0[0x8769]) : {};
  const make = (ifd0[0x010f] || '').trim(), model = (ifd0[0x0110] || '').trim();
  return {
    camera: make || model ? (model && !model.includes(make) ? `${make} ${model}`.trim() : model || make) : null,
    software: ifd0[0x0131] ? String(ifd0[0x0131]).slice(0, 80) : null,
    taken: exif[0x9003] || null,
  };
}
