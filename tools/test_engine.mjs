// Runs the browser engine in Node on a folder of PNGs and prints JSON results.
// usage: node tools/test_engine.mjs <models_dir_with_models.json> <images_dir> <out.json>
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { Engine } from '../frontend/static/js/engine/pipeline.js';
import { checkWatermarks } from '../frontend/static/js/engine/core.js';
const require = createRequire(process.env.NODE_MODULES_HOME ? path.join(process.env.NODE_MODULES_HOME, 'x.js') : import.meta.url);
const ort = process.env.ORT === 'web' ? (await import('/tmp/ortweb.mjs')).default : require('onnxruntime-node');
const sharp = require('sharp');

const [dir, imgDir, outFile] = process.argv.slice(2);
const manifest = JSON.parse(fs.readFileSync(path.join(dir, 'models.json'), 'utf8'));
const sessions = {};
for (const f of manifest.files) sessions[f.id] = await ort.InferenceSession.create(path.join(dir, f.file));
const engine = new Engine(ort, sessions, manifest);
const out = {};
for (const name of fs.readdirSync(imgDir).filter((n) => n.endsWith('.png')).sort()) {
  const buf = fs.readFileSync(path.join(imgDir, name));
  const { data, info } = await sharp(buf).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const rgba = new Uint8Array(data.buffer, data.byteOffset, data.length);
  const t = Date.now();
  const r = await engine.analyseImage({ rgba, w: info.width, h: info.height, bytes: new Uint8Array(buf), info: { name, size: buf.length, format: 'PNG' }, settings: { mode: 'ensemble', threshold: 0.5 } });
  out[name] = { classes: r.classes, models: Object.fromEntries(Object.entries(r.models).map(([k, v]) => [k, v.fake_probability])), face: r.face, verdict: r.verdict.label, ms: Date.now() - t };
}
fs.writeFileSync(outFile, JSON.stringify(out, null, 1));
console.log('done', Object.keys(out).length);
