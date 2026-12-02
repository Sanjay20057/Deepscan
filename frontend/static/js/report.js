// Builds the PDF report: a dark cover page, a scan summary page and a details
// page (more pages are added automatically if the text doesn't fit).
import { LABELS, CLASS_NAMES } from './config.js';
import { getSettings, history } from './store.js';
import * as api from './api.js';
import { signalsFor } from './signals.js';

const LOGO = 'static/icons/icon-192.png'; // PNG: html2canvas draws SVG images unreliably
const PAGE_H = 1123, BODY_LIMIT = 1123 - 56 - 70; // leave room for the footer
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
const f2 = (p) => (p ?? 0).toFixed(2);
const mb = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${Math.round(b / 1024)} KB`);
const tstr = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;
const R = { real: '#1E8A4C', fake: '#D42F3A', edit: '#B86E00' };
const COVER = { real: '#7EE0A1', face_swap: '#FF5A64', ai_edited: '#FFB547', ai_generated: '#FF5A64', fake: '#FF5A64' };

function shortDate(ts) {
  const d = new Date(ts);
  const m = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][d.getMonth()];
  return `${d.getDate()} ${m} ${d.getFullYear()}, ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
}

function reportId(entry) {
  const d = new Date(entry.created);
  const ymd = `${d.getFullYear()}${String(d.getMonth() + 1).padStart(2, '0')}${String(d.getDate()).padStart(2, '0')}`;
  return `DS-${ymd}-${entry.id.replace(/[^a-z0-9]/gi, '').slice(0, 4).toUpperCase()}`;
}

function loadImg(src) {
  return new Promise((res) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => res(null); i.src = src; });
}

// Draws the picture at exactly the size it appears on the page (x3 for print),
// keeping its shape. html2canvas then never has to stretch or crop it.
function fitImage(img, W, H) {
  const k = 3, c = document.createElement('canvas');
  c.width = Math.round(W * k); c.height = Math.round(H * k);
  const g = c.getContext('2d');
  g.imageSmoothingQuality = 'high';
  const iw = img.naturalWidth, ih = img.naturalHeight;
  const cover = Math.max(c.width / iw, c.height / ih), contain = Math.min(c.width / iw, c.height / ih);
  g.filter = 'blur(24px) brightness(.55)';
  g.drawImage(img, (c.width - iw * cover) / 2, (c.height - ih * cover) / 2, iw * cover, ih * cover);
  g.filter = 'none';
  const dw = iw * contain, dh = ih * contain, dx = (c.width - dw) / 2, dy = (c.height - dh) / 2;
  g.drawImage(img, dx, dy, dw, dh);
  return { src: c.toDataURL('image/jpeg', 0.92), x: dx / k, y: dy / k, w: dw / k, h: dh / k };
}

async function coverPage(entry, id, img) {
  const r = entry.result, v = r.verdict, col = COVER[v.label] || COVER.fake;
  const L = LABELS[v.label] || LABELS.fake;
  const aspect = img ? img.naturalWidth / img.naturalHeight : 0.65;
  const wide = aspect >= 1.15;
  // Wide pictures sit across the page; tall and square ones sit beside the result.
  const W = wide ? 674 : 300;
  const H = wide ? Math.min(Math.round(674 / aspect), 400) : Math.max(260, Math.min(Math.round(300 / aspect), 460));
  const fit = img ? fitImage(img, W, H) : null;
  let box = '';
  if (r.media_type === 'image' && r.face?.box && fit) {
    const [bx, by, bw, bh] = r.face.box;
    box = `<div class="cv-box" style="left:${fit.x + bx * fit.w}px;top:${fit.y + by * fit.h}px;width:${bw * fit.w}px;height:${bh * fit.h}px"><span>face 1</span></div>`;
  }
  const circ = 2 * Math.PI * 84;
  const scale = ['real', 'ai_edited', 'ai_generated'];
  const onKey = v.label === 'face_swap' || v.label === 'fake' ? 'ai_generated' : v.label;
  const what = r.media_type === 'video' ? 'one video' : 'one photo';
  return `<section class="rp cover ${wide ? 'wide' : ''}">
    <div class="cv-top"><img src="${LOGO}" alt=""><b>DeepScan</b><span class="num">${id}</span></div>
    <h1 class="cv-title">Deepfake<br>detection report</h1>
    <p class="cv-sub">An independent check of ${what} for face swaps, AI edits and fully generated content.</p>
    <div class="cv-stage ${wide ? 'wide' : ''}">
      <div class="cv-media" style="width:${W}px;height:${H}px">${fit ? `<img src="${fit.src}" width="${W}" height="${H}" alt="">` : ''}<div class="cv-wash"></div>${box}<div class="cv-line"></div></div>
      <div class="cv-result">
        <div class="cv-ringwrap" style="position:relative">
        <svg class="cv-ring" viewBox="0 0 200 200"><circle cx="100" cy="100" r="84" fill="none" stroke="#24262C" stroke-width="14"/>
          <circle cx="100" cy="100" r="84" fill="none" stroke="${col}" stroke-width="14" stroke-linecap="round" stroke-dasharray="${(v.fake_probability * circ).toFixed(1)} ${circ.toFixed(1)}" transform="rotate(-90 100 100)"/></svg>
        <div class="cv-ringnum"><span class="num">${pct(v.fake_probability)}</span><small>Fake probability</small></div>
        </div>
        <div class="cv-text">
        <div class="cv-verdict" style="color:${col}">${L.title}</div>
        <div class="cv-scale">${scale.map((k) => `<span class="${k === onKey ? 'on' : ''}" style="${k === onKey ? `background:${col}` : ''}">${{ real: 'Real', ai_edited: 'AI-edited', ai_generated: v.label === 'face_swap' ? 'Face swap' : v.label === 'fake' ? 'Likely fake' : 'AI-generated' }[k]}</span>`).join('')}</div>
        ${v.basis ? `<div class="cv-basis">${esc(v.basis)}</div>` : ''}
        </div>
      </div>
    </div>
    <div class="cv-meta">
      <div><small>File</small><b>${esc(entry.filename)}</b></div>
      <div><small>Scanned</small><b class="num">${shortDate(entry.created)}</b></div>
      <div><small>${r.media_type === 'video' ? 'Frames checked' : 'Faces found'}</small><b class="num">${r.media_type === 'video' ? r.frames.analysed : (r.face?.count || 0)}</b></div>
      <div><small>Model</small><b>${{ ensemble: 'Ensemble', scratch: 'Scratch', finetuned: 'Fine-tuned' }[r.mode] || r.mode}</b></div>
    </div>
    <div class="foot"><span>Probability from machine-learning models, not legal proof.</span><span class="pg"></span></div>
  </section>`;
}

function header(id, entry, withDate) {
  return `<div class="hd"><img src="${LOGO}" alt=""><b>DeepScan</b><div class="meta">Report <span class="num">${id}</span>${withDate ? `<br>Generated <span class="num">${shortDate(Date.now())}</span>` : ''}</div></div>`;
}

function summaryPage(entry, id, thumb) {
  const r = entry.result, v = r.verdict, L = LABELS[v.label] || LABELS.fake;
  const tint = v.label === 'real' ? '#EFF8F2' : v.label === 'ai_edited' ? '#FBF4E8' : '#FBF1F2';
  const ring = v.label === 'real' ? '#CFE9D8' : v.label === 'ai_edited' ? '#F1DDBA' : '#F2D2D5';
  const color = v.label === 'real' ? R.real : v.label === 'ai_edited' ? R.edit : R.fake;
  const barc = (p) => (p >= 0.5 ? R.fake : R.real);
  const rows = [];
  const m = r.models || {};
  if (m.scratch) rows.push(['Scratch CNN', 'Our own model, trained from zero on pixel and noise patterns', m.scratch.fake_probability]);
  if (m.finetuned) rows.push(['Fine-tuned model', 'Pretrained network adapted to deepfake and AI detection', m.finetuned.fake_probability]);
  if (r.classes) {
    rows.push(['Face-swap check', 'Blending seams and identity mismatch on the face crop', r.classes.face_swap]);
    rows.push(['AI-edit check', 'Upscaling, retouching and pasted regions on a real photo', r.classes.ai_edited]);
    rows.push(['AI-generation check', 'Pixel patterns left by image and video generators', r.classes.ai_generated]);
  }
  const combinedName = r.mode === 'ensemble' && Object.keys(m).length > 1 ? 'Ensemble result' : 'Final result';
  const table = `<table><tr><th>Check</th><th>What it looks for</th><th class="r">Score</th></tr>
    ${rows.map(([a, b, p]) => `<tr><td>${a}</td><td>${b}</td><td class="r num">${f2(p)}<span class="bar"><b style="width:${pct(p)};background:${barc(p)}"></b></span></td></tr>`).join('')}
    <tr><td><b>${combinedName}</b></td><td>${combinedName === 'Ensemble result' ? 'Weighted average of the two models' : 'Score used for the verdict'}</td><td class="r num"><b>${f2(v.fake_probability)}</b><span class="bar"><b style="width:${pct(v.fake_probability)};background:${barc(v.fake_probability)}"></b></span></td></tr></table>`;

  let timeline = '';
  if (r.media_type === 'video' && r.timeline?.length) {
    const tl = r.timeline;
    const n = Math.min(13, tl.length);
    const fr = Array.from({ length: n }, (_, i) => tl[Math.round(i * (tl.length - 1) / Math.max(1, n - 1))]);
    const W = 600, H = 70;
    const pts = tl.map((t, i) => [tl.length === 1 ? W / 2 : (i / (tl.length - 1)) * W, H - 4 - t.fake_probability * (H - 8)]);
    const line = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
    const ty = H - 4 - v.threshold * (H - 8);
    const dur = r.file.duration_sec || tl.at(-1).timestamp_sec;
    timeline = `<h2>Frame timeline <small>${r.frames.analysed} frames sampled across ${tstr(dur)}. Red outline means above 0.80.</small></h2>
      <div class="frames">${fr.map((t) => `<img src="data:image/jpeg;base64,${t.thumb_b64}" class="${t.fake_probability >= 0.8 ? 'hot' : ''}" alt="">`).join('')}</div>
      <svg class="chart" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><line x1="0" y1="${ty}" x2="${W}" y2="${ty}" stroke="#B9BAB4" stroke-dasharray="4 5"/>
      <path d="${line} L${W} ${H} L0 ${H}Z" fill="rgba(212,47,58,.08)"/><path d="${line}" fill="none" stroke="#D42F3A" stroke-width="2.2" stroke-linejoin="round"/></svg>
      <div class="ts num">${[0, 0.25, 0.5, 0.75, 1].map((k) => `<span>${tstr(dur * k)}</span>`).join('')}</div>`;
  }
  const extra = r.frames ? `<span>Frames flagged <b class="num">${r.frames.flagged_above_0_8} of ${r.frames.analysed}</b></span><span>Faces found <b class="num">${r.frames.with_face} of ${r.frames.analysed}</b></span>`
    : `<span>Faces found <b class="num">${r.face?.count || 0}</b></span>`;
  return `<section class="rp">
    ${header(id, entry, true)}
    <h1>Scan summary</h1>
    <div class="sub">${esc(entry.filename)}, scanned with the ${{ ensemble: 'ensemble (scratch + fine-tuned)', scratch: 'scratch', finetuned: 'fine-tuned' }[r.mode] || r.mode} model</div>
    <div class="verdict-box" style="background:${tint};box-shadow:inset 0 0 0 1px ${ring}">
      ${thumb ? `<img src="${thumb.src}" width="160" height="${thumb.H}" alt="">` : '<div></div>'}
      <div>
        <div class="v-top"><span class="v-label" style="color:${color}">${L.title}</span><span class="v-num num">${pct(v.fake_probability)}</span></div>
        <div class="v-line">${v.basis ? esc(v.basis) : L.line}</div>
        <div class="meter"><b style="width:${pct(v.fake_probability)}"></b><i style="left:${pct(v.threshold)}"></i></div>
        <div class="scale"><span>Real</span><span>Decision line ${f2(v.threshold)}</span><span>Fake</span></div>
        <div class="conf"><span>Confidence <b>${v.confidence}</b></span>${extra}</div>
      </div>
    </div>
    <h2>Model scores <small>0 means real, 1 means fake. Scores above ${f2(v.threshold)} are flagged.</small></h2>
    ${table}
    ${timeline}
    <div class="foot"><span>DeepScan report ${id}</span><span class="pg"></span></div>
  </section>`;
}

function detailSections(entry, ex) {
  const r = entry.result, f = r.file || {};
  const secs = [];
  if (ex) {
    secs.push(`<h2 style="margin-top:22px">Explanation <small>Written by Groq from the scan results</small></h2>
      <div class="groq"><h3>Summary</h3><p>${esc(ex.summary)}</p>
      ${ex.evidence?.length ? `<h3>Evidence</h3><ul>${ex.evidence.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}
      ${ex.meaning ? `<h3>What this means</h3><p>${esc(ex.meaning)}</p>` : ''}
      <div class="by"><img src="${LOGO}" width="14" height="14" alt="">Model: ${esc(ex.model || 'Groq')}. The explanation describes the scores; it does not change them.</div></div>`);
  } else {
    secs.push(`<h2 style="margin-top:22px">Explanation</h2><div class="note">No written explanation was added to this report.</div>`);
  }
  secs.push(`<h2>Supporting signals</h2><div class="cols">${signalsFor(r).map((s) =>
    `<div class="sig"><b>${s.name} <span class="${s.cls}">${esc(s.val)}</span></b><small>${esc(s.note)}</small></div>`).join('')}</div>`);
  const rows = [['File name', esc(entry.filename)], ['Size and format', `${mb(f.size_bytes)}, ${esc(f.format || '')}`]];
  if (r.media_type === 'video') rows.push(['Resolution and length', `${f.width} × ${f.height}, ${f.duration_sec ?? '?'} s, ${f.fps} fps`]);
  else rows.push(['Resolution', `${f.width} × ${f.height}`]);
  if (r.media_type === 'image') rows.push(['Camera metadata', esc(f.camera || 'None found')], ['Editing software', esc(f.software || 'None recorded')]);
  rows.push(['SHA-256', `<span class="num" style="font-size:10.5px">${f.sha256}</span>`]);
  rows.push(['Models used', Object.entries(r.models || {}).map(([k, m]) => `${k} v${m.version}`).join(', ')]);
  rows.push(['Decision line', `${f2(r.verdict.threshold)} (set in Settings)`]);
  secs.push(`<h2>File details</h2><div class="kv">${rows.map(([a, b]) => `<span>${a}</span><span>${b}</span>`).join('')}</div>`);
  secs.push(`<h2>Check it yourself</h2><p style="font-size:12px;color:var(--r-ink2);line-height:1.6">Upload the file to synthid.com to look for Google, OpenAI and partner watermarks.<br>Run a reverse image search with Google Lens or TinEye to find earlier copies online.<br>The SHA-256 above lets anyone confirm they are checking the exact same file.</p>`);
  secs.push(`<h2>Limits of this report</h2><div class="note">DeepScan gives a probability from machine-learning models, not legal proof. New generators can fool any detector, and heavy compression or filters can lower confidence. Use this report together with other evidence.</div>`);
  return secs;
}

function newDetailPage(id, entry) {
  const s = document.createElement('section');
  s.className = 'rp';
  s.innerHTML = `${header(id, entry, false)}<div class="body"></div><div class="foot"><span>DeepScan report ${id}</span><span class="pg"></span></div>`;
  return s;
}

export async function downloadReport(entry, originalSrc) {
  if (!window.html2canvas || !window.jspdf) throw new Error('PDF libraries not loaded');
  let ex = entry.explanation;
  if (!ex && getSettings().explain && (await api.health().catch(() => ({}))).groq_configured) {
    try { ex = await api.explain(entry.result); entry.explanation = ex; await history.add(entry); } catch {}
  }
  const id = reportId(entry);
  const root = document.getElementById('report-root');
  // Prefer the original file from this session; history scans use the stored 1600 px preview.
  const img = (originalSrc && await loadImg(originalSrc))
    || (entry.result.preview_b64 ? await loadImg(`data:image/jpeg;base64,${entry.result.preview_b64}`) : null);
  let thumb = null;
  if (img) {
    const H = Math.max(110, Math.min(Math.round(160 / (img.naturalWidth / img.naturalHeight)), 220));
    thumb = { ...fitImage(img, 160, H), H };
  }
  root.innerHTML = (await coverPage(entry, id, img)) + summaryPage(entry, id, thumb);

  // Details: fill pages section by section, starting a new page when one is full.
  let page = newDetailPage(id, entry);
  root.append(page);
  for (const html of detailSections(entry, ex)) {
    const body = page.querySelector('.body');
    const wrap = document.createElement('div');
    wrap.innerHTML = html;
    body.append(wrap);
    if (page.querySelector('.hd').offsetHeight + body.offsetHeight + 56 > BODY_LIMIT && body.children.length > 1) {
      wrap.remove();
      page = newDetailPage(id, entry);
      root.append(page);
      page.querySelector('.body').append(wrap);
    }
  }
  const pages = [...root.querySelectorAll('.rp')];
  pages.forEach((p, i) => { p.querySelector('.pg').textContent = `Page ${i + 1} of ${pages.length}`; });
  await document.fonts.ready;
  await Promise.all([...root.querySelectorAll('img')].map((i) => (i.complete ? null : new Promise((r) => { i.onload = i.onerror = r; }))));

  const { jsPDF } = window.jspdf;
  const pdf = new jsPDF({ unit: 'pt', format: 'a4', compress: true });
  const pw = pdf.internal.pageSize.getWidth(), ph = pdf.internal.pageSize.getHeight();
  for (let i = 0; i < pages.length; i++) {
    const canvas = await window.html2canvas(pages[i], { scale: 2, useCORS: true, backgroundColor: null, logging: false, width: 794, height: PAGE_H, windowWidth: 794 });
    if (i) pdf.addPage();
    pdf.addImage(canvas.toDataURL('image/jpeg', 0.9), 'JPEG', 0, 0, pw, ph, undefined, 'FAST');
  }
  pdf.setProperties({ title: `DeepScan report ${id}`, subject: entry.filename, creator: 'DeepScan' });
  pdf.save(`DeepScan-${id}.pdf`);
  root.innerHTML = '';
}
