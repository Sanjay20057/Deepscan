// DeepScan app screen: chat thread, uploads, results, history, settings.
import { LABELS, CLASS_NAMES, LIMITS } from './config.js';
import { getSettings, saveSettings, applyTheme, applyTextSize, history, chatTitles } from './store.js';
import { initSetup, ensureModels, checkForUpdate, redownload } from './setup.js';
import * as api from './api.js';
import { Camera } from './camera.js';
import { downloadReport } from './report.js';
import { signalsFor } from './signals.js';

const $ = (s, r = document) => r.querySelector(s);
const thread = $('#thread');
const scroll = $('#scroll');
const fileInput = $('#file');
const photoInput = $('#filePhoto');
const videoInput = $('#fileVideo');
const LOGO = 'static/icons/logo.svg';
const ICON_TICK = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 8.5l3 3 7-7"/></svg>';

let current = null;        // latest scan in the open chat
let chatId = null;         // the open chat; null until the first scan of a new chat
const chatOf = (e) => e.chatId || e.id;   // scans saved before chats existed are a chat of one
let busy = false;
let healthInfo = null;

const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
const fmt2 = (p) => (p ?? 0).toFixed(2);
const mb = (b) => (b >= 1048576 ? `${(b / 1048576).toFixed(1)} MB` : `${Math.max(1, Math.round(b / 1024))} KB`);
const tstr = (s) => `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}`;

function toast(msg, ms = 3200) {
  const t = $('#toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove('show'), ms);
}

function scrollEnd() { requestAnimationFrame(() => { scroll.scrollTop = scroll.scrollHeight; }); }

function setTitle(title, sub = '') {
  $('#title').textContent = title;
  $('#subtitle').textContent = sub;
  document.title = title === 'New scan' ? 'DeepScan' : `${title} · DeepScan`;
}

// ── empty state ───────────────────────────────────────────────────────────
function showEmpty() {
  current = null;
  chatId = null;
  setTitle('New scan');
  thread.innerHTML = `
    <div class="empty">
      <img src="${LOGO}" alt="">
      <h1>Check a photo or video</h1>
      <p>Upload a photo or a video, drop it here, or use the camera. The check runs on this device, so your file is never uploaded. You'll get a verdict, each model's score and a report.</p>
      <div class="acts">
        <button class="btn btn-primary" type="button" data-act="photo"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="4" width="18" height="16" rx="3"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/></svg>Upload a photo</button>
        <button class="btn btn-primary" type="button" data-act="video"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="5" width="13" height="14" rx="2"/><path d="M16 10l5-3v10l-5-3"/></svg>Upload a video</button>
        <button class="btn" type="button" data-act="camera"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><path d="M4 8h3l2-3h6l2 3h3v11H4z"/><circle cx="12" cy="13" r="3.5"/></svg>Use camera</button>
      </div>
      <div class="kinds">
        <span><i style="background:var(--real)"></i>Real</span>
        <span><i style="background:var(--fake)"></i>Face swap</span>
        <span><i style="background:var(--edit)"></i>AI-edited</span>
        <span><i style="background:var(--fake)"></i>AI-generated</span>
      </div>
    </div>`;
  thread.querySelector('[data-act=photo]').onclick = () => photoInput.click();
  thread.querySelector('[data-act=video]').onclick = () => videoInput.click();
  thread.querySelector('[data-act=camera]').onclick = openCamera;
  markHistory(null);
}

// ── scanning ──────────────────────────────────────────────────────────────
function kindOf(file) {
  const t = file.type || '';
  if (t.startsWith('image/')) return 'image';
  if (t.startsWith('video/')) return 'video';
  const ext = (file.name.split('.').pop() || '').toLowerCase();
  if (['jpg', 'jpeg', 'png', 'webp', 'heic', 'heif', 'bmp', 'gif', 'tif', 'tiff'].includes(ext)) return 'image';
  if (['mp4', 'mov', 'm4v', 'webm', 'mkv', 'avi', '3gp', 'flv', 'wmv'].includes(ext)) return 'video';
  return null;
}

const STEPS = {
  image: ['Finding faces in the photo', 'Running the scratch model', 'Running the fine-tuned model', 'Reading metadata and content credentials'],
  video: ['Sampling frames across the video', 'Finding a face in each frame', 'Running both models on every frame', 'Reading metadata and content credentials'],
};

// Original files scanned in this session (object URLs), for the full-size viewer and sharp PDFs.
const originals = new Map();

async function startScan(file, note = '') {
  if (busy) { toast('A scan is already running. Wait for it to finish.'); return; }
  if (!(await ensureModels())) return;          // first run: download the AI models
  const kind = kindOf(file);
  if (!kind) { toast("That file type isn't supported. Use a photo or a video."); return; }
  const limit = kind === 'image' ? LIMITS.imageMB : LIMITS.videoMB;
  if (file.size > limit * 1048576) {
    toast(`${kind === 'image' ? 'Photos' : 'Videos'} can be up to ${limit} MB. This one is ${mb(file.size)}.`, 5000);
    return;
  }
  busy = true;
  window.__deepscanBusy = true;
  closeDrawer();
  thread.querySelector('.empty')?.remove();
  if (!chatId) { thread.innerHTML = ''; setTitle(file.name || 'Camera capture', 'Scanning'); }
  else $('#subtitle').textContent = 'Scanning';

  const url = URL.createObjectURL(file);
  const media = kind === 'image' ? `<img src="${url}" alt="">` : `<video src="${url}#t=0.5" muted playsinline preload="metadata"></video>`;
  const user = document.createElement('div');
  user.className = 'u';
  user.innerHTML = `<div class="file">${media}<div><b>${esc(file.name || 'Camera capture')}</b><small class="num">${mb(file.size)}</small></div></div>
    ${note ? `<p>${esc(note)}</p>` : ''}<div class="prog"><b></b></div>`;
  thread.append(user);

  const bot = document.createElement('div');
  bot.className = 'b';
  const steps = [`Reading the ${kind}`, ...STEPS[kind]];
  bot.innerHTML = `<img class="av" src="${LOGO}" alt=""><div><div class="steps">${steps.map((s, i) => `<div data-i="${i}" class="wait"><span class="spin" style="visibility:hidden"></span>${s}</div>`).join('')}</div><button class="cancel" type="button">Cancel</button></div>`;
  thread.append(bot);
  scrollEnd();

  const stepEls = [...bot.querySelectorAll('.steps div')];
  const setStep = (n) => stepEls.forEach((el, i) => {
    el.classList.toggle('wait', i > n);
    const icon = el.firstElementChild;
    if (i < n) { if (!icon.matches('svg')) icon.outerHTML = ICON_TICK; }
    else if (i === n) { icon.style.visibility = 'visible'; }
  });
  setStep(0);
  const ctrl = new AbortController();
  bot.querySelector('.cancel').onclick = () => ctrl.abort();
  const progress = user.querySelector('.prog b');

  try {
    const result = await api.analyse(file, {
      kind,
      signal: ctrl.signal,
      onUpload: (f) => {          // progress of the scan on this device
        progress.style.width = pct(f);
        setStep(Math.min(steps.length - 1, f < 0.1 ? 0 : 1 + Math.floor(((f - 0.1) / 0.9) * (steps.length - 1))));
      },
    });
    setStep(steps.length);
    user.querySelector('.prog').remove();
    bot.querySelector('.cancel').remove();

    const newId = (crypto.randomUUID && crypto.randomUUID()) || String(Date.now());
    if (!chatId) chatId = newId;
    const entry = {
      id: newId,
      chatId,
      created: Date.now(),
      filename: file.name || (kind === 'image' ? 'Camera capture.jpg' : 'Camera clip'),
      kind,
      note,
      result,
      settings: { mode: getSettings().mode, threshold: getSettings().threshold },
      explanation: null,
    };
    if (kind === 'image') originals.set(entry.id, url);
    user.querySelector('.file').dataset.id = entry.id;
    current = entry;
    await history.add(entry);
    renderHistory();
    const card = renderResult(entry, true);
    setTitle(chatTitles.get(chatId) || (await firstName(chatId)) || entry.filename, `${modeName(result.mode)} mode, ${result.seconds}s`);
    markHistory(chatId);
    if (getSettings().explain) loadExplanation(entry, card);
    if (note && !note.startsWith('Scanned from another screen')) askQuestion(note, { echo: false });   // answer the message typed with the photo
  } catch (e) {
    bot.querySelector('.steps').insertAdjacentHTML('afterend', `<p class="txt err">${esc(e.message || e)}</p>`);
    bot.querySelector('.cancel')?.remove();
    $('#subtitle').textContent = 'Scan failed';
    scrollEnd();
  } finally {
    busy = false;
    window.__deepscanBusy = false;
    if (kind !== 'image' || !originals.has(current?.id)) setTimeout(() => URL.revokeObjectURL(url), 60000);
  }
}

const modeName = (m) => ({ ensemble: 'Ensemble', scratch: 'Scratch', finetuned: 'Fine-tuned' }[m] || m);

// ── result card ───────────────────────────────────────────────────────────
function pickFrames(tl, n = 13) {
  if (tl.length <= n) return tl;
  return Array.from({ length: n }, (_, i) => tl[Math.round(i * (tl.length - 1) / (n - 1))]);
}

function timelineSvg(tl, threshold) {
  const W = 600, H = 64;
  const pts = tl.map((t, i) => [tl.length === 1 ? W / 2 : (i / (tl.length - 1)) * W, H - 4 - t.fake_probability * (H - 8)]);
  const line = pts.map((p, i) => `${i ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(' ');
  const ty = H - 4 - threshold * (H - 8);
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" aria-label="Fake probability per frame">
    <line x1="0" y1="${ty}" x2="${W}" y2="${ty}" stroke="var(--ink-3)" stroke-dasharray="4 5" stroke-width="1"/>
    <path d="${line} L${W} ${H} L0 ${H}Z" fill="var(--fake)" opacity=".10"/>
    <path d="${line}" fill="none" stroke="var(--fake)" stroke-width="2.4" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>`;
}

function renderResult(entry, animate = false) {
  const r = entry.result;
  const v = r.verdict;
  const L = LABELS[v.label] || LABELS.fake;
  const models = r.models || {};
  const roleCell = (role, name) => models[role]
    ? `<div><small>${name}</small><span class="num">${fmt2(models[role].fake_probability)}</span></div>`
    : `<div><small>${name}</small><span class="num dim">off</span></div>`;
  const third = r.classes
    ? `<div><small>Face-swap check</small><span class="num">${fmt2(r.classes.face_swap)}</span></div>`
    : `<div><small>Faces found</small><span class="num">${r.media_type === 'video' ? `${r.frames.with_face}/${r.frames.analysed}` : (r.face ? r.face.count : 0)}</span></div>`;
  const legacy = Object.values(models).some((m) => String(m.version).includes('legacy'));

  let tl = '';
  if (r.media_type === 'video' && r.timeline?.length) {
    const fr = pickFrames(r.timeline);
    tl = `<div class="sec tl"><h4>Frame timeline <span>${r.frames.analysed} frames checked. Red outline means above 0.80.</span></h4>
      <div class="frames">${fr.map((t) => `<img src="data:image/jpeg;base64,${t.thumb_b64}" class="${t.fake_probability >= 0.8 ? 'hot' : ''}" alt="Frame at ${tstr(t.timestamp_sec)}, ${pct(t.fake_probability)}" title="${tstr(t.timestamp_sec)}  ${pct(t.fake_probability)}">`).join('')}</div>
      ${timelineSvg(r.timeline, v.threshold)}
      <div class="ts num"><span>0:00</span><span>${tstr(r.file.duration_sec || r.timeline.at(-1).timestamp_sec)}</span></div></div>`;
  }

  let bars = '';
  if (r.classes) {
    const col = { real: 'var(--real)', face_swap: 'var(--fake)', ai_edited: 'var(--edit)', ai_generated: 'var(--fake)' };
    bars = `<div class="sec"><h4>Breakdown</h4><div class="classbars">${Object.entries(r.classes).map(([k, p]) =>
      `<span>${CLASS_NAMES[k]}</span><div class="bar"><b style="width:${pct(p)};background:${col[k]}"></b></div><span class="num">${pct(p)}</span>`).join('')}</div></div>`;
  }

  const card = document.createElement('div');
  card.className = 'b';
  card.innerHTML = `<img class="av" src="${LOGO}" alt="" style="visibility:hidden">
  <div class="card" ${animate ? '' : 'style="animation:none"'}>
    <div class="c-head">
      <div class="verdict" style="color:${L.color}">${L.title}</div><div class="big num">${pct(v.fake_probability)}</div>
      <div class="c-sub">${v.basis ? esc(v.basis) : L.line}</div>
      <div class="meter"><b style="width:${pct(v.fake_probability)}"></b><i style="left:${pct(v.threshold)}"></i></div>
      <div class="chips"><span>Confidence <b>${v.confidence}</b></span>${v.basis ? `<span>Models alone <b class="num">${pct(v.model_fake_probability)}</b></span>` : ''}<span>Fake probability, decision line <b class="num">${fmt2(v.threshold)}</b></span>${r.frames ? `<span>Frames flagged <b class="num">${r.frames.flagged_above_0_8} of ${r.frames.analysed}</b></span>` : ''}</div>
    </div>
    <div class="models">${roleCell('scratch', 'Scratch model')}${roleCell('finetuned', 'Fine-tuned model')}${third}</div>
    ${bars}${tl}
    <div class="sec"><h4>What the checks found</h4><div class="signals">${signalsFor(r).map((s) =>
      `<div class="sig"><b>${s.name} <span class="num ${s.cls}">${esc(s.val)}</span></b><small>${esc(s.note)}</small></div>`).join('')}</div>
      ${legacy ? '<p style="font-size:12.5px;color:var(--ink-3);margin-top:12px">Running the original v1 models. Results improve once the new models from the training notebook are installed.</p>' : ''}</div>
    <div class="sec ai" ${getSettings().explain || entry.explanation ? '' : 'hidden'}><h4>Explanation</h4><div class="ai-body"></div></div>
    <div class="actions">
      <button class="btn btn-primary" type="button" data-act="pdf"><svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="2"><path d="M8 2v8m-3-3l3 3 3-3M3 13h10"/></svg>Download report</button>
      <a class="btn" href="https://synthid.com" target="_blank" rel="noopener">Check on SynthID</a>
      <a class="btn" href="https://lens.google.com/" target="_blank" rel="noopener">Google Lens</a>
      <a class="btn" href="https://tineye.com/" target="_blank" rel="noopener">TinEye</a>
    </div>
  </div>`;
  thread.append(card);
  card.querySelector('[data-act=pdf]').onclick = (ev) => morph(ev.currentTarget, async () => {
    try { await downloadReport(entry, originals.get(entry.id)); } catch (e) { console.error(e); toast("The PDF couldn't be made. Try again."); }
  });
  if (entry.explanation) fillExplanation(card, entry.explanation);
  scrollEnd();
  return card;
}

function fillExplanation(scope, ex) {
  const box = scope.querySelector('.ai-body');
  if (!box) return;
  box.closest('.ai').hidden = false;
  box.innerHTML = `<p>${esc(ex.summary)}</p>
    ${ex.evidence?.length ? `<h5>Evidence</h5><ul>${ex.evidence.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}
    ${ex.meaning ? `<h5>What this means</h5><p>${esc(ex.meaning)}</p>` : ''}
    <div class="by"><img src="${LOGO}" width="14" height="14" alt="">Written by Groq (${esc(ex.model || 'LLM')}) from the scores above. It can't change them.</div>`;
}

async function loadExplanation(entry, card) {
  const box = card?.querySelector('.ai-body');
  if (!box) return;
  if (healthInfo && !healthInfo.groq_configured) {
    box.closest('.ai').hidden = true;      // the server has no explanation service; just leave it out
    return;
  }
  box.innerHTML = '<div class="skel" style="width:92%"></div><div class="skel" style="width:80%"></div><div class="skel" style="width:60%"></div>';
  try {
    const ex = await api.explain(entry.result);
    entry.explanation = ex;
    await history.add(entry);
    if (card.isConnected) fillExplanation(card, ex);
  } catch (e) {
    if (!card.isConnected) return;
    box.innerHTML = `<p class="err">${esc(e.message)}</p>`;
  }
}

// ── follow-up questions ───────────────────────────────────────────────────
async function askQuestion(q, { echo = true } = {}) {
  thread.querySelector('.empty')?.remove();
  if (echo) {
    const u = document.createElement('div');
    u.className = 'u';
    u.innerHTML = `<p>${esc(q)}</p>`;
    thread.append(u);
  }
  const b = document.createElement('div');
  b.className = 'b';
  b.innerHTML = `<img class="av" src="${LOGO}" alt=""><div class="txt"><span class="spin" style="display:inline-block;vertical-align:-3px"></span></div>`;
  thread.append(b);
  scrollEnd();
  try {
    const a = await api.ask(current ? current.result : null, q);
    b.querySelector('.txt').textContent = a;
  } catch (e) {
    b.querySelector('.txt').classList.add('err');
    b.querySelector('.txt').textContent = e.message;
  }
  scrollEnd();
}

// ── history ───────────────────────────────────────────────────────────────
function dayLabel(ts) {
  const d = new Date(ts), now = new Date();
  const days = Math.floor((new Date(now.toDateString()) - new Date(d.toDateString())) / 86400000);
  return days === 0 ? 'Today' : days === 1 ? 'Yesterday' : days < 7 ? 'This week' : d.toLocaleDateString(undefined, { month: 'long', year: 'numeric' });
}

async function firstName(id) {
  const items = (await history.list()).filter((x) => chatOf(x) === id);
  return items.length ? items[items.length - 1].filename : '';
}

async function chats() {
  const groups = new Map();
  for (const it of await history.list()) {            // newest first
    const id = chatOf(it);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(it);
  }
  return [...groups.entries()].map(([id, items]) => ({
    id, items,                                           // items: newest first
    latest: items[0],
    title: chatTitles.get(id) || items[items.length - 1].title || items[items.length - 1].filename,
  }));
}

let selecting = false;
const selected = new Set();

async function renderHistory() {
  const list = await chats();
  const box = $('#hist');
  $('#histTools').hidden = !list.length || selecting;
  if (!list.length) { exitSelect(); box.innerHTML = '<div class="hist-empty">Your scans will appear here. They are saved only on this device.</div>'; return; }
  let html = '', last = '';
  for (const c of list) {
    const lab = dayLabel(c.latest.created);
    if (lab !== last) { html += `<div class="hist-h">${lab}</div>`; last = lab; }
    const L = LABELS[c.latest.result.verdict.label] || LABELS.fake;
    const thumb = c.latest.result.preview_b64 ? `<img src="data:image/jpeg;base64,${c.latest.result.preview_b64}" alt="">` : '<span class="ph"></span>';
    const sub = c.items.length > 1 ? `${c.items.length} scans, last: ${L.title}` : `${c.latest.kind === 'video' ? 'Video' : 'Photo'}, ${L.title}`;
    const check = selecting ? `<input type="checkbox" class="h-check" data-id="${c.id}" ${selected.has(c.id) ? 'checked' : ''} aria-label="Select ${esc(c.title)}">` : '';
    html += `<div class="h-row ${selecting ? 'selecting' : ''}">${check}<button class="h-item" type="button" data-id="${c.id}">${thumb}<span><b>${esc(c.title)}</b><small>${sub}</small></span><i class="pill" style="background:${L.color}"></i></button>
      ${selecting ? '' : `<button class="h-more" type="button" aria-label="Rename or delete" data-id="${c.id}"><svg viewBox="0 0 16 16" fill="currentColor"><circle cx="3" cy="8" r="1.4"/><circle cx="8" cy="8" r="1.4"/><circle cx="13" cy="8" r="1.4"/></svg></button>`}</div>`;
  }
  box.innerHTML = html;
  box.querySelectorAll('.h-item').forEach((el) => {
    el.onclick = () => {
      if (selecting) { toggleSel(el.dataset.id); return; }
      openChat(el.dataset.id);
    };
  });
  box.querySelectorAll('.h-check').forEach((el) => { el.onchange = () => toggleSel(el.dataset.id, el.checked); });
  box.querySelectorAll('.h-more').forEach((el) => { el.onclick = (e) => { e.stopPropagation(); historyMenu(el); }; });
  if (chatId) markHistory(chatId);
  updateSelBar(list.length);
}

// ── select several chats and delete them ──────────────────────────────────
function toggleSel(id, on = !selected.has(id)) {
  on ? selected.add(id) : selected.delete(id);
  const cb = $(`#hist .h-check[data-id="${CSS.escape(id)}"]`);
  if (cb) cb.checked = on;
  updateSelBar();
}
async function updateSelBar(total) {
  if (!selecting) return;
  total = total ?? (await chats()).length;
  $('#selDelete').disabled = !selected.size;
  $('#selDelete').textContent = selected.size ? `Delete ${selected.size}` : 'Delete';
  $('#selAll').checked = selected.size > 0 && selected.size === total;
  $('#selAll').indeterminate = selected.size > 0 && selected.size < total;
}
function enterSelect() { selecting = true; selected.clear(); $('#selBar').hidden = false; renderHistory(); }
function exitSelect() { selecting = false; selected.clear(); $('#selBar').hidden = true; $('#histTools').hidden = false; }
$('#selectMode').onclick = enterSelect;
$('#selCancel').onclick = () => { exitSelect(); renderHistory(); };
$('#selAll').onchange = async (e) => {
  selected.clear();
  if (e.target.checked) (await chats()).forEach((c) => selected.add(c.id));
  renderHistory();
};
$('#selDelete').onclick = async () => {
  if (!selected.size) return;
  const n = selected.size;
  if (!confirm(`Delete ${n} chat${n > 1 ? 's' : ''} and all their scans? This can't be undone.`)) return;
  const ids = [];
  for (const c of await chats()) if (selected.has(c.id)) { ids.push(...c.items.map((x) => x.id)); chatTitles.set(c.id, null); }
  await history.removeMany(ids);
  if (chatId && selected.has(chatId)) showEmpty();
  exitSelect();
  renderHistory();
  toast(`${n} chat${n > 1 ? 's' : ''} deleted`);
};

function historyMenu(btn) {
  document.querySelectorAll('.h-menu').forEach((m) => { m.parentElement.classList.remove('open'); m.remove(); });
  const row = btn.parentElement;
  row.classList.add('open');
  const m = document.createElement('div');
  m.className = 'h-menu';
  m.innerHTML = '<button type="button" data-a="rename">Rename</button><button type="button" class="del" data-a="delete">Delete</button>';
  row.append(m);
  const close = () => { m.remove(); row.classList.remove('open'); removeEventListener('click', close); };
  setTimeout(() => addEventListener('click', close), 0);
  m.onclick = async (e) => {
    e.stopPropagation();
    const act = e.target.dataset.a;
    close();
    const c = (await chats()).find((x) => x.id === btn.dataset.id);
    if (!c) return;
    if (act === 'rename') {
      const name = prompt('New name for this chat', c.title);
      if (name && name.trim()) {
        chatTitles.set(c.id, name.trim().slice(0, 80));
        if (chatId === c.id) setTitle(name.trim().slice(0, 80), $('#subtitle').textContent);
        renderHistory();
      }
    } else if (act === 'delete') {
      if (!confirm(`Delete "${c.title}"${c.items.length > 1 ? ` and its ${c.items.length} scans` : ''}?`)) return;
      await history.removeMany(c.items.map((x) => x.id));
      chatTitles.set(c.id, null);
      if (chatId === c.id) showEmpty();
      renderHistory();
      toast('Chat deleted');
    }
  };
}

function markHistory(id) { document.querySelectorAll('.h-item').forEach((el) => el.classList.toggle('on', el.dataset.id === id)); }

async function openChat(id) {
  if (busy) return;
  const c = (await chats()).find((x) => x.id === id);
  if (!c) return;
  chatId = id;
  closeDrawer();
  thread.innerHTML = '';
  for (const entry of [...c.items].reverse()) {         // oldest first, like a chat
    const u = document.createElement('div');
    u.className = 'u';
    u.innerHTML = `<div class="file" data-id="${entry.id}">${entry.result.preview_b64 ? `<img src="data:image/jpeg;base64,${entry.result.preview_b64}" alt="">` : ''}<div><b>${esc(entry.filename)}</b><small class="num">${mb(entry.result.file.size_bytes)}, ${new Date(entry.created).toLocaleString()}</small></div></div>${entry.note ? `<p>${esc(entry.note)}</p>` : ''}`;
    thread.append(u);
    current = entry;
    renderResult(entry);
  }
  setTitle(c.title, `${c.items.length} scan${c.items.length > 1 ? 's' : ''}`);
  markHistory(id);
  scroll.scrollTop = c.items.length > 1 ? scroll.scrollHeight : 0;
}

// ── drawer (phone) ────────────────────────────────────────────────────────
const closeDrawer = () => document.body.classList.remove('drawer');
$('#menu').onclick = () => document.body.classList.add('drawer');
$('#scrim').onclick = closeDrawer;
$('#newScan').onclick = () => { if (!busy) { showEmpty(); closeDrawer(); } };

// ── server status ─────────────────────────────────────────────────────────
async function checkServer() {
  const st = $('#status');
  try {
    healthInfo = await api.health();
    const ok = healthInfo.status === 'ok';
    st.className = `status ${ok ? 'ok' : 'warn'}`;
    st.lastElementChild.textContent = ok ? `Models v${healthInfo.version}` : 'Set up needed';
    const roles = new Set(healthInfo.models.map((m) => m.role));
    document.querySelectorAll('.seg[data-key=mode] button').forEach((b) => { b.disabled = ok && b.dataset.v !== 'ensemble' && !roles.has(b.dataset.v); });
    $('#serverModels').textContent = ok
      ? healthInfo.models.map((m) => `${m.role} v${m.version}${m.test_metrics?.acc_real_vs_fake ? ` (${(m.test_metrics.acc_real_vs_fake * 100).toFixed(1)}% on test set)` : ''}`).join(', ') + '. Scans run on this device; nothing is uploaded.'
      : 'Not downloaded yet';
    $('#serverStatus').innerHTML = `<i class="pill" style="display:inline-block;margin-right:6px;background:${ok ? 'var(--real)' : 'var(--edit)'}"></i>${ok ? 'Ready' : 'Not set up'}`;
    LIMITS.imageMB = healthInfo.limits?.image_mb || LIMITS.imageMB;
    LIMITS.videoMB = healthInfo.limits?.video_mb || LIMITS.videoMB;
    $('#hint').textContent = `Checked on this device, never uploaded. Results are a probability, not legal proof.`;
  } catch (e) {
    healthInfo = null;
    st.className = 'status bad';
    st.lastElementChild.textContent = 'Models missing';
    $('#serverModels').textContent = e.message || 'Could not read the models';
    $('#serverStatus').textContent = 'Error';
  }
}

// ── settings ──────────────────────────────────────────────────────────────
const dlg = $('#settings');
async function openSettings() {
  const s = getSettings();
  dlg.querySelectorAll('.seg').forEach((seg) => seg.querySelectorAll('button').forEach((b) => b.classList.toggle('on', b.dataset.v === String(s[seg.dataset.key]))));
  $('#threshold').value = s.threshold; $('#thVal').textContent = Number(s.threshold).toFixed(2);
  $('#frames').value = String(s.frames);
  $('#explain').checked = s.explain;
  $('#language').value = s.language;
  $('#keepDays').value = String(s.keepDays);
  const n = await history.count();
  $('#histCount').textContent = `${n} scan${n === 1 ? '' : 's'}`;
  closeDrawer();
  dlg.showModal();
  checkServer();
}
$('#openSettings').onclick = openSettings;
$('#openSettings2').onclick = openSettings;
$('#closeSettings').onclick = () => dlg.close();
dlg.addEventListener('click', (e) => { if (e.target === dlg) dlg.close(); });
dlg.querySelectorAll('.seg').forEach((seg) => seg.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b || b.disabled) return;
  seg.querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b));
  saveSettings({ [seg.dataset.key]: b.dataset.v });
  if (seg.dataset.key === 'theme') applyTheme(b.dataset.v);
  if (seg.dataset.key === 'textSize') applyTextSize(b.dataset.v);
}));
$('#threshold').oninput = (e) => { $('#thVal').textContent = Number(e.target.value).toFixed(2); saveSettings({ threshold: Number(e.target.value) }); };
$('#frames').onchange = (e) => saveSettings({ frames: Number(e.target.value) });
$('#explain').onchange = (e) => saveSettings({ explain: e.target.checked });
$('#language').onchange = (e) => saveSettings({ language: e.target.value });
$('#keepDays').onchange = async (e) => { saveSettings({ keepDays: Number(e.target.value) }); await history.prune(); renderHistory(); };
$('#checkUpdate').onclick = () => { dlg.close(); checkForUpdate(); };
$('#redownload').onclick = async () => {
  if (busy) { toast('Wait for the scan to finish first.'); return; }
  if (!confirm('Delete the AI models from this device and download them again?')) return;
  dlg.close();
  await redownload();
};
$('#clearHist').onclick = async () => {
  if (!confirm('Delete every saved scan on this device?')) return;
  await history.clear();
  $('#histCount').textContent = '0 scans';
  renderHistory();
  showEmpty();
  toast('History cleared');
};
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => { if (getSettings().theme === 'system') applyTheme('system'); });

// ── camera ────────────────────────────────────────────────────────────────
const camera = new Camera({
  onCapture: (file, note) => startScan(file, note),
  onGallery: () => fileInput.click(),
  toast,
});
function openCamera() { closeDrawer(); camera.open(); }
$('#camBtn').onclick = openCamera;

// ── composer, file picker, drag and drop, paste ───────────────────────────
const menu = $('#attachMenu');
$('#attach').onclick = (e) => { e.stopPropagation(); menu.hidden = !menu.hidden; };
addEventListener('click', (e) => { if (!menu.hidden && !menu.contains(e.target)) menu.hidden = true; });
menu.addEventListener('click', (e) => {
  const b = e.target.closest('button');
  if (!b) return;
  menu.hidden = true;
  if (b.dataset.pick === 'photo') photoInput.click();
  else if (b.dataset.pick === 'video') videoInput.click();
  else openCamera();
});
// A picked file waits above the message box, so a message can be typed with it.
let pending = null, pendingUrl = null;
function setPending(f) {
  if (!kindOf(f)) { toast("That file type isn't supported. Use a photo or a video."); return; }
  clearPending();
  pending = f;
  pendingUrl = URL.createObjectURL(f);
  const k = kindOf(f);
  $('#pendingPv').innerHTML = k === 'image' ? `<img src="${pendingUrl}" alt="">`
    : '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"><rect x="2" y="6" width="14" height="12" rx="2"/><path d="m16 10 6-3v10l-6-3z"/></svg>';
  $('#pendingName').textContent = f.name || (k === 'image' ? 'Photo' : 'Video');
  $('#pendingSize').textContent = mb(f.size);
  $('#pending').hidden = false;
  $('#ask').placeholder = 'Add a message (optional)';
  if (!matchMedia('(pointer: coarse)').matches) $('#ask').focus();
}
function clearPending() {
  if (pendingUrl) URL.revokeObjectURL(pendingUrl);
  pending = null; pendingUrl = null;
  $('#pending').hidden = true;
  $('#pendingPv').innerHTML = '';
  $('#ask').placeholder = 'Ask anything, or add a photo or video';
}
$('#pendingX').onclick = clearPending;
for (const input of [fileInput, photoInput, videoInput]) {
  input.onchange = () => {
    const f = input.files[0];
    input.value = '';
    camera.close();
    if (f) setPending(f);
  };
}
$('#composer').onsubmit = (e) => {
  e.preventDefault();
  const q = $('#ask').value.trim();
  if (pending) {
    if (busy) { toast('A scan is already running. Wait for it to finish.'); return; }
    const f = pending;
    clearPending();
    $('#ask').value = '';
    startScan(f, q);
    return;
  }
  if (!q) { menu.hidden = false; return; }
  $('#ask').value = '';
  askQuestion(q);
};
let dragDepth = 0;
addEventListener('dragenter', (e) => { if (e.dataTransfer?.types?.includes('Files')) { dragDepth++; document.body.classList.add('dragging'); } });
addEventListener('dragleave', () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) document.body.classList.remove('dragging'); });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => {
  e.preventDefault();
  dragDepth = 0;
  document.body.classList.remove('dragging');
  const f = e.dataTransfer?.files?.[0];
  if (f) setPending(f);
});
addEventListener('paste', (e) => {
  const f = [...(e.clipboardData?.files || [])][0];
  if (f) setPending(f);
});

// ── start ─────────────────────────────────────────────────────────────────
(async function init() {
  applyTheme();
  applyTextSize();
  const removed = await history.prune();
  if (removed) toast(`Removed ${removed} old scan${removed === 1 ? '' : 's'} from history`);
  await renderHistory();
  showEmpty();
  await initSetup({ toast, onReady: () => { showEmpty(); checkServer(); } });
  checkServer();
  setInterval(checkServer, 5 * 60000);
  if (location.hash === '#camera') { window.history.replaceState(null, '', 'app.html'); openCamera(); }
})();

// ── full-size viewer: click any picture in the chat ──────────────────────
const viewer = document.createElement('div');
viewer.className = 'viewer';
viewer.hidden = true;
viewer.innerHTML = '<button type="button" class="v-close" aria-label="Close"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M6 6l12 12M18 6L6 18"/></svg></button><img alt=""><p></p>';
document.body.append(viewer);
function openViewer(src, caption, fallback) {
  const im = viewer.querySelector('img');
  im.onerror = () => { if (fallback && im.src !== fallback) im.src = fallback; };
  im.src = src;
  viewer.querySelector('p').textContent = caption || '';
  viewer.hidden = false;
  document.body.classList.add('viewing');
}
function closeViewer() { viewer.hidden = true; viewer.querySelector('img').removeAttribute('src'); document.body.classList.remove('viewing'); }
viewer.addEventListener('click', (e) => { if (e.target !== viewer.querySelector('img')) closeViewer(); });
addEventListener('keydown', (e) => { if (e.key === 'Escape' && !viewer.hidden) closeViewer(); });
thread.addEventListener('click', (e) => {
  const img = e.target.closest('.file img, .frames img');
  if (!img) return;
  const id = img.closest('.file')?.dataset.id;
  const big = id && originals.get(id);
  openViewer(big || img.src, img.closest('.file')?.querySelector('b')?.textContent || img.title || img.alt, img.src);
});

// ── tap effects: ripple on every button, scan line, loader morph, pixel burst ──
const calm = matchMedia('(prefers-reduced-motion: reduce)');
document.addEventListener('pointerdown', (e) => {
  const el = e.target.closest('button, .btn, .h-item, .pop button');
  if (!el || el.disabled || calm.matches) return;
  if (getComputedStyle(el).position === 'static') el.style.position = 'relative';
  el.classList.add('fx-host');
  const r = el.getBoundingClientRect(), s = Math.max(r.width, r.height) * 2.2;
  const rip = document.createElement('span');
  rip.className = 'fx-rip';
  rip.style.cssText = `width:${s}px;height:${s}px;left:${e.clientX - r.left - s / 2}px;top:${e.clientY - r.top - s / 2}px`;
  el.appendChild(rip);
  setTimeout(() => rip.remove(), 600);
}, { passive: true });

export function scanFx(el) {
  if (!el || calm.matches) return;
  if (getComputedStyle(el).position === 'static') el.style.position = 'relative';
  el.classList.add('fx-host');
  el.classList.remove('fx-scan'); void el.offsetWidth; el.classList.add('fx-scan');
  setTimeout(() => el.classList.remove('fx-scan'), 750);
}
// Buttons that start a scan get the scanner beam.
document.addEventListener('click', (e) => {
  const el = e.target.closest('[data-act=photo], [data-act=video], #composer .send');
  if (el && (el.matches('[data-act]') || pending)) scanFx(el);
});

// Turns a button into a spinner while work runs, then shows a tick.
async function morph(el, work) {
  const w = el.getBoundingClientRect();
  el.style.setProperty('--fx-h', `${w.height}px`);
  el.style.width = `${w.width}px`;
  if (getComputedStyle(el).position === 'static') el.style.position = 'relative';
  el.classList.add('fx-morph', 'fx-host');
  void el.offsetWidth;
  el.classList.add('fx-load');
  el.disabled = true;
  try { await work(); el.classList.add('fx-ok'); await new Promise((r) => setTimeout(r, 700)); }
  finally {
    el.classList.remove('fx-load', 'fx-ok');
    setTimeout(() => { el.style.width = ''; el.classList.remove('fx-morph'); el.disabled = false; }, 350);
  }
}
window.__deepscanMorph = morph;
