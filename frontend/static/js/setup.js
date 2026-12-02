// First-run setup (download the AI models), and model updates later on.
import * as models from './engine/models.js';
import * as local from './engine/local.js';

const $ = (s, r = document) => r.querySelector(s);
const MB = (b) => `${(b / 1e6).toFixed(b >= 1e7 ? 0 : 1)} MB`;
const DEVICE = matchMedia('(pointer: coarse)').matches && innerWidth < 900 ? 'phone' : 'computer';
const LATER = 'deepscan.models.later';
const RUNNING = 'deepscan.models.downloading';

// Lighting order of the logo's 15 squares: [column, row, accent?]
const CELLS = [[0, 0], [0, 1], [0, 2], [0, 3], [0, 4], [0, 5, 1], [1, 0], [1, 2, 1], [1, 3], [1, 4], [1, 5], [2, 1], [2, 3], [2, 4, 1], [3, 2]];

let el, toast = () => {}, remoteManifest = null, ctrl = null, onReadyCb = () => {};

function buildLogo(box) {
  box.innerHTML = '<div class="half"></div>' + CELLS.map(([c, r, a]) =>
    `<i class="${a ? 'acc' : ''}" style="left:${((267 + 42 * c) / 512 * 100).toFixed(2)}%;top:${((112 + 42 * r) / 512 * 100).toFixed(2)}%"></i>`).join('');
}

function paintLogo(box, f) {
  box.style.setProperty('--p', `${(f * 100).toFixed(1)}%`);
  const lit = Math.round(f * CELLS.length);
  box.querySelectorAll('i').forEach((sq, i) => sq.classList.toggle('on', i < lit));
}

function show(state) {
  el.hidden = false;
  document.body.classList.add('setting-up');
  el.querySelectorAll('[data-state]').forEach((s) => { s.hidden = s.dataset.state !== state; });
}

// Little pause on a spinner before a long job starts, so the tap feels answered.
const morphThen = (btn, fn) => (window.__deepscanMorph
  ? window.__deepscanMorph(btn, () => new Promise((r) => setTimeout(r, 450))).then(fn)
  : fn());

// Logo pixels burst out of the "ready" badge.
function burst(box) {
  if (!box || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const r = box.getBoundingClientRect();
  for (let i = 0; i < 26; i++) {
    const b = document.createElement('span'), a = Math.random() * Math.PI * 2, d = 70 + Math.random() * 90;
    b.className = 'fx-bit';
    b.style.cssText = `left:${r.width / 2 - 4}px;top:${r.height / 2 - 4}px;background:${i % 4 ? 'var(--ink)' : 'var(--accent)'};--x:${Math.cos(a) * d}px;--y:${Math.sin(a) * d}px;--r:${Math.random() * 360}deg;animation-delay:${Math.random() * 120}ms`;
    box.appendChild(b);
    setTimeout(() => b.remove(), 1100);
  }
}

function hide() {
  el.hidden = true;
  document.body.classList.remove('setting-up');
}

function fileRows(files) {
  return files.map((f) => {
    const p = f.size ? f.done / f.size : 0;
    const st = p >= 1 ? 'done' : p > 0 ? 'active' : 'wait';
    const icon = st === 'done' ? '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5 9-10"/></svg>'
      : `<span class="ring ${st}"></span>`;
    return `<li class="${st}">${icon}<span class="n">${f.label}<small>${MB(f.size)}</small></span><b class="num">${st === 'done' ? 'Done' : st === 'active' ? `${Math.floor(p * 100)}%` : 'Waiting'}</b></li>`;
  }).join('');
}

function welcome(m, offline) {
  const size = m ? models.totalSize(m) : 0;
  $('#suSize', el).textContent = m ? MB(size) : '—';
  $('#suTime', el).textContent = m ? `about ${Math.max(1, Math.round(size / 3e6 / 60))} min` : '—';
  $('#suDevice', el).textContent = DEVICE;
  $('#suDevice2', el).textContent = DEVICE;
  $('#suData', el).textContent = m ? `On mobile data? This uses about ${MB(size)} once. After that, scanning works offline.` : '';
  $('#suOffline', el).hidden = !offline;
  $('#suStart', el).disabled = !m;
  show('welcome');
}

async function runDownload(m, { update = false } = {}) {
  ctrl = new AbortController();
  localStorage.setItem(RUNNING, m.version);
  const total = models.totalSize(m);
  const logo = $('#suLogo', el), bar = update ? $('#upBar') : $('#suBar', el);
  if (!update) {
    show('download');
    $('#suVer', el).textContent = `models v${m.version}`;
    $('#suPause', el).textContent = 'Pause';
  }
  const t0 = Date.now();
  const paint = ({ done, total: tot, speed, files }) => {
    const f = tot ? done / tot : 0;
    if (update) {
      $('#upPct').textContent = `${Math.floor(f * 100)}%`;
      $('#upSub').textContent = `${MB(done)} of ${MB(tot)} · v${models.installed()?.version || ''} keeps working until v${m.version} is ready`;
      bar.style.width = `${f * 100}%`;
      return;
    }
    paintLogo(logo, f);
    $('#suPct', el).textContent = Math.floor(f * 100);
    const left = speed > 1000 ? Math.ceil((tot - done) / speed) : null;
    $('#suStat', el).textContent = `${MB(done)} of ${MB(tot)}${speed > 1000 ? ` · ${MB(speed)}/s` : ''}${left != null ? ` · ${left >= 90 ? `${Math.round(left / 60)} min` : `${left} s`} left` : ''}`;
    bar.style.width = `${f * 100}%`;
    $('#suFiles', el).innerHTML = fileRows(files);
  };
  paint({ done: 0, total, speed: 0, files: m.files.map((f) => ({ label: f.label || f.id, size: f.size, done: 0 })) });
  try {
    await models.download(m, { onProgress: paint, signal: ctrl.signal });
    await models.activate(m);
    localStorage.removeItem(RUNNING);
    local.stop();                         // the next scan loads the new models
    if (update) {
      $('#upBanner').classList.add('done');
      $('#upTitle').textContent = `Updated to model v${m.version}`;
      $('#upSub').textContent = 'Your next scan uses it.';
      setTimeout(() => { $('#upBanner').hidden = true; $('#upBanner').classList.remove('done'); }, 6000);
    } else {
      $('#suStat', el).textContent = `${MB(total)} · took ${Math.max(1, Math.round((Date.now() - t0) / 1000))} s`;
      $('#suReadyVer', el).textContent = `Models v${m.version} are installed on this ${DEVICE}.`;
      setTimeout(() => { show('ready'); setTimeout(() => burst($('.su-done', el)), 350); }, 500);
    }
    local.start().catch(() => {});     // warm up in the background
  } catch (e) {
    if (e?.name === 'AbortError') {
      if (!update) { $('#suPause', el).textContent = 'Resume'; $('#suStat', el).textContent = 'Paused. Tap Resume to continue.'; }
      return;
    }
    if (update) {
      $('#upTitle').textContent = 'Update paused';
      $('#upSub').textContent = e.message;
      $('#upRetry').hidden = false;
    } else {
      $('#suErr', el).textContent = e.message;
      show('error');
    }
  } finally { ctrl = null; }
}

function offerUpdate(m) {
  const cur = models.installed();
  const sheet = $('#upSheet');
  $('#upSheetVer').textContent = `v${cur?.version || '?'} → v${m.version} · ${MB(models.totalSize(m))}`;
  $('#upSheetNotes').textContent = m.notes || 'Improved detection.';
  $('#upSheetKeep').textContent = `You can keep scanning with v${cur?.version || ''} while it downloads. It switches over only when v${m.version} is fully ready.`;
  sheet.hidden = false;
  requestAnimationFrame(() => sheet.classList.add('open'));
}

function closeSheet() {
  const sheet = $('#upSheet');
  sheet.classList.remove('open');
  setTimeout(() => { sheet.hidden = true; }, 250);
}

function startUpdate(m) {
  closeSheet();
  const b = $('#upBanner');
  b.hidden = false;
  $('#upRetry').hidden = true;
  $('#upTitle').textContent = `Updating AI model to v${m.version}`;
  runDownload(m, { update: true });
}

// Call once at startup. Resolves true when the models are ready to use.
export async function initSetup(opts = {}) {
  el = $('#setup');
  toast = opts.toast || toast;
  onReadyCb = opts.onReady || onReadyCb;
  buildLogo($('#suLogo', el));

  $('#suStart', el).onclick = (e) => remoteManifest && morphThen(e.currentTarget, () => runDownload(remoteManifest));
  $('#suLater', el).onclick = () => { hide(); toast('You can download the models any time from Settings.'); };
  $('#suPause', el).onclick = () => {
    if (ctrl) ctrl.abort();
    else if (remoteManifest) runDownload(remoteManifest);
  };
  $('#suRetry', el).onclick = async () => {
    remoteManifest = remoteManifest || (await models.remote());
    if (remoteManifest) runDownload(remoteManifest); else welcome(null, true);
  };
  $('#suGo', el).onclick = () => { hide(); onReadyCb(); };
  $('#upNow').onclick = (e) => remoteManifest && morphThen(e.currentTarget, () => startUpdate(remoteManifest));
  $('#upLater').onclick = () => { localStorage.setItem(LATER, JSON.stringify({ v: remoteManifest?.version, t: Date.now() })); closeSheet(); };
  $('#upSheet').addEventListener('click', (e) => { if (e.target.id === 'upSheet') $('#upLater').click(); });
  $('#upRetry').onclick = () => remoteManifest && startUpdate(remoteManifest);

  const cur = models.installed();
  const have = cur && (await models.hasFiles(cur));
  remoteManifest = await models.remote();
  if (!have) {
    if (remoteManifest && localStorage.getItem(RUNNING) === remoteManifest.version) runDownload(remoteManifest);   // carry on where it stopped
    else welcome(remoteManifest, !remoteManifest);
    return false;
  }
  local.start().catch(() => {});        // load the models in the background so the first scan is quick
  if (remoteManifest && models.isNewer(remoteManifest, cur)) {
    let later = null;
    try { later = JSON.parse(localStorage.getItem(LATER) || 'null'); } catch { /* ignore */ }
    const snoozed = later && later.v === remoteManifest.version && Date.now() - later.t < 24 * 3600e3;
    if (localStorage.getItem(RUNNING) === remoteManifest.version) startUpdate(remoteManifest);
    else if (!snoozed) setTimeout(() => offerUpdate(remoteManifest), 1200);
  }
  return true;
}

// Before a scan: true if the models are ready, otherwise opens the setup screen.
export async function ensureModels() {
  const cur = models.installed();
  if (cur && (await models.hasFiles(cur))) return true;
  remoteManifest = remoteManifest || (await models.remote());
  welcome(remoteManifest, !remoteManifest);
  return false;
}

// Settings > AI models > Check for updates
export async function checkForUpdate() {
  remoteManifest = await models.remote();
  if (!remoteManifest) { toast('Couldn\'t reach the model server. Check your internet.'); return; }
  const cur = models.installed();
  if (!cur || !(await models.hasFiles(cur))) { welcome(remoteManifest, false); return; }
  if (models.isNewer(remoteManifest, cur)) offerUpdate(remoteManifest);
  else toast(`You have the latest models (v${cur.version}).`);
}

export async function redownload() {
  await models.removeAll();
  local.stop();
  remoteManifest = await models.remote();
  welcome(remoteManifest, !remoteManifest);
}

export { DEVICE };
