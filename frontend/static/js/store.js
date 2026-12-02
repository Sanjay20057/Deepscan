// Settings live in localStorage; scan history lives in IndexedDB on this
// device only. Nothing here is uploaded anywhere.

const SETTINGS_KEY = 'deepscan.settings';
const DEFAULTS = {
  textSize: 'default',
  theme: 'dark',          // dark | light | system
  mode: 'ensemble',       // ensemble | scratch | finetuned
  threshold: 0.5,
  frames: 16,
  explain: true,
  language: 'English',
  keepDays: 30,           // 0 = keep forever
  apiBase: null,          // null = automatic
};

export function getSettings() {
  try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) || '{}') }; }
  catch { return { ...DEFAULTS }; }
}

export function saveSettings(patch) {
  const s = { ...getSettings(), ...patch };
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(s)); } catch {}
  return s;
}


export function applyTheme(theme = getSettings().theme) {
  let t = theme;
  if (t === 'system') t = matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  document.documentElement.classList.toggle('light', t === 'light');
  const meta = document.querySelector('meta[name="theme-color"]');
  if (meta) meta.content = t === 'light' ? '#F6F6F3' : '#0B0B0D';
}

// ── IndexedDB history ─────────────────────────────────────────────────────
let dbPromise = null;
function db() {
  if (!dbPromise) {
    dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open('deepscan', 1);
      req.onupgradeneeded = () => {
        const store = req.result.createObjectStore('scans', { keyPath: 'id' });
        store.createIndex('created', 'created');
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return dbPromise;
}

async function tx(mode, fn) {
  const d = await db();
  return new Promise((resolve, reject) => {
    const t = d.transaction('scans', mode);
    const out = fn(t.objectStore('scans'));
    t.oncomplete = () => resolve(out && 'result' in out ? out.result : undefined);
    t.onerror = () => reject(t.error);
  });
}

export const history = {
  async add(entry) { try { await tx('readwrite', (s) => s.put(entry)); } catch (e) { console.warn('History not saved', e); } },
  async get(id) { try { return await tx('readonly', (s) => s.get(id)); } catch { return null; } },
  async list() {
    try {
      const all = await tx('readonly', (s) => s.getAll());
      return (all || []).sort((a, b) => b.created - a.created);
    } catch { return []; }
  },
  async remove(id) { try { await tx('readwrite', (s) => s.delete(id)); } catch {} },
  async removeMany(ids) { try { await tx('readwrite', (s) => { for (const id of ids) s.delete(id); }); } catch {} },
  async clear() { try { await tx('readwrite', (s) => s.clear()); } catch {} },
  async count() { try { return await tx('readonly', (s) => s.count()); } catch { return 0; } },
  // Delete scans older than the "keep" setting. Runs every time the app opens.
  async prune() {
    const days = getSettings().keepDays;
    if (!days) return 0;
    const cutoff = Date.now() - days * 86400000;
    const all = await history.list();
    const old = all.filter((x) => x.created < cutoff);
    for (const x of old) await history.remove(x.id);
    return old.length;
  },
};

const TEXT_SCALE = { small: 0.9, default: 1, large: 1.15, xl: 1.3 };
export function applyTextSize(size = getSettings().textSize) {
  document.documentElement.style.setProperty('--ts', TEXT_SCALE[size] || 1);
}

// Chat names the person chose (rename). Chats themselves are just scans sharing a chatId.
const TITLES = 'deepscan.chatTitles';
export const chatTitles = {
  all() { try { return JSON.parse(localStorage.getItem(TITLES) || '{}'); } catch { return {}; } },
  get(id) { return this.all()[id]; },
  set(id, title) { const t = this.all(); if (title) t[id] = title; else delete t[id]; localStorage.setItem(TITLES, JSON.stringify(t)); },
};
