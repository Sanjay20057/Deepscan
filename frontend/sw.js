// Service worker: keeps the app (and the AI engine) available offline and
// makes the app installable. The AI models are stored separately by
// static/js/engine/models.js, so app updates never download them again.
// __BUILD__ is replaced with the Git commit on every Netlify deploy (see netlify.toml),
// so each deploy is a new service worker and installed apps pick it up by themselves.
const VERSION = '__BUILD__';
const CACHE = 'deepscan-' + VERSION;
const SHELL = [
  './', 'index.html', 'app.html', 'manifest.webmanifest',
  'static/css/tokens.css', 'static/css/landing.css', 'static/css/app.css', 'static/css/report.css',
  'static/js/theme.js', 'static/js/pwa.js', 'static/js/install.js', 'static/js/landing.js', 'static/js/config.js', 'static/js/store.js',
  'static/js/api.js', 'static/js/signals.js', 'static/js/app.js', 'static/js/camera.js', 'static/js/report.js',
  'static/js/setup.js', 'static/css/setup.css',
  'static/js/engine/core.js', 'static/js/engine/pipeline.js', 'static/js/engine/worker.js', 'static/js/engine/local.js', 'static/js/engine/models.js',
  'static/vendor/ort/ort.wasm.min.mjs', 'static/vendor/ort/ort-wasm-simd-threaded.mjs', 'static/vendor/ort/ort-wasm-simd-threaded.wasm',
  'static/vendor/three.module.min.js', 'static/vendor/html2canvas.min.js', 'static/vendor/jspdf.umd.min.js',
  'static/icons/logo.svg', 'static/icons/icon-192.png', 'static/icons/icon-512.png', 'static/img/demo-face.jpg',
];

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(CACHE).then((c) => c.addAll(SHELL)).then(() => self.skipWaiting()));
});

self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((keys) => Promise.all(keys.filter((k) => k !== CACHE).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});

self.addEventListener('fetch', (e) => {
  const url = new URL(e.request.url);
  if (e.request.method !== 'GET' || url.pathname.includes('/api/') || url.origin !== location.origin) return;
  // Network first so updates show up straight away; cache when offline.
  // "no-cache" = always ask the server whether the file changed (cheap 304 if not),
  // so a new deploy is never hidden behind the browser's own cache.
  const fresh = !url.pathname.includes('/static/vendor/') && !url.pathname.includes('/static/fonts/');
  e.respondWith(
    fetch(e.request, fresh ? { cache: 'no-cache' } : {}).then((res) => {
      if (res.ok) { const copy = res.clone(); caches.open(CACHE).then((c) => c.put(e.request, copy)); }
      return res;
    }).catch(() => caches.match(e.request).then((r) => r || caches.match('app.html')))
  );
});

self.addEventListener('message', (e) => { if (e.data === 'version') e.source?.postMessage({ version: VERSION }); });
