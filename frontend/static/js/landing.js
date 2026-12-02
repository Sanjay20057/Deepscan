// Landing page: the 3D dot-field floor with a sweeping scan line, plus a small
// tilt of the chat window that follows the pointer.
import * as THREE from '../vendor/three.module.min.js';
import { saveSettings, applyTheme } from './store.js';
import { MODEL_BASE } from './config.js';

const canvas = document.getElementById('field');
const hero = canvas.parentElement;
let light = document.documentElement.classList.contains('light');
let pointsMat = null, scanMat = null;
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

let renderer;
try {
  renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
} catch (e) {
  canvas.remove(); // no WebGL: the page still works without the floor
}

if (renderer) {
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new THREE.Scene();
  const cam = new THREE.PerspectiveCamera(50, 1, 0.1, 200);
  cam.position.set(0, 7, 22);
  cam.lookAt(4, 0, 0);

  const N = innerWidth < 700 ? 70 : 120, M = innerWidth < 700 ? 45 : 70;
  const pos = new Float32Array(N * M * 3);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const color = light ? 0x007a68 : 0x00e5c3;
  pointsMat = new THREE.PointsMaterial({ size: 0.07, color, transparent: true, opacity: light ? 0.45 : 0.55 });
  scene.add(new THREE.Points(geo, pointsMat));
  scanMat = new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9 });
  const scan = new THREE.Mesh(new THREE.PlaneGeometry(60, 0.06), scanMat);
  scan.rotation.x = -Math.PI / 2;
  scene.add(scan);

  const resize = () => {
    const w = hero.clientWidth, h = hero.clientHeight;
    renderer.setSize(w, h, false);
    cam.aspect = w / h;
    cam.updateProjectionMatrix();
  };
  addEventListener('resize', resize);
  resize();

  const frame = (t) => {
    let k = 0;
    for (let i = 0; i < N; i++) for (let j = 0; j < M; j++) {
      const x = (i - N / 2) * 0.4 * (120 / N), z = (j - M / 2) * 0.4 * (70 / M);
      pos[k++] = x;
      pos[k++] = Math.sin(x * 0.35 + t) * 0.45 + Math.cos(z * 0.4 + t * 0.7) * 0.35 - 2;
      pos[k++] = z;
    }
    geo.attributes.position.needsUpdate = true;
    scan.position.set(0, -1.6, ((t * 4) % 28) - 14);
    renderer.render(scene, cam);
  };

  let visible = true;
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; }).observe(hero);
  if (reduce) frame(1.2);
  else (function loop(ms) { if (visible && !document.hidden) frame(ms / 1600); requestAnimationFrame(loop); })(0);
}

// Pointer tilt on the 3D chat window (desktop only).
const device = document.getElementById('device');
if (device && matchMedia('(pointer: fine)').matches && !reduce) {
  addEventListener('pointermove', (e) => {
    const x = e.clientX / innerWidth - 0.5, y = e.clientY / innerHeight - 0.5;
    device.style.transform = `rotateX(${8 - y * 6}deg) rotateY(${-22 + x * 10}deg) rotateZ(1deg)`;
  });
}

// Scan clock in the window title.
const clock = document.getElementById('clock');
if (clock) {
  const start = Date.now();
  setInterval(() => {
    const s = Math.floor((Date.now() - start) / 1000) % 60;
    clock.textContent = `00:${String(s).padStart(2, '0')}`;
  }, 1000);
}

// Show the real test accuracy of the current models (from models.json on Hugging Face).
fetch(`${MODEL_BASE}/models.json`, { cache: 'no-store' }).then((r) => r.json()).then((h) => {
  const ms = (h.files || []).filter((f) => f.meta).map((f) => ({ role: f.id, test_metrics: f.meta.test_metrics }))
    .filter((m) => m.test_metrics && m.test_metrics.acc_real_vs_fake);
  if (!ms.length) return;
  const name = { scratch: 'scratch model', finetuned: 'fine-tuned model' };
  document.getElementById('acc').textContent = 'On images it never saw during training, ' + ms.map((m) =>
    `the ${name[m.role] || m.role} is right ${(m.test_metrics.acc_real_vs_fake * 100).toFixed(1)}% of the time`).join(' and ') + ' at telling real from fake.';
}).catch(() => {});

// Light / dark switch on the landing page (shared with the app's Settings).
const tbtn = document.getElementById('themeToggle');
function syncThemeButton() {
  light = document.documentElement.classList.contains('light');
  tbtn.setAttribute('aria-label', light ? 'Switch to dark mode' : 'Switch to light mode');
  if (pointsMat) {
    const c = light ? 0x007a68 : 0x00e5c3;
    pointsMat.color.setHex(c); pointsMat.opacity = light ? 0.45 : 0.55; scanMat.color.setHex(c);
    if (reduce) requestAnimationFrame(() => renderer && renderer.render && null);
  }
}
tbtn.addEventListener('click', () => {
  const next = document.documentElement.classList.contains('light') ? 'dark' : 'light';
  saveSettings({ theme: next });
  applyTheme(next);
  syncThemeButton();
});
syncThemeButton();
