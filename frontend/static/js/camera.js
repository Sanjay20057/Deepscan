// Full-screen camera: photo, short video clip, or "scan a screen" (point the
// back camera at a picture on another screen). Live checks for sharpness,
// light and (where the browser supports it) whether a face is centred.
const $ = (s) => document.querySelector(s);
const MAX_CLIP_SEC = 10;

export class Camera {
  constructor({ onCapture, onGallery, toast }) {
    this.onCapture = onCapture;
    this.toast = toast;
    this.el = $('#cam');
    this.video = $('#camVideo');
    this.canvas = $('#camCanvas');
    this.mode = 'photo';
    this.facing = 'user';
    this.stream = null;
    this.recorder = null;
    this.faceDetector = ('FaceDetector' in window) ? new window.FaceDetector({ fastMode: true, maxDetectedFaces: 1 }) : null;
    $('#camClose').onclick = () => this.close();
    $('#camFlip').onclick = () => { this.facing = this.facing === 'user' ? 'environment' : 'user'; this.start(); };
    $('#camGallery').onclick = () => { onGallery(); };
    $('#shutter').onclick = () => this.shoot();
    $('#camTorch').onclick = () => this.toggleTorch();
    this.el.querySelectorAll('.modes button').forEach((b) => {
      b.onclick = () => this.setMode(b.dataset.mode);
    });
    addEventListener('keydown', (e) => { if (e.key === 'Escape' && !this.el.hidden) this.close(); });
  }

  async open() {
    if (!navigator.mediaDevices?.getUserMedia) {
      this.toast('This browser can\'t open the camera. Use "Choose a file" instead.', 5000);
      return;
    }
    this.el.hidden = false;
    document.body.style.overflow = 'hidden';
    await this.start();
  }

  setMode(mode) {
    if (this.recorder) return;
    this.mode = mode;
    this.el.querySelectorAll('.modes button').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
    $('#guide').classList.toggle('screen', mode === 'screen');
    const tips = {
      photo: 'Hold still. Tap the button to scan this face.',
      video: `Tap to record up to ${MAX_CLIP_SEC} seconds, tap again to stop.`,
      screen: 'Fill the frame with the picture on the other screen.',
    };
    $('#camTip span').textContent = tips[mode];
    if (mode === 'screen' && this.facing === 'user') { this.facing = 'environment'; this.start(); }
  }

  async start() {
    this.stopStream();
    this.el.querySelector('.cam-error')?.remove();
    this.status('Starting camera', false);
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: this.facing, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false,
      });
    } catch (e) {
      const blocked = e.name === 'NotAllowedError' || e.name === 'SecurityError';
      this.showError(blocked ? 'Camera access is blocked' : 'No camera found',
        blocked ? 'Allow camera access for this site in your browser settings, then try again. The camera only works on https:// or localhost.'
                : 'This device has no camera we can use. You can still choose a photo or video file.');
      return;
    }
    this.video.srcObject = this.stream;
    this.el.classList.toggle('mirror', this.facing === 'user');
    const track = this.stream.getVideoTracks()[0];
    const caps = track.getCapabilities ? track.getCapabilities() : {};
    $('#camTorch').hidden = !caps.torch;
    $('#camTorchSpacer').hidden = !!caps.torch;
    this.loop();
  }

  showError(title, text) {
    const d = document.createElement('div');
    d.className = 'cam-error';
    d.innerHTML = `<div><h3>${title}</h3><p>${text}</p><button class="btn btn-primary" type="button">Choose a file instead</button></div>`;
    d.querySelector('button').onclick = () => { this.close(); $('#camGallery').click(); };
    this.el.append(d);
  }

  async toggleTorch() {
    const track = this.stream?.getVideoTracks()[0];
    if (!track) return;
    this.torch = !this.torch;
    try { await track.applyConstraints({ advanced: [{ torch: this.torch }] }); } catch {}
  }

  status(text, on) {
    const live = $('#camLive');
    live.lastElementChild.textContent = text;
    live.classList.toggle('on', on);
  }

  // Live quality checks on a small copy of the frame, twice a second.
  async loop() {
    clearTimeout(this._loop);
    if (!this.stream || this.el.hidden) return;
    const v = this.video;
    if (v.videoWidth) {
      const w = 160, h = Math.round(160 * v.videoHeight / v.videoWidth);
      const c = this.canvas; c.width = w; c.height = h;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(v, 0, 0, w, h);
      const d = ctx.getImageData(0, 0, w, h).data;
      let sum = 0; const g = new Float32Array(w * h);
      for (let i = 0, j = 0; i < d.length; i += 4, j++) { g[j] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2]; sum += g[j]; }
      const mean = sum / g.length;
      let lap = 0, n = 0;
      for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
        const k = y * w + x;
        const L = 4 * g[k] - g[k - 1] - g[k + 1] - g[k - w] - g[k + w];
        lap += L * L; n++;
      }
      const sharp = lap / n > 60, lightOk = mean > 55 && mean < 215;
      let faceOk = null;
      if (this.faceDetector && this.mode !== 'screen') {
        try {
          const faces = await this.faceDetector.detect(v);
          if (faces[0]) {
            const b = faces[0].boundingBox, cx = (b.x + b.width / 2) / v.videoWidth, cy = (b.y + b.height / 2) / v.videoHeight;
            faceOk = Math.abs(cx - 0.5) < 0.18 && Math.abs(cy - 0.38) < 0.2;
          } else faceOk = false;
        } catch { faceOk = null; }
      }
      this.mark('sharp', sharp);
      this.mark('light', lightOk);
      const faceEl = this.el.querySelector('[data-k=face]');
      faceEl.hidden = faceOk === null;
      this.mark('face', !!faceOk);
      if (!this.recorder) {
        if (this.mode === 'screen') this.status('Point at the screen', sharp && lightOk);
        else if (faceOk === null) this.status(sharp && lightOk ? 'Ready' : (lightOk ? 'Hold steady' : 'Find more light'), sharp && lightOk);
        else this.status(faceOk ? 'Face found' : 'Centre the face', faceOk);
      }
    }
    this._loop = setTimeout(() => this.loop(), 500);
  }

  mark(k, good) { this.el.querySelector(`[data-k=${k}]`)?.classList.toggle('good', good); }

  shoot() {
    if (!this.stream) return;
    if (this.mode === 'video') return this.recorder ? this.recorder.stop() : this.record();
    const v = this.video;
    const c = document.createElement('canvas');
    c.width = v.videoWidth; c.height = v.videoHeight;
    c.getContext('2d').drawImage(v, 0, 0);
    this.flash();
    c.toBlob((blob) => {
      if (!blob) return;
      const stamp = new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-');
      const file = new File([blob], `camera-${stamp}.jpg`, { type: 'image/jpeg' });
      this.close();
      this.onCapture(file, this.mode === 'screen' ? 'Scanned from another screen' : '');
    }, 'image/jpeg', 0.95);
  }

  flash() {
    this.el.animate([{ background: '#fff' }, { background: '#000' }], { duration: 220 });
  }

  record() {
    const types = ['video/mp4;codecs=avc1', 'video/mp4', 'video/webm;codecs=vp9', 'video/webm'];
    const type = types.find((t) => window.MediaRecorder && MediaRecorder.isTypeSupported(t));
    if (!type) { this.toast("This browser can't record video. Use Photo mode or choose a file."); return; }
    const chunks = [];
    this.recorder = new MediaRecorder(this.stream, { mimeType: type, videoBitsPerSecond: 6_000_000 });
    this.recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
    const started = Date.now();
    const rec = $('#camRec');
    rec.hidden = false;
    $('#shutter').classList.add('recording');
    this.status('Recording', true);
    this._tick = setInterval(() => {
      const s = Math.floor((Date.now() - started) / 1000);
      rec.lastElementChild.textContent = `00:${String(s).padStart(2, '0')}`;
      if (s >= MAX_CLIP_SEC) this.recorder?.stop();
    }, 250);
    this.recorder.onstop = () => {
      clearInterval(this._tick);
      rec.hidden = true;
      $('#shutter').classList.remove('recording');
      this.recorder = null;
      const ext = type.includes('mp4') ? 'mp4' : 'webm';
      const file = new File(chunks, `camera-clip.${ext}`, { type: type.split(';')[0] });
      this.close();
      if (file.size) this.onCapture(file, '');
    };
    this.recorder.start(500);
  }

  stopStream() {
    clearTimeout(this._loop);
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
  }

  close() {
    if (this.recorder) { this.recorder.onstop = null; this.recorder.stop(); this.recorder = null; clearInterval(this._tick); $('#camRec').hidden = true; $('#shutter').classList.remove('recording'); }
    this.stopStream();
    this.el.hidden = true;
    document.body.style.overflow = '';
  }
}
