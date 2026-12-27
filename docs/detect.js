(() => {
  'use strict';

  /* Runs the trained YOLOv8 model (exported to ONNX) fully inside the visitor's browser.
     Nothing is uploaded: photos and camera frames never leave the device. */
  const ORT_VERSION = '1.20.1';
  const ORT_BASE = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@' + ORT_VERSION + '/dist/';
  const MODEL_URL = 'model/best.onnx';
  const NAMES = ['cardboard', 'glass', 'metal', 'organic', 'other', 'paper', 'plastic', 'bin'];
  const BIN = 7;
  const S = 640, IOU = 0.45, MAX_DET = 100, MAX_SIDE = 1280, SHOW_W = 960;
  const COLORS = {
    cardboard: '#b08968', glass: '#38bdf8', metal: '#94a3b8', organic: '#84cc16',
    other: '#c084fc', paper: '#e5e7eb', plastic: '#fb923c', bin: '#ffffff'
  };

  const $ = (id) => document.getElementById(id);
  const el = {
    load: $('d_load'), status: $('d_status'), file: $('d_file'), fileBtn: $('d_fileBtn'),
    cam: $('d_cam'), conf: $('d_conf'), oConf: $('o_dconf'), canvas: $('d_canvas'),
    verdict: $('d_verdict'), detail: $('d_detail'), counts: $('d_counts')
  };
  if (!el.load) return;
  const ctx = el.canvas.getContext('2d');

  let session = null, inputName = null, outputName = null;
  let lastDets = null, lastSnap = null;
  let stream = null, camRunning = false, busy = false;

  const setStatus = (t) => { el.status.textContent = t; };

  /* ---------- load runtime + model on demand ---------- */
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      if (window.ort) return resolve();
      const s = document.createElement('script');
      s.src = src; s.onload = resolve; s.onerror = () => reject(new Error('Could not load the ONNX Runtime library.'));
      document.head.appendChild(s);
    });
  }
  async function fetchModel() {
    const resp = await fetch(MODEL_URL);
    if (!resp.ok) throw new Error('Model file not found (' + resp.status + '). Add docs/model/best.onnx to the site.');
    const total = Number(resp.headers.get('Content-Length')) || 0;
    const reader = resp.body.getReader();
    const chunks = []; let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value); got += value.length;
      setStatus('Downloading model: ' + (got / 1048576).toFixed(1) + ' MB' + (total && got <= total ? ' of ' + (total / 1048576).toFixed(1) + ' MB' : ''));
    }
    const buf = new Uint8Array(got); let o = 0;
    for (const c of chunks) { buf.set(c, o); o += c.length; }
    return buf;
  }
  async function loadModel() {
    el.load.disabled = true;
    try {
      setStatus('Loading the ONNX Runtime library...');
      await loadScript(ORT_BASE + 'ort.min.js');
      window.ort.env.wasm.wasmPaths = ORT_BASE;
      const bytes = await fetchModel();
      setStatus('Starting the model...');
      session = await window.ort.InferenceSession.create(bytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
      inputName = session.inputNames[0]; outputName = session.outputNames[0];
      el.fileBtn.disabled = false; el.cam.disabled = !(navigator.mediaDevices && navigator.mediaDevices.getUserMedia);
      el.load.textContent = 'Model ready';
      setStatus('Model ready. Upload a photo or start your camera. Expect about 1 to 3 seconds per image.');
    } catch (err) {
      el.load.disabled = false;
      setStatus('Error: ' + err.message);
    }
  }

  /* ---------- pre-processing, inference, post-processing ---------- */
  const lb = document.createElement('canvas'); lb.width = lb.height = S;
  const lbx = lb.getContext('2d', { willReadFrequently: true });

  function letterbox(src, w, h) {
    const r = Math.min(S / h, S / w);
    const nw = Math.round(w * r), nh = Math.round(h * r);
    const px = Math.floor((S - nw) / 2), py = Math.floor((S - nh) / 2);
    lbx.fillStyle = 'rgb(114,114,114)'; lbx.fillRect(0, 0, S, S);
    lbx.drawImage(src, 0, 0, w, h, px, py, nw, nh);
    const d = lbx.getImageData(0, 0, S, S).data, n = S * S, out = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      out[i] = d[i * 4] / 255; out[n + i] = d[i * 4 + 1] / 255; out[2 * n + i] = d[i * 4 + 2] / 255;
    }
    return { tensor: out, r, px, py };
  }

  const iou = (a, b) => {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1), x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return u > 0 ? inter / u : 0;
  };

  function decode(data, dims, meta, w, h, minConf) {
    const N = dims[2], nc = dims[1] - 4, cand = [];
    for (let i = 0; i < N; i++) {
      let best = 0, bc = -1;
      for (let k = 0; k < nc; k++) { const s = data[(4 + k) * N + i]; if (s > best) { best = s; bc = k; } }
      if (best < minConf) continue;
      const cx = data[i], cy = data[N + i], bw = data[2 * N + i], bh = data[3 * N + i];
      cand.push({
        cls: bc, conf: best,
        x1: Math.max(0, (cx - bw / 2 - meta.px) / meta.r), y1: Math.max(0, (cy - bh / 2 - meta.py) / meta.r),
        x2: Math.min(w, (cx + bw / 2 - meta.px) / meta.r), y2: Math.min(h, (cy + bh / 2 - meta.py) / meta.r)
      });
    }
    cand.sort((a, b) => b.conf - a.conf);
    const keep = [];
    for (const c of cand) {
      if (keep.length >= MAX_DET) break;
      if (keep.every(k => k.cls !== c.cls || iou(k, c) <= IOU)) keep.push(c);
    }
    return keep;
  }

  async function detect(snap) {
    const w = snap.width, h = snap.height;
    const meta = letterbox(snap, w, h);
    const input = new window.ort.Tensor('float32', meta.tensor, [1, 3, S, S]);
    const out = await session.run({ [inputName]: input });
    const t = out[outputName];
    if (t.dims.length !== 3 || t.dims[1] !== NAMES.length + 4) {
      throw new Error('Unexpected model output shape [' + t.dims.join(', ') + ']; expected 8 classes.');
    }
    return decode(t.data, t.dims, meta, w, h, 0.05);
  }

  /* ---------- drawing + verdict ---------- */
  function render() {
    if (!lastSnap) return;
    const w = lastSnap.width, h = lastSnap.height, sc = Math.min(1, SHOW_W / w);
    el.canvas.width = Math.round(w * sc); el.canvas.height = Math.round(h * sc);
    ctx.drawImage(lastSnap, 0, 0, el.canvas.width, el.canvas.height);
    const minC = parseFloat(el.conf.value);
    const dets = lastDets.filter(d => d.conf >= minC);
    ctx.font = '700 ' + Math.max(15, Math.round(el.canvas.width / 52)) + 'px system-ui, sans-serif';
    for (const d of dets) {
      const name = NAMES[d.cls], x = d.x1 * sc, y = d.y1 * sc, bw = (d.x2 - d.x1) * sc, bh = (d.y2 - d.y1) * sc;
      ctx.lineWidth = 6; ctx.strokeStyle = '#000'; ctx.strokeRect(x, y, bw, bh);
      ctx.lineWidth = 3; ctx.strokeStyle = COLORS[name]; ctx.strokeRect(x, y, bw, bh);
      const label = name + ' ' + d.conf.toFixed(2), ty = Math.max(18, y - 6);
      ctx.lineWidth = 4; ctx.strokeStyle = '#000'; ctx.strokeText(label, x + 2, ty);
      ctx.fillStyle = COLORS[name]; ctx.fillText(label, x + 2, ty);
    }
    const A = window.__waste;
    const toBox = (d) => ({ x: d.x1, y: d.y1, w: d.x2 - d.x1, h: d.y2 - d.y1 });
    const binBoxes = dets.filter(d => d.cls === BIN).map(toBox);
    const waste = dets.filter(d => d.cls !== BIN).map(d => Object.assign(toBox(d), { m: NAMES[d.cls] }));
    const r = A.analyseScene(binBoxes, waste, w * h, A.P);
    A.renderVerdict(r, el.verdict, el.detail);
    const tally = {};
    dets.forEach(d => { tally[NAMES[d.cls]] = (tally[NAMES[d.cls]] || 0) + 1; });
    const parts = Object.entries(tally).sort((a, b) => b[1] - a[1]).map(([n, c]) => c + ' ' + n);
    el.counts.textContent = parts.length ? 'Detected: ' + parts.join(', ') + '.' : 'No objects above the confidence threshold.';
  }
  el.conf.addEventListener('input', () => { el.oConf.textContent = parseFloat(el.conf.value).toFixed(2); render(); });
  el.oConf.textContent = parseFloat(el.conf.value).toFixed(2);

  /* ---------- snapshots from a photo or the camera ---------- */
  function snapshotFrom(src, w, h) {
    const sc = Math.min(1, MAX_SIDE / Math.max(w, h));
    const c = document.createElement('canvas');
    c.width = Math.round(w * sc); c.height = Math.round(h * sc);
    c.getContext('2d').drawImage(src, 0, 0, c.width, c.height);
    return c;
  }
  let chain = Promise.resolve();   /* ONNX Runtime runs one inference at a time */
  const serial = (fn) => { const p = chain.then(fn); chain = p.catch(() => {}); return p; };
  const runOn = (snap) => serial(async () => {
    const t0 = performance.now();
    lastDets = await detect(snap); lastSnap = snap;
    render();
    return ((performance.now() - t0) / 1000).toFixed(1);
  });

  el.fileBtn.addEventListener('click', () => el.file.click());
  el.file.addEventListener('change', async () => {
    const f = el.file.files && el.file.files[0];
    if (!f || !session || busy) return;
    stopCamera(); busy = true;
    try {
      setStatus('Detecting...');
      const bmp = await createImageBitmap(f);
      const secs = await runOn(snapshotFrom(bmp, bmp.width, bmp.height));
      setStatus('Done in ' + secs + ' s. Move the confidence slider to show more or fewer boxes.');
    } catch (err) { setStatus('Error: ' + err.message); }
    busy = false; el.file.value = '';
  });

  /* ---------- camera ---------- */
  const video = document.createElement('video');
  video.muted = true; video.playsInline = true;
  function stopCamera() {
    camRunning = false;
    if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
    el.cam.textContent = 'Use my camera';
  }
  async function loop() {
    while (camRunning) {
      if (video.videoWidth) {
        try {
          const secs = await runOn(snapshotFrom(video, video.videoWidth, video.videoHeight));
          setStatus('Camera on: ' + secs + ' s per frame. Hold an item in view.');
        } catch (err) { setStatus('Error: ' + err.message); stopCamera(); return; }
      }
      await new Promise(r => setTimeout(r, 40));
    }
  }
  el.cam.addEventListener('click', async () => {
    if (camRunning) { stopCamera(); setStatus('Camera stopped.'); return; }
    if (!session || busy) return;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1280 } }, audio: false });
      video.srcObject = stream; await video.play();
      camRunning = true; el.cam.textContent = 'Stop camera';
      setStatus('Camera on. Detecting...');
      loop();
    } catch (err) {
      stopCamera();
      setStatus('Could not open the camera (' + (err.name || 'error') + '). Check the browser permission, or upload a photo instead.');
    }
  });

  /* empty-state hint */
  el.canvas.width = 960; el.canvas.height = 420;
  ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--canvas') || '#eee'; ctx.fillRect(0, 0, 960, 420);
  ctx.fillStyle = '#888'; ctx.font = '600 20px system-ui, sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('Load the model, then upload a photo or start your camera', 480, 215);
  ctx.textAlign = 'left';

  el.load.addEventListener('click', loadModel);
  window.__detect = { decode, letterbox, NAMES };
})();
