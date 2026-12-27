(() => {
  'use strict';

  /* ---------- theme toggle ---------- */
  const root = document.documentElement;
  try { const t = localStorage.getItem('theme'); if (t) root.setAttribute('data-theme', t); } catch (e) {}
  const isDark = () => {
    const t = root.getAttribute('data-theme');
    return t ? t === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches;
  };
  document.getElementById('theme').addEventListener('click', () => {
    const next = isDark() ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try { localStorage.setItem('theme', next); } catch (e) {}
    drawSim();
  });
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => drawSim());

  const css = (name) => getComputedStyle(root).getPropertyValue(name).trim();

  /* ---------- rule simulator (mirrors src/segregate.py analyse_frame) ---------- */
  const W = 720, H = 420, ITEM_W = 46, ITEM_H = 38;
  const MATERIALS = {
    cardboard: '#b08968', glass: '#38bdf8', metal: '#94a3b8', organic: '#84cc16',
    other: '#c084fc', paper: '#e5e7eb', plastic: '#fb923c'
  };
  const canvas = document.getElementById('simCanvas');
  const ctx = canvas.getContext('2d');
  const sel = document.getElementById('matSel');
  Object.keys(MATERIALS).forEach(m => { const o = document.createElement('option'); o.value = o.textContent = m; sel.appendChild(o); });
  sel.value = 'plastic';

  let bins = [], items = [], nextId = 1, dragging = null;
  const P = { pad: 0.35, ovf: 2, min: 3, area: 0.02 };

  const mkItem = (m, x, y) => ({ id: nextId++, m, x, y, w: ITEM_W, h: ITEM_H });
  const PRESETS = {
    normal: () => {
      bins = [{ x: 300, y: 140, w: 130, h: 180 }];
      items = [mkItem('plastic', 330, 200), mkItem('paper', 370, 240), mkItem('metal', 322, 262)];
    },
    overflow: () => {
      bins = [{ x: 300, y: 140, w: 130, h: 180 }];
      items = [mkItem('plastic', 330, 200), mkItem('paper', 370, 240),
               mkItem('plastic', 440, 200), mkItem('paper', 240, 260), mkItem('plastic', 330, 330)];
    },
    dump: () => {
      bins = [{ x: 80, y: 120, w: 100, h: 140 }];
      items = [mkItem('plastic', 480, 100), mkItem('paper', 560, 200), mkItem('cardboard', 500, 300), mkItem('plastic', 600, 330)];
    }
  };

  const center = (r) => [r.x + r.w / 2, r.y + r.h / 2];
  const inside = (p, r) => p[0] >= r.x && p[0] <= r.x + r.w && p[1] >= r.y && p[1] <= r.y + r.h;
  const expand = (r, pad) => ({ x: r.x - pad * r.w, y: r.y - pad * r.h, w: r.w * (1 + 2 * pad), h: r.h * (1 + 2 * pad) });

  /* pure decision logic: bins/items are {x,y,w,h}; frameArea is the frame's pixel area */
  function analyseScene(binList, itemList, frameArea, p) {
    const near = binList.map(() => []);
    const loose = [], inBin = [];
    for (const it of itemList) {
      const c = center(it);
      if (binList.some(b => inside(c, b))) { inBin.push(it); it.cls = 'in'; continue; }
      let placed = false;
      for (let i = 0; i < binList.length; i++) {
        if (inside(c, expand(binList[i], p.pad))) { near[i].push(it); it.cls = 'near'; placed = true; break; }
      }
      if (!placed) { loose.push(it); it.cls = 'loose'; }
    }
    const overflowItems = [];
    const binInfo = binList.map((b, i) => {
      const over = near[i].length >= p.ovf;
      if (over) overflowItems.push(...near[i]);
      return { over, n: near[i].length };
    });
    const looseArea = loose.reduce((s, d) => s + d.w * d.h, 0) / frameArea;
    const looseFlag = loose.length >= p.min || looseArea >= p.area;
    const problem = overflowItems.concat(looseFlag ? loose : []);
    const flagged = overflowItems.length > 0 || looseFlag;
    const label = overflowItems.length ? 'bin_overflowing' : (flagged ? 'garbage_dump' : 'normal');
    const mix = {};
    let total = 0;
    for (const d of problem) { const a = d.w * d.h; mix[d.m] = (mix[d.m] || 0) + a; total += a; }
    return { inBin, near, loose, binInfo, looseArea, looseFlag, flagged, label, mix, total, overflowItems };
  }
  const analyse = () => analyseScene(bins, items, W * H, P);

  function drawSim() {
    const r = analyse();
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = css('--canvas'); ctx.fillRect(0, 0, W, H);
    ctx.strokeStyle = css('--grid'); ctx.lineWidth = 1;
    for (let x = 0; x <= W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 0; y <= H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
    const colIn = css('--in'), colNear = css('--near'), colLoose = css('--loose'), ink = css('--ink');

    bins.forEach((b, i) => {
      const z = expand(b, P.pad);
      ctx.save(); ctx.setLineDash([6, 5]); ctx.strokeStyle = colNear; ctx.lineWidth = 1.5;
      ctx.strokeRect(z.x, z.y, z.w, z.h); ctx.restore();
      ctx.fillStyle = css('--bin'); ctx.globalAlpha = 0.16; ctx.fillRect(b.x, b.y, b.w, b.h); ctx.globalAlpha = 1;
      ctx.strokeStyle = css('--bin'); ctx.lineWidth = 3; ctx.strokeRect(b.x, b.y, b.w, b.h);
      ctx.fillStyle = ink; ctx.font = '600 13px system-ui, sans-serif';
      ctx.fillText(r.binInfo[i].over ? 'bin (overflowing)' : 'bin', b.x + 6, b.y - 8);
    });
    for (const it of items) {
      ctx.fillStyle = MATERIALS[it.m]; ctx.fillRect(it.x, it.y, it.w, it.h);
      ctx.lineWidth = 3; ctx.strokeStyle = it.cls === 'in' ? colIn : it.cls === 'near' ? colNear : colLoose;
      ctx.strokeRect(it.x, it.y, it.w, it.h);
      ctx.fillStyle = '#111'; ctx.font = '600 10px system-ui, sans-serif'; ctx.textAlign = 'center';
      ctx.fillText(it.m, it.x + it.w / 2, it.y + it.h / 2 + 4); ctx.textAlign = 'left';
    }
    renderVerdict(r, document.getElementById('verdict'), document.getElementById('detail'));
  }

  function renderVerdict(r, v, d) {
    let cls = 'ok', title = 'Normal', sub = 'No alert: waste is inside bins or too little is loose.';
    if (r.label === 'bin_overflowing') { cls = 'ovf'; title = 'bin_overflowing'; sub = 'Enough waste sits just outside a bin.'; }
    else if (r.label === 'garbage_dump') { cls = 'dump'; title = 'garbage_dump'; sub = 'Enough loose waste far from any bin.'; }
    v.className = 'verdict ' + cls;
    v.innerHTML = '';
    const t = document.createElement('span'); t.textContent = title;
    const s = document.createElement('small'); s.textContent = sub;
    v.append(t, s);
    const nearN = r.near.reduce((s, a) => s + a.length, 0);
    let txt = 'Inside bin: ' + r.inBin.length + ' \u00b7 just outside: ' + nearN + ' \u00b7 loose: ' + r.loose.length +
      ' (' + (r.looseArea * 100).toFixed(1) + '% of frame)';
    if (r.flagged && r.total > 0) {
      const parts = Object.entries(r.mix).sort((a, b) => b[1] - a[1])
        .map(([m, a]) => Math.round(a / r.total * 100) + '% ' + m);
      txt += '. Waste mix causing the alert: ' + parts.join(', ') + '.';
    }
    d.textContent = txt;
  }

  /* dragging */
  const pt = (e) => {
    const b = canvas.getBoundingClientRect();
    return [(e.clientX - b.left) * W / b.width, (e.clientY - b.top) * H / b.height];
  };
  const hit = (p) => {
    for (let i = items.length - 1; i >= 0; i--) if (inside(p, items[i])) return { kind: 'item', ref: items[i] };
    for (let i = bins.length - 1; i >= 0; i--) if (inside(p, bins[i])) return { kind: 'bin', ref: bins[i] };
    return null;
  };
  canvas.addEventListener('pointerdown', (e) => {
    const p = pt(e), h = hit(p);
    if (!h) return;
    canvas.setPointerCapture(e.pointerId);
    canvas.classList.add('drag');
    dragging = { ...h, dx: p[0] - h.ref.x, dy: p[1] - h.ref.y };
    if (h.kind === 'item') { items.splice(items.indexOf(h.ref), 1); items.push(h.ref); }
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    const p = pt(e), r = dragging.ref;
    r.x = Math.max(0, Math.min(W - r.w, p[0] - dragging.dx));
    r.y = Math.max(0, Math.min(H - r.h, p[1] - dragging.dy));
    drawSim();
  });
  const endDrag = () => { dragging = null; canvas.classList.remove('drag'); };
  canvas.addEventListener('pointerup', endDrag);
  canvas.addEventListener('pointercancel', endDrag);
  canvas.addEventListener('dblclick', (e) => {
    const h = hit(pt(e));
    if (h && h.kind === 'item') { items.splice(items.indexOf(h.ref), 1); drawSim(); }
  });

  document.querySelectorAll('[data-preset]').forEach(b => b.addEventListener('click', () => { PRESETS[b.dataset.preset](); drawSim(); }));
  document.getElementById('addItem').addEventListener('click', () => {
    const n = items.length;
    items.push(mkItem(sel.value, 30 + (n * 53) % 150, 30 + ((n * 37) % 60)));
    drawSim();
  });

  const bind = (id, out, key, fmt, conv) => {
    const s = document.getElementById(id), o = document.getElementById(out);
    const apply = () => { P[key] = conv(parseFloat(s.value)); o.textContent = fmt(parseFloat(s.value)); drawSim(); };
    s.addEventListener('input', apply);
    P[key] = conv(parseFloat(s.value)); o.textContent = fmt(parseFloat(s.value));
  };
  bind('s_pad', 'o_pad', 'pad', v => v.toFixed(2), v => v);
  bind('s_ovf', 'o_ovf', 'ovf', v => String(v), v => v);
  bind('s_min', 'o_min', 'min', v => String(v), v => v);
  bind('s_area', 'o_area', 'area', v => v.toFixed(1) + '%', v => v / 100);

  PRESETS.overflow();
  drawSim();

  /* ---------- event engine (mirrors SpotState in src/events.py) ---------- */
  const E = { window: 20, on: 0.7, off: 0.2, suspect: 0.3 };
  class SpotState {
    constructor() { this.hist = []; this.state = 'normal'; }
    update(flagged) {
      this.hist.push(!!flagged);
      if (this.hist.length > E.window) this.hist.shift();
      if (this.hist.length < E.window) return null;
      const ratio = this.hist.filter(Boolean).length / this.hist.length;
      if (this.state === 'cleared') this.state = 'normal';
      if (this.state === 'normal' || this.state === 'suspected') {
        if (ratio >= E.on) { this.state = 'confirmed'; return 'confirmed'; }
        this.state = ratio >= E.suspect ? 'suspected' : 'normal';
        return null;
      }
      if (this.state === 'confirmed' && ratio <= E.off) { this.state = 'cleared'; return 'cleared'; }
      return null;
    }
  }
  let spot, raw, eng, prevFlag, timer = null;
  const cells = document.getElementById('cells');
  for (let i = 0; i < E.window; i++) cells.appendChild(document.createElement('i'));
  const $ = (id) => document.getElementById(id);

  function resetEngine() {
    spot = new SpotState(); raw = 0; eng = 0; prevFlag = false;
    renderEngine();
  }
  function renderEngine() {
    const h = spot.hist, pad = E.window - h.length;
    [...cells.children].forEach((c, i) => {
      const k = i - pad;
      c.className = k < 0 ? '' : (h[k] ? 'on' : 'off');
    });
    const ratio = h.length ? h.filter(Boolean).length / h.length : 0;
    $('e_ratio').textContent = Math.round(ratio * 100) + '%';
    $('e_state').textContent = spot.state;
    $('e_state').className = 'pill ' + spot.state;
    $('e_raw').textContent = raw;
    $('e_eng').textContent = eng;
    $('e_note').textContent = h.length < E.window
      ? 'Collecting evidence: ' + h.length + ' of ' + E.window + ' samples. The engine decides only once the window is full.'
      : 'Red = flagged frame, green = clean frame. Confirm at 70% or more flagged, clear at 20% or less.';
  }
  function feed(flag) {
    if (flag && !prevFlag) raw++;
    prevFlag = flag;
    if (spot.update(flag) === 'confirmed') eng++;
    renderEngine();
  }
  $('e_flag').addEventListener('click', () => feed(true));
  $('e_clean').addEventListener('click', () => feed(false));
  $('e_reset').addEventListener('click', () => { stopPlay(); resetEngine(); });
  const pSlider = $('s_p');
  pSlider.addEventListener('input', () => { $('o_p').textContent = pSlider.value + '%'; });
  function stopPlay() { if (timer) { clearInterval(timer); timer = null; } $('e_play').textContent = 'Play noisy stream'; }
  $('e_play').addEventListener('click', () => {
    if (timer) { stopPlay(); return; }
    $('e_play').textContent = 'Pause';
    timer = setInterval(() => feed(Math.random() * 100 < parseFloat(pSlider.value)), 350);
  });
  resetEngine();

  /* expose pure logic for tests */
  window.__waste = { analyse, analyseScene, renderVerdict, SpotState, P, E, PRESETS, setItems: (b, i) => { bins = b; items = i; } };
})();
