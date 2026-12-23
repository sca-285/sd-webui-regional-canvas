// Regional Canvas panel. Loaded by the WebUI from javascript/.
// Everything the generation needs is written as JSON into the hidden textbox
// #regional_canvas_state_<tab>; PNG info comes back the same way.
(function () {
  if (window.RegionalCanvas) return;

  const COLORS = ['#ff8a70', '#45d1bd', '#ffd257', '#b9a2ff', '#8fd16a', '#6fb8ff', '#ff9bd0', '#c9c2b4'];
  const LINK = '#ffffff';
  const MAX = COLORS.length, MAX_LINKS = 6;
  const GRID = 96; // cells of the hand-painted shapes, across and down the picture
  const PRESETS = { Soft: [0.55, 0.2], Balanced: [0.75, 0.35], Strict: [0.95, 0.7] };
  const KINDS = { person: 'Person', object: 'Object', area: 'Area' };
  // What a LoRA is for: where it usually belongs and in which steps it usually acts.
  const ROLES = {
    character: ['Character', 'region', 0, 1], outfit: ['Outfit', 'region', 0, 1], object: ['Object', 'region', 0, 1],
    pose: ['Pose / action', 'link', 0, 0.6], concept: ['Concept', 'any', 0, 1], scene: ['Scene / place', 'bg', 0, 1],
    light: ['Light / time of day', 'whole', 0, 1], style: ['Style', 'whole', 0.1, 1], detail: ['Detail', 'any', 0.4, 1], other: ['Other', 'any', 0, 1],
  };
  // Matched from the start of a word, so that "knight" is not "night".
  const GUESS = [
    [/\b(pose|position|hug|kiss|embrac|holding|sitting|standing|lying|riding|danc|fight)/i, 'pose'],
    [/\b(\w*light(ing|s)?\b|(mid)?night|day(time|light)?\b|sunset|sunrise|dawn|dusk|golden|neon|moon|shadow|exposure)/i, 'light'],
    [/\b(style|artist|paint|anime|film|render|look)/i, 'style'],
    [/\b(scene|background|bg\b|room|\w+room\b|city|street|interior|landscape|forest|beach|castle)/i, 'scene'],
    [/\b(detail|enhanc|skin|sharp|slider)/i, 'detail'], [/\b(outfit|dress|cloth|armou?r|uniform|costume)/i, 'outfit'], [/\bconcept/i, 'concept'],
  ];
  const words = (name) => name.replace(/([a-z])([A-Z])/g, '$1 $2').replace(/[^A-Za-z]+/g, ' ');
  const R = (kind, x, y, w, h, extra) => ({ kind, x, y, w, h, ...extra });
  const LAYOUTS = {
    'Two people, apart': [[R('person', 0.05, 0.08, 0.38, 0.9), R('person', 0.57, 0.08, 0.38, 0.9)]],
    'Couple, close together': [[R('person', 0.14, 0.12, 0.42, 0.86, { shape: 'ellipse' }), R('person', 0.42, 0.06, 0.44, 0.92, { shape: 'ellipse' })], { of: [0, 1], area: 'around' }],
    'Person holding an object': [[R('person', 0.2, 0.05, 0.52, 0.93), R('object', 0.52, 0.4, 0.3, 0.3)], { of: [0, 1], area: 'meet' }],
    'Large in front, small behind': [[R('person', 0.6, 0.22, 0.24, 0.55), R('person', 0.08, 0.06, 0.5, 0.92)]],
    'Three people': [[R('person', 0.03, 0.14, 0.32, 0.84), R('person', 0.65, 0.14, 0.32, 0.84), R('person', 0.33, 0.06, 0.34, 0.92)]],
    'Sky and ground': [[R('area', 0, 0, 1, 0.45), R('area', 0, 0.45, 1, 0.55)]],
  };

  const app = () => (typeof gradioApp === 'function' ? gradioApp() : document);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const num = (v, d) => (v !== null && v !== '' && v !== undefined && Number.isFinite(+v) ? +v : d);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const r4 = (v) => Math.round(v * 1e4) / 1e4;
  const pct = (v) => `${Math.round(v * 100)}%`;
  const uid = () => Math.random().toString(36).slice(2, 7);
  const options = (map, cur) => Object.entries(map).map(([k, v]) => `<option value="${k}"${k === cur ? ' selected' : ''}>${esc(Array.isArray(v) ? v[0] : v)}</option>`).join('');
  const blank = () => ({ on: false, until: 0.75, end: 0.35, feather: 24, whole: { loras: [] }, bg: { prompt: '', neg: '', loras: [] }, regions: [], links: [] });

  let info = { model: '', loras: [] };
  let infoAt = 0;
  const panels = new Map();
  async function loadInfo(force) {
    if (!force && Date.now() - infoAt < 5000) return;
    infoAt = Date.now();
    try {
      const res = await fetch('regional-canvas-api/info');
      if (res.ok) info = await res.json();
    } catch (e) { return; }
    panels.forEach((p) => p.infoChanged());
  }
  const loraBase = (name) => (info.loras.find((l) => l.name === name) || {}).base || '';

  // ---- layouts the user saved, in this browser
  const STORE = 'regional-canvas-layouts';
  const saved = () => { try { return JSON.parse(localStorage.getItem(STORE)) || {}; } catch (e) { return {}; } };
  const store = (v) => { try { localStorage.setItem(STORE, JSON.stringify(v)); return true; } catch (e) { return false; } };

  // ---- hand-painted shapes: "cols,rows,runs", see decode_paint in regional.py
  function decode(text) {
    const m = /^(\d+),(\d+),(.*)$/.exec(text || '');
    if (!m) return null;
    const cols = +m[1], rows = +m[2], cells = new Uint8Array(cols * rows);
    let at = 0, on = 0;
    m[3].split('.').forEach((r) => { const n = parseInt(r, 36) || 0; if (on) cells.fill(1, at, at + n); at += n; on = 1 - on; });
    return { cols, rows, cells };
  }
  function encode({ cols, rows, cells }) {
    const runs = [];
    let on = 0, n = 0;
    cells.forEach((c) => { if (c === on) n += 1; else { runs.push(n); on = c; n = 1; } });
    runs.push(n);
    return `${cols},${rows},${runs.map((v) => v.toString(36)).join('.')}`;
  }
  /** Any region as cells of the whole picture's grid. */
  function rasterize(r) {
    const out = new Uint8Array(GRID * GRID), p = r.shape === 'paint' ? decode(r.m) : null;
    for (let j = 0; j < GRID; j += 1) for (let i = 0; i < GRID; i += 1) {
      const u = ((i + 0.5) / GRID - r.x) / r.w, v = ((j + 0.5) / GRID - r.y) / r.h;
      if (u >= 0 && u < 1 && v >= 0 && v < 1) {
        out[j * GRID + i] = p ? p.cells[Math.floor(v * p.rows) * p.cols + Math.floor(u * p.cols)] : r.shape === 'ellipse' ? +((2 * u - 1) ** 2 + (2 * v - 1) ** 2 <= 1) : 1;
      }
    }
    return out;
  }
  /** Cells of the whole picture back to a region: its box shrinks to what is painted. */
  function crop(grid) {
    let a = GRID, b = GRID, c = -1, d = -1;
    grid.forEach((v, k) => { if (v) { const i = k % GRID, j = (k - i) / GRID; a = Math.min(a, i); c = Math.max(c, i); b = Math.min(b, j); d = Math.max(d, j); } });
    if (c < 0) return null;
    const cols = c - a + 1, rows = d - b + 1, cells = new Uint8Array(cols * rows);
    for (let j = 0; j < rows; j += 1) for (let i = 0; i < cols; i += 1) cells[j * cols + i] = grid[(b + j) * GRID + a + i];
    return { x: a / GRID, y: b / GRID, w: cols / GRID, h: rows / GRID, m: encode({ cols, rows, cells }) };
  }
  const maskUrls = new Map();
  function maskUrl(m) {
    if (!maskUrls.has(m)) {
      const p = decode(m), c = document.createElement('canvas');
      if (!p) return '';
      c.width = p.cols; c.height = p.rows;
      const x = c.getContext('2d'), d = x.createImageData(p.cols, p.rows);
      p.cells.forEach((v, i) => { d.data[i * 4 + 3] = v * 255; });
      x.putImageData(d, 0, 0);
      if (maskUrls.size > 60) maskUrls.clear();
      maskUrls.set(m, c.toDataURL());
    }
    return maskUrls.get(m);
  }

  // ---- settings from PNG info, older versions included
  const cleanLoras = (v) => (Array.isArray(v) ? v : []).filter((l) => l && l.n).map((l) => ({ n: String(l.n), w: num(l.w, 1), r: ROLES[l.r] ? l.r : 'other', a: clamp(num(l.a, 0), 0, 1), b: clamp(num(l.b, 1), 0, 1) }));
  function clean(s) {
    const o = blank();
    if (!s || typeof s !== 'object') return o;
    o.on = !!s.on;
    o.until = clamp(num(s.until, o.until), 0, 1);
    o.end = clamp(num(s.end, o.end), 0, 1);
    o.feather = clamp(num(s.feather, o.feather), 0, 256);
    o.whole.loras = cleanLoras((s.whole || {}).loras);
    const bg = s.bg || {};
    o.bg = { prompt: String(bg.prompt || ''), neg: String(bg.neg || ''), loras: cleanLoras(bg.loras) };
    o.regions = (Array.isArray(s.regions) ? s.regions : []).filter((r) => r && typeof r === 'object').slice(0, MAX).map((r, i) => {
      const x = clamp(num(r.x, 0), 0, 0.98), y = clamp(num(r.y, 0), 0, 0.98);
      const q = {
        id: String(r.id || `r${i + 1}`), name: String(r.name || `Region ${i + 1}`), kind: KINDS[r.kind] ? r.kind : 'person', c: Number.isInteger(r.c) ? ((r.c % MAX) + MAX) % MAX : i,
        shape: ['ellipse', 'paint'].includes(r.shape) ? r.shape : 'box', x, y, w: clamp(num(r.w, 0.3), 0.01, 1 - x), h: clamp(num(r.h, 0.3), 0.01, 1 - y),
        prompt: String(r.prompt || ''), neg: String(r.neg || ''), s: clamp(num(r.s, 1), 0, 1), loras: cleanLoras(r.loras),
      };
      if (q.shape === 'paint') { if (decode(r.m)) q.m = r.m; else q.shape = 'box'; }
      if (num(r.f, null) !== null) q.f = clamp(+r.f, 0, 256);
      if (['soft', 'balanced', 'strict'].includes(r.blend)) q.blend = r.blend;
      if (r.hide) q.hide = true;
      return q;
    });
    o.links = (Array.isArray(s.links) ? s.links : []).filter((k) => k && Array.isArray(k.of)).slice(0, MAX_LINKS).map((k, i) => ({
      id: String(k.id || `k${i + 1}`), name: String(k.name || `Interaction ${i + 1}`), of: k.of.map(String).filter((id) => o.regions.some((r) => r.id === id)), area: k.area === 'meet' ? 'meet' : 'around',
      prompt: String(k.prompt || ''), neg: String(k.neg || ''), s: clamp(num(k.s, 0.5), 0, 1), loras: cleanLoras(k.loras), ...(k.hide ? { hide: true } : {}),
    }));
    return o;
  }
  /** Same rule as link_box in regional.py. */
  function linkBox(boxes, where) {
    const x0 = boxes.map((r) => r.x), y0 = boxes.map((r) => r.y), x1 = boxes.map((r) => r.x + r.w), y1 = boxes.map((r) => r.y + r.h);
    if (where !== 'meet') return { x: Math.min(...x0), y: Math.min(...y0), w: Math.max(...x1) - Math.min(...x0), h: Math.max(...y1) - Math.min(...y0) };
    const span = (lo, hi) => [Math.max(0, Math.min(lo, hi) - 0.06), Math.min(1, Math.max(lo, hi) + 0.06)];
    const [a, b] = span(Math.max(...x0), Math.min(...x1)), [c, d] = span(Math.max(...y0), Math.min(...y1));
    return { x: a, y: c, w: b - a, h: d - c };
  }

  class Panel {
    constructor(root) {
      this.root = root;
      this.tab = root.dataset.tab;
      this.s = blank();
      this.sel = 'whole';
      this.tool = 'move';
      this.brush = 6;
      this.step = 0;
      this.hist = [];
      this.written = null;
      this.pageKey = '';
      const range = (k, label, max, step) => `<label>${label} <output data-k="${k}Out"></output><input type="range" data-k="${k}" min="0" max="${max}" step="${step}"></label>`;
      root.innerHTML = `
        <div class="rc-row rc-top"><label class="rc-row"><input type="checkbox" data-k="on"> <b>Enable</b></label><span class="rc-dim" data-k="model"></span></div>
        <div class="rc-row rc-gap"><select data-k="layouts" aria-label="Start from a layout"></select><button type="button" data-do="save" title="Keep these layers as a layout of your own, in this browser">Save layout…</button><button type="button" data-do="undo">Undo</button><button type="button" data-do="clear">Clear</button></div>
        <div class="rc-row rc-gap" data-k="saving" hidden><input type="text" data-k="saveName" placeholder="Layout name" aria-label="Layout name" style="flex:1 1 140px;width:auto"><button type="button" data-do="saveOk">Save</button><button type="button" data-do="saveNo">Cancel</button></div>
        <div class="rc-grid"><div>
          <div class="rc-row rc-tools" role="group" aria-label="Tools">${[['move', 'Move'], ['box', 'Box'], ['ellipse', 'Ellipse'], ['brush', 'Brush'], ['erase', 'Erase']].map(([k, n]) => `<button type="button" data-tool="${k}">${n}</button>`).join('')}
            <label class="rc-brush" data-k="brushRow">Size <input type="range" data-k="brush" min="1" max="24" step="1"></label></div>
          <div class="rc-frame"><div class="rc-stage" aria-label="Picture frame"><div data-k="boxes"></div></div></div>
          <div class="rc-row rc-top"><span class="rc-dim" data-k="hint"></span><button type="button" data-do="backdrop">Show last image</button></div>
          <div class="rc-row rc-gap"><b>Layers</b><button type="button" data-add="person">+ Person</button><button type="button" data-add="object">+ Object</button><button type="button" data-add="area">+ Area</button><button type="button" data-add="link" title="What two or more regions do together">+ Interaction</button></div>
          <div data-k="layers" class="rc-layers"></div>
        </div><div data-k="inspector" class="rc-card"></div></div>
        <div class="rc-part"><div class="rc-row"><b>Steps</b><span class="rc-dim">Blend regions back into one image:</span>${Object.keys(PRESETS).map((n) => `<button type="button" data-preset="${n}">${n}</button>`).join('')}</div>
          <div data-k="timeline" class="rc-time"></div>
          <label>Preview step <output data-k="stepOut"></output><input type="range" data-k="step" min="1"></label>
          <details><summary>Blend settings</summary><div class="rc-two">${range('until', 'Regions apart until', 100, 5)}${range('end', 'Region LoRAs at the last step', 100, 5)}${range('feather', 'Edge softness', 128, 4)}</div></details></div>
        <div class="rc-part"><b>Checks before you generate</b><ul data-k="checks" aria-live="polite"></ul></div>
        <datalist id="rcanvas_loras_${this.tab}"></datalist>`;
      this.el = {};
      root.querySelectorAll('[data-k]').forEach((e) => { this.el[e.dataset.k] = e; });
      this.stage = root.querySelector('.rc-stage');
      this.bind();
      this.resize = new ResizeObserver(() => { root.classList.toggle('rc-narrow', root.clientWidth < 600); this.fitStage(); });
      this.resize.observe(root);
      this.pull();
      this.all();
    }

    // ---- the hidden textbox
    box() { return app().querySelector(`#regional_canvas_state_${this.tab} textarea, #regional_canvas_state_${this.tab} input`); }
    pull() {
      const el = this.box();
      if (!el || el.value === this.written) return false;
      this.written = el.value;
      let v = null;
      try { v = JSON.parse(el.value || '{}'); } catch (e) { return false; }
      if (v && v.on === false && !v.regions) this.s.on = false; // PNG info without layers: off, work kept
      else { this.s = clean(v); this.sel = this.s.regions.length ? this.s.regions[this.s.regions.length - 1].id : 'whole'; }
      return true;
    }
    push() {
      const el = this.box();
      const text = JSON.stringify({ ...this.s, regions: this.s.regions.map((r) => ({ ...r, x: r4(r.x), y: r4(r.y), w: r4(r.w), h: r4(r.h) })) });
      if (!el || text === el.value) return;
      this.written = text;
      el.value = text;
      if (typeof updateInput === 'function') updateInput(el);
      else el.dispatchEvent(new Event('input', { bubbles: true }));
    }
    snap() { return JSON.stringify({ ...this.s, on: undefined }); }
    save(was) {
      const now = was || this.snap();
      if (this.hist[this.hist.length - 1] === now) return;
      this.hist.push(now);
      if (this.hist.length > 80) this.hist.shift();
    }

    // ---- the page around the panel
    field(id, fallback) {
      const el = app().querySelector(`#${this.tab}_${id} input[type=number]`) || app().querySelector(`#${this.tab}_${id} input`);
      const v = el ? parseInt(el.value, 10) : NaN;
      return v > 0 ? v : fallback;
    }
    dims() { return [this.field('width', 1024), this.field('height', 1024)]; }
    steps() { return clamp(this.field('steps', 28), 2, 1000); }
    key() { return `${this.dims()}|${this.steps()}|${this.castOn()}`; }
    poll() { // PNG info, "Send to", and the size and steps sliders have no event of their own
      if (this.pull()) this.all();
      else if (this.key() !== this.pageKey) this.all();
    }
    castOn() { // Marionette Cast splits the attention too: only one can run
      const on = app().querySelector(`#marionette_cast_on_${this.tab} input`);
      const st = app().querySelector(`#rigged_pose_state_${this.tab} textarea`);
      if (!on || !on.checked || !st) return false;
      try { return ((JSON.parse(st.value).cast || {}).characters || []).some((c) => (c.prompt || '').trim()); } catch (e) { return false; }
    }

    // ---- layers
    region(id) { return this.s.regions.find((r) => r.id === id); }
    link(id) { return this.s.links.find((k) => k.id === id); }
    typeOf(id) { return id === 'whole' || id === 'bg' ? id : this.region(id) ? 'region' : this.link(id) ? 'link' : null; }
    layer(id) { return id === 'whole' ? this.s.whole : id === 'bg' ? this.s.bg : this.region(id) || this.link(id); }
    label(id) { return id === 'whole' ? 'Whole picture' : id === 'bg' ? 'Background' : (this.layer(id) || {}).name; }
    order() { return ['whole', 'bg', ...this.s.regions.map((r) => r.id), ...this.s.links.map((k) => k.id)]; } // back to front
    used(l) { return !l.hide && !!((l.prompt || '').trim() || (l.neg || '').trim() || l.loras.length); }
    blendOf(id) {
      const b = (this.region(id) || {}).blend;
      return b ? PRESETS[b[0].toUpperCase() + b.slice(1)] : [this.s.until, this.s.end];
    }
    ease(id, final) {
      if (id === 'whole') return 1;
      const t = (this.step - 1) / this.steps(), u = this.blendOf(id)[0];
      return t <= u || u >= 1 ? 1 : 1 + (final - 1) * (t - u) / (1 - u);
    }

    // ---- drawing
    all() { this.drawInspector(); this.light(); }
    light() {
      const { el, s } = this, n = this.steps();
      this.pageKey = this.key();
      if (!this.typeOf(this.sel)) { this.sel = 'whole'; this.drawInspector(); }
      if (!this.step) this.step = Math.max(1, Math.round(n * 0.4));
      this.step = Math.min(this.step, n);
      this.fitStage();
      this.drawBoxes();
      this.drawLayers();
      this.drawTimeline();
      this.drawChecks();
      el.on.checked = s.on;
      el.step.max = n; el.step.value = this.step;
      el.until.value = Math.round(s.until * 100); el.end.value = Math.round(s.end * 100); el.feather.value = s.feather; el.brush.value = this.brush;
      el.stepOut.textContent = `${this.step} of ${n}`;
      el.untilOut.textContent = pct(s.until); el.endOut.textContent = pct(s.end); el.featherOut.textContent = `${s.feather} px`;
      el.model.textContent = info.model ? `Checkpoint: ${info.model}` : '';
      el.hint.textContent = this.hintText();
      this.root.querySelectorAll('[data-preset]').forEach((b) => { const [u, e] = PRESETS[b.dataset.preset]; b.classList.toggle('rc-sel', Math.abs(u - s.until) < 0.005 && Math.abs(e - s.end) < 0.005); });
      this.root.querySelectorAll('[data-tool]').forEach((b) => { b.classList.toggle('rc-sel', b.dataset.tool === this.tool); b.setAttribute('aria-pressed', b.dataset.tool === this.tool); });
      el.brushRow.hidden = !['brush', 'erase'].includes(this.tool);
      this.stage.dataset.tool = this.tool;
      this.root.querySelector('[data-do=undo]').disabled = !this.hist.length;
      const acc = app().querySelector(`#regional_canvas_${this.tab}`);
      if (acc) acc.classList.toggle('rcanvas-on', s.on && this.order().some((id) => this.used(this.layer(id))));
      this.sizeFields();
    }
    hintText() {
      const r = this.region(this.sel), [W, H] = this.dims();
      if (this.tool === 'brush') return r ? `Paint to add to ${r.name}. Pick another layer to paint that one.` : 'Paint on the frame to make a new region of any shape.';
      if (this.tool === 'erase') return r ? `Paint to remove from ${r.name}.` : 'Select a region first, then erase parts of it.';
      if (this.tool !== 'move') return 'Drag on the frame to draw, also over other regions.';
      return r ? `${r.name}: ${Math.round(r.w * W)} × ${Math.round(r.h * H)} px of ${W} × ${H}` : `${W} × ${H} px. Drag a region to move it, or its edges to resize.`;
    }
    fitStage() { // tall pictures: keep the frame within about 560 px of height
      const [W, H] = this.dims();
      this.stage.style.aspectRatio = `${W} / ${H}`;
      this.stage.style.maxWidth = `${Math.round(560 * W / H)}px`;
    }
    drawBoxes() {
      const scale = this.stage.clientWidth / this.dims()[0] || 0.4, at = (b) => `left:${b.x * 100}%;top:${b.y * 100}%;width:${b.w * 100}%;height:${b.h * 100}%`;
      const boxes = this.s.regions.map((r) => {
        if (r.hide) return '';
        const k = this.ease(r.id, 0), soft = (r.f ?? this.s.feather) * scale / 2 + (1 - k) * 12;
        const mask = r.shape === 'paint' ? `-webkit-mask:url(${maskUrl(r.m)}) 0 0/100% 100%;mask:url(${maskUrl(r.m)}) 0 0/100% 100%;` : '';
        const fill = `<i style="filter:blur(${soft}px)"><i style="${mask}opacity:${0.1 + 0.36 * k * (0.35 + 0.65 * r.s)}"></i></i>`;
        const handles = [[0, 0], [1, 0], [0, 1], [1, 1], [0.5, 0], [0.5, 1], [0, 0.5], [1, 0.5]].map(([a, b]) => `<u data-h="${a},${b}" style="left:${a * 100}%;top:${b * 100}%;cursor:${a === 0.5 ? 'ns' : b === 0.5 ? 'ew' : a === b ? 'nwse' : 'nesw'}-resize"></u>`).join('');
        return `<div class="rc-box rc-${r.shape}${r.id === this.sel ? ' rc-sel' : ''}" data-id="${r.id}" tabindex="0" role="button" aria-label="${esc(r.name)}: arrow keys move, Shift and arrow keys resize, Delete removes" style="--c:${COLORS[r.c]};${at(r)}">${fill}<b>${esc(r.name)}</b>${handles}</div>`;
      });
      const links = this.s.links.map((k) => {
        const of = k.of.map((id) => this.region(id)).filter((r) => r && !r.hide);
        if (k.hide || of.length < 2) return '';
        return `<div class="rc-link${k.id === this.sel ? ' rc-sel' : ''}" style="${at(linkBox(of, k.area))}"><b>${esc(k.name)}</b></div>`;
      });
      this.el.boxes.innerHTML = boxes.join('') + links.join('');
    }
    drawLayers() {
      const n = this.s.regions.length;
      this.el.layers.innerHTML = this.order().reverse().map((id) => {
        const l = this.layer(id), type = this.typeOf(id), i = this.s.regions.indexOf(l);
        const about = type === 'region' ? KINDS[l.kind] : type === 'link' ? 'Interaction' : '';
        const count = l.loras.length ? `${l.loras.length} LoRA${l.loras.length > 1 ? 's' : ''}` : '';
        const color = type === 'region' ? COLORS[l.c] : type === 'link' ? LINK : 'transparent';
        return `<div class="rc-layer${id === this.sel ? ' rc-sel' : ''}${l.hide ? ' rc-off' : ''}" data-id="${id}"><button type="button" class="rc-pick" data-do="pick" aria-pressed="${id === this.sel}"><span class="rc-dot" style="--c:${color}"></span><span class="rc-name">${esc(this.label(id))}</span><span class="rc-dim">${[about, count].filter(Boolean).join(', ')}</span></button>${type === 'region' ? `<button type="button" data-do="up" title="Bring forward: it takes the area it shares with regions behind" aria-label="Bring ${esc(l.name)} forward"${i === n - 1 ? ' disabled' : ''}>↑</button><button type="button" data-do="down" title="Send backward" aria-label="Send ${esc(l.name)} backward"${i === 0 ? ' disabled' : ''}>↓</button>` : ''}${type === 'region' || type === 'link' ? `<button type="button" data-do="hide" aria-label="${l.hide ? 'Show' : 'Hide'} ${esc(l.name)}">${l.hide ? 'Show' : 'Hide'}</button><button type="button" data-do="remove" aria-label="Remove ${esc(l.name)}">×</button>` : ''}</div>`;
      }).join('');
    }
    drawInspector() {
      const id = this.sel, type = this.typeOf(id), l = this.layer(id);
      if (!l) return;
      const area = (f, label, hint) => `<label>${label}<textarea data-f="${f}" placeholder="${esc(hint)}">${esc(l[f])}</textarea></label>`;
      const slide = (f, label, value, max, text, step = 5) => `<label>${label} <output>${text}</output><input type="range" data-f="${f}" min="0" max="${max}" step="${step}" value="${value}"></label>`;
      let h = '';
      if (type === 'whole') h += '<header><b>Whole picture</b></header><p class="rc-dim">LoRAs for all of it: light, day or night, style, a concept. Write the scene in the main prompt above, as usual. No region is needed.</p>';
      if (type === 'bg') h += `<header><b>Background</b></header><p class="rc-dim">Everything outside the regions.</p>${area('prompt', 'Prompt', 'castle hall, stone walls, candles')}`;
      if (type === 'region') {
        h += `<header><span class="rc-dot" style="--c:${COLORS[l.c]}"></span><input type="text" data-f="name" aria-label="Name" value="${esc(l.name)}"><select data-f="kind" aria-label="What it is">${options(KINDS, l.kind)}</select><button type="button" data-do="copy">Duplicate</button></header>`;
        h += area('prompt', 'Prompt', { person: 'who it is, hair, clothes, what they do', object: 'what it is, material, colour', area: 'what is in this area' }[l.kind]);
      }
      if (type === 'link') {
        h += `<header><span class="rc-dot" style="--c:${LINK}"></span><input type="text" data-f="name" aria-label="Name" value="${esc(l.name)}"></header><div class="rc-row" role="group" aria-label="Who or what takes part">${this.s.regions.map((r) => `<label class="rc-chip" style="--c:${COLORS[r.c]}"><input type="checkbox" data-member="${r.id}"${l.of.includes(r.id) ? ' checked' : ''}> ${esc(r.name)}</label>`).join('') || '<span class="rc-dim">Add two regions first.</span>'}</div>`;
        h += area('prompt', 'What they do together', 'hugging, faces close / holding a sword with both hands');
        h += `<div class="rc-two"><label>Where<select data-f="area">${options({ around: 'Around all of them', meet: 'Where they meet' }, l.area)}</select></label>${slide('s', 'Strength', Math.round(l.s * 100), 100, pct(l.s))}</div>`;
      }
      h += `<div class="rc-sub">LoRAs</div>${l.loras.map((x, j) => this.loraRow(x, j, id)).join('')}<div class="rc-row"><input type="text" data-f="add" list="rcanvas_loras_${this.tab}" placeholder="Add LoRA…" aria-label="Add a LoRA to ${esc(this.label(id))}" style="flex:1 1 150px;width:auto"></div>`;
      if (type === 'region') {
        h += `<div class="rc-sub">Position and size</div><div class="rc-nums">${[['x', 'Left'], ['y', 'Top'], ['w', 'Width'], ['h', 'Height']].map(([k, n]) => `<label>${n}<input type="number" data-px="${k}" min="0" step="8"></label>`).join('')}</div>
          <div class="rc-two"><label>Shape<select data-f="shape">${options({ box: 'Box', ellipse: 'Ellipse', ...(l.shape === 'paint' ? { paint: 'Painted' } : {}) }, l.shape)}</select></label>
          <label>Blend<select data-f="blend">${options({ '': 'Same as picture', soft: 'Soft', balanced: 'Balanced', strict: 'Strict' }, l.blend || '')}</select></label>
          ${slide('s', 'Prompt strength', Math.round(l.s * 100), 100, pct(l.s))}${slide('f', 'Edge softness', l.f ?? this.s.feather, 128, `${l.f ?? this.s.feather} px`, 4)}</div>`;
      }
      if (type !== 'whole') h += `<details${l.neg ? ' open' : ''}><summary>Negative prompt for this layer</summary>${area('neg', '', 'added to the main negative prompt')}</details>`;
      this.el.inspector.innerHTML = h;
      this.el.inspector.style.setProperty('--c', type === 'region' ? COLORS[l.c] : 'var(--rc-line)');
      this.sizeFields();
    }
    loraRow(x, j, id) {
      const to = this.order().filter((o) => o !== id).reverse().map((o) => `<option value="${o}">${esc(this.label(o))}</option>`).join('');
      return `<div class="rc-lora" data-j="${j}"><div class="rc-row rc-top"><span class="rc-lname${this.misfit(x.n) ? ' rc-bad' : ''}">${esc(x.n)}</span><button type="button" data-do="unlora" aria-label="Remove ${esc(x.n)}">×</button></div>
        <div class="rc-lgrid"><select data-l="r" aria-label="What ${esc(x.n)} is for">${options(ROLES, x.r)}</select><select data-l="move" aria-label="Move ${esc(x.n)} to another layer"><option value="">Move to…</option>${to}</select>
        <label>Weight <output>${x.w.toFixed(2)}</output><input type="range" data-l="w" min="${Math.min(0, x.w)}" max="${Math.max(1.5, x.w)}" step="0.05" value="${x.w}"></label>
        <label>Steps <span class="rc-row rc-steps"><input type="number" data-l="a" min="0" max="95" step="5" value="${Math.round(x.a * 100)}" aria-label="From, % of the steps"> to <input type="number" data-l="b" min="5" max="100" step="5" value="${Math.round(x.b * 100)}" aria-label="To, % of the steps"> %</span></label></div></div>`;
    }
    sizeFields() {
      const r = this.region(this.sel), [W, H] = this.dims();
      if (r) this.el.inspector.querySelectorAll('[data-px]').forEach((e) => { const k = e.dataset.px; if (e !== document.activeElement) e.value = Math.round(r[k] * (k === 'x' || k === 'w' ? W : H)); });
    }
    misfit(name) { const b = loraBase(name); return !!(b && info.model && b !== info.model); }
    drawTimeline() { // one row per layer prompt and LoRA: where in the steps it acts
      const now = ((this.step - 0.5) / this.steps()) * 100;
      const rows = [];
      this.order().reverse().forEach((id) => {
        const l = this.layer(id), type = this.typeOf(id);
        if (l.hide) return;
        const c = type === 'region' ? COLORS[l.c] : type === 'link' ? 'currentColor' : 'var(--rc-acc)', [u, e] = this.blendOf(id);
        const shape = (lo, hi, final) => { // strength over the steps, as a filled outline
          if (type === 'whole' || u >= 1) return `polygon(${lo * 100}% 0,${hi * 100}% 0,${hi * 100}% 100%,${lo * 100}% 100%)`;
          const y = (t) => (t <= u ? 0 : (1 - final) * (t - u) / (1 - u) * 100), k = clamp(u, lo, hi);
          return `polygon(${lo * 100}% ${y(lo)}%,${k * 100}% ${y(k)}%,${hi * 100}% ${y(hi)}%,${hi * 100}% 100%,${lo * 100}% 100%)`;
        };
        const row = (name, clip, cls) => rows.push(`<div class="rc-trow"><span class="${cls}" title="${esc(name)}">${esc(name)}</span><div class="rc-track"><i style="background:${c};clip-path:${clip}"></i><s style="left:${now}%"></s></div></div>`);
        if (type !== 'whole' && (l.prompt.trim() || (type === 'region' && !l.loras.length))) row(this.label(id), shape(0, 1, 0), '');
        l.loras.forEach((x) => row(`${this.label(id)}: ${x.n}`, shape(x.a, Math.max(x.b, x.a), e), 'rc-dim'));
      });
      this.el.timeline.innerHTML = rows.join('') || '<p class="rc-dim">Prompts and LoRAs show here, with the steps they act in.</p>';
    }
    drawChecks() {
      const out = [], s = this.s, [W, H] = this.dims(), warn = (t) => out.push([1, t]);
      const active = this.order().filter((id) => this.used(this.layer(id)));
      if (!active.length && !s.regions.length) out.push([0, 'Nothing here yet: the main prompt is used as usual.']);
      else if (!s.on) warn('Regional Canvas is off. Only the main prompt will be used.');
      else {
        if (info.model && !['SDXL', 'SD1', 'SD2'].includes(info.model)) warn(`${info.model} is not supported yet, so all layers will be skipped. Use an SDXL checkpoint.`);
        if (this.castOn()) warn('Marionette Cast is on and has characters with prompts. Regional Canvas pauses until you switch it off.');
        active.forEach((id) => this.layer(id).loras.forEach((x) => {
          const type = this.typeOf(id), home = ROLES[x.r][1], [name] = ROLES[x.r];
          if (this.misfit(x.n)) warn(`${x.n} was made for ${loraBase(x.n)}, but the checkpoint is ${info.model}.`);
          else if (info.loras.length && !info.loras.some((k) => k.name === x.n)) warn(`${x.n} is not in your LoRA folder.`);
          if (x.b <= x.a) warn(`${x.n} ends before it starts, so it never acts. Check its steps.`);
          if (home === 'whole' && type === 'region' && this.region(id).kind !== 'area') warn(`${x.n} (${name.toLowerCase()}) only changes ${this.label(id)}. Move it to Whole picture if all of it should change.`);
          if (home === 'region' && (type === 'whole' || type === 'bg')) warn(`${x.n} (${name.toLowerCase()}) acts on the ${type === 'whole' ? 'whole picture, so it can change every person' : 'background'}. Move it to a region to keep it on one.`);
        }));
        const shown = s.regions.filter((r) => !r.hide);
        shown.forEach((r, i) => {
          if (r.kind === 'person' && Math.min(r.w * W, r.h * H) < 192) warn(`${r.name} is small for a person. Below about 192 px, faces and hands may fall apart.`);
          shown.slice(i + 1).forEach((q) => {
            const a = Math.max(0, Math.min(r.x + r.w, q.x + q.w) - Math.max(r.x, q.x)) * Math.max(0, Math.min(r.y + r.h, q.y + q.h) - Math.max(r.y, q.y));
            const part = a / Math.min(r.w * r.h, q.w * q.h);
            if (part > 0.05 && r.shape === 'box' && q.shape === 'box' && !s.links.some((k) => !k.hide && this.used(k) && k.of.includes(r.id) && k.of.includes(q.id))) warn(`${r.name} and ${q.name} overlap by ${pct(part)}. ${q.name} is in front and takes that part. If they touch each other, add an interaction.`);
          });
        });
        s.links.filter((k) => !k.hide).forEach((k) => {
          if (k.of.filter((id) => this.region(id) && !this.region(id).hide).length < 2) warn(`${k.name} needs at least two visible regions.`);
          else if (!this.used(k)) warn(`${k.name} has no prompt and no LoRA, so it does nothing yet.`);
        });
        if (s.until >= 0.95) warn('Regions stay apart almost to the end. Seams may show at the edges.');
        if (!out.length) out.push([0, 'Everything looks fine.']);
        const n = active.filter((id) => id !== 'whole').length;
        out.push([0, `Still one model pass per step${n ? `, with ${n} extra prompt${n > 1 ? 's' : ''}. Each one adds some attention work.` : '.'}`]);
      }
      this.el.checks.innerHTML = out.map(([w, t]) => `<li${w ? ' class="rc-warn"' : ''}>${esc(t)}</li>`).join('');
    }
    drawLayouts() {
      const mine = Object.keys(saved());
      this.el.layouts.innerHTML = `<option value="">Start from a layout…</option>${Object.keys(LAYOUTS).map((n) => `<option value="b:${esc(n)}">${esc(n)}</option>`).join('')}${mine.length ? `<optgroup label="Saved">${mine.map((n) => `<option value="s:${esc(n)}">${esc(n)}</option>`).join('')}</optgroup><optgroup label="Delete a saved layout">${mine.map((n) => `<option value="d:${esc(n)}">Delete ${esc(n)}</option>`).join('')}</optgroup>` : ''}`;
    }
    infoChanged() {
      this.root.querySelector('datalist').innerHTML = info.loras.map((l) => `<option value="${esc(l.name)}">${esc(l.base)}</option>`).join('');
      this.el.inspector.querySelectorAll('.rc-lname').forEach((e) => e.classList.toggle('rc-bad', this.misfit(e.textContent)));
      this.light();
    }

    // ---- actions
    changed(inspector = true) { if (inspector) this.all(); else this.light(); this.push(); }
    begin() { if (!this.order().some((id) => this.used(this.layer(id))) && !this.s.regions.length) this.s.on = true; } // the first layer is asking for it
    make(kind, box, extra) {
      const used = this.s.regions.map((r) => r.c), names = this.s.regions.map((r) => r.name);
      let n = 1;
      while (names.includes(`${KINDS[kind]} ${n}`)) n += 1;
      return { id: uid(), name: `${KINDS[kind]} ${n}`, kind, c: Math.max(0, COLORS.findIndex((_, i) => !used.includes(i))), shape: 'box', ...box, prompt: '', neg: '', s: 1, loras: [], ...extra };
    }
    full() { if (this.s.regions.length < MAX) return false; this.el.hint.textContent = `Up to ${MAX} regions.`; return true; }
    add(kind) {
      if (kind === 'link') {
        const sel = this.region(this.sel), R2 = this.s.regions, of = sel ? [sel.id, ...R2.filter((r) => r !== sel).slice(-1).map((r) => r.id)] : R2.slice(-2).map((r) => r.id);
        if (R2.length < 2) { this.el.hint.textContent = 'Add two regions first, then say what they do together.'; return; }
        if (this.s.links.length >= MAX_LINKS) return;
        this.save();
        const k = { id: uid(), name: `Interaction ${this.s.links.length + 1}`, of, area: 'around', prompt: '', neg: '', s: 0.5, loras: [] };
        this.s.links.push(k);
        this.sel = k.id;
      } else {
        if (this.full()) return;
        this.save(); this.begin();
        const n = this.s.regions.length, size = { person: [0.34, 0.86], object: [0.26, 0.26], area: [0.6, 0.35] }[kind], x = clamp(0.06 + (n % 3) * 0.28, 0, 1 - size[0]);
        const r = this.make(kind, { x, y: clamp(kind === 'object' ? 0.4 : 0.1, 0, 1 - size[1]), w: size[0], h: size[1] });
        this.s.regions.push(r);
        this.sel = r.id;
      }
      this.changed();
    }
    applyLayout(name) {
      const [list, link] = LAYOUTS[name], old = this.s.regions;
      this.save(); this.begin();
      this.s.regions = []; this.s.links = [];
      list.forEach((b, i) => { // what was written for region 1, 2... stays with it
        const o = old[i], fresh = this.make(b.kind, { x: b.x, y: b.y, w: b.w, h: b.h }, { shape: b.shape || 'box' });
        this.s.regions.push(o && this.used(o) ? { ...o, x: b.x, y: b.y, w: b.w, h: b.h, shape: b.shape || 'box', m: undefined } : fresh);
      });
      if (link) this.s.links = [{ id: uid(), name: 'Interaction 1', of: link.of.map((i) => this.s.regions[i].id), area: link.area, prompt: '', neg: '', s: 0.5, loras: [] }];
      this.sel = this.s.regions[0].id;
      this.tool = 'move';
      this.changed();
    }
    backdrop() {
      const cur = this.stage.querySelector('img'), btn = this.root.querySelector('[data-do=backdrop]');
      if (cur) { cur.remove(); btn.textContent = 'Show last image'; return; }
      const src = [...app().querySelectorAll(`#${this.tab}_gallery img`)].find((i) => i.src);
      if (!src) { this.el.hint.textContent = 'No image in the gallery yet.'; return; }
      const img = document.createElement('img');
      img.alt = ''; img.src = src.src;
      this.stage.prepend(img);
      btn.textContent = 'Hide image';
    }
    addLora(input) {
      const hit = info.loras.find((l) => l.name.toLowerCase() === input.value.trim().toLowerCase()), l = this.layer(this.sel);
      if (!hit || l.loras.some((x) => x.n === hit.name)) return;
      this.save(); this.begin();
      const type = this.typeOf(this.sel), guess = GUESS.find(([re]) => re.test(words(hit.name)));
      const r = guess ? guess[1] : type === 'whole' ? 'style' : type === 'bg' ? 'scene' : type === 'link' ? 'pose' : { person: 'character', object: 'object', area: 'scene' }[l.kind];
      l.loras.push({ n: hit.name, w: 0.8, r, a: ROLES[r][2], b: ROLES[r][3] });
      this.changed();
    }
    nudge(r, box) { // keeps a region inside the picture
      const w = clamp(num(box.w, r.w), 0.02, 1), h = clamp(num(box.h, r.h), 0.02, 1);
      Object.assign(r, { w, h, x: clamp(num(box.x, r.x), 0, 1 - w), y: clamp(num(box.y, r.y), 0, 1 - h) });
    }

    bind() { this.bindStage(); this.bindPanel(); }

    bindStage() {
      const { stage } = this, min = 0.03;
      const at = (e) => { const b = stage.getBoundingClientRect(); return [clamp((e.clientX - b.left) / b.width, 0, 1), clamp((e.clientY - b.top) / b.height, 0, 1)]; };
      let d = null;
      const stamp = (x, y) => { // a round brush along the way from the last point
        const [W, H] = this.dims(), rx = this.brush / 100 * Math.min(1, H / W) * GRID, ry = this.brush / 100 * Math.min(1, W / H) * GRID, v = this.tool === 'brush' ? 1 : 0;
        const n = Math.max(1, Math.ceil(Math.hypot(x - d.px, y - d.py) * GRID));
        for (let k = 0; k <= n; k += 1) {
          const cx = (d.px + (x - d.px) * k / n) * GRID, cy = (d.py + (y - d.py) * k / n) * GRID;
          for (let j = Math.max(0, Math.floor(cy - ry)); j <= Math.min(GRID - 1, Math.ceil(cy + ry)); j += 1) for (let i = Math.max(0, Math.floor(cx - rx)); i <= Math.min(GRID - 1, Math.ceil(cx + rx)); i += 1) if (((i + 0.5 - cx) / Math.max(rx, 0.5)) ** 2 + ((j + 0.5 - cy) / Math.max(ry, 0.5)) ** 2 <= 1) d.grid[j * GRID + i] = v;
        }
        d.px = x; d.py = y;
        const c = crop(d.grid), r = this.region(d.id);
        if (c) Object.assign(r, c, { shape: 'paint' });
        d.empty = !c;
      };
      stage.addEventListener('pointerdown', (e) => {
        if (e.button || d) return;
        const [x, y] = at(e), was = this.snap(), on = this.s.on, hit = e.target.closest('.rc-box'), h = e.target.closest('u');
        if (this.tool === 'brush' || this.tool === 'erase') {
          let r = this.region(this.sel);
          if (!r && this.tool === 'erase') return;
          if (!r) {
            if (this.full()) return;
            this.begin();
            r = this.make('person', { x, y, w: min, h: min });
            this.s.regions.push(r);
            this.sel = r.id;
            d = { m: 'paint', id: r.id, grid: new Uint8Array(GRID * GRID), px: x, py: y, was, on };
          } else d = { m: 'paint', id: r.id, grid: rasterize(r), px: x, py: y, was, on };
          stamp(x, y);
          this.all();
        } else if (h || (this.tool === 'move' && hit)) {
          const r = this.region(hit.dataset.id);
          d = { m: h ? 'size' : 'move', r, x, y, o: { ...r }, h: h && h.dataset.h.split(',').map(Number), was, on };
          if (this.sel !== r.id) { this.sel = r.id; this.all(); }
        } else if (!this.full()) d = { m: 'new', x, y, was, on };
        if (d) { stage.setPointerCapture(e.pointerId); e.preventDefault(); }
      });
      stage.addEventListener('pointermove', (e) => {
        if (!d) return;
        const [x, y] = at(e);
        if (d.m === 'paint') stamp(x, y);
        else if (d.m === 'new') {
          const w = Math.abs(x - d.x), h = Math.abs(y - d.y);
          if (!d.made) {
            if (w < min || h < min) return;
            d.made = true;
            this.begin();
            const r = this.make('person', { x, y, w, h }, { shape: this.tool === 'ellipse' ? 'ellipse' : 'box' });
            this.s.regions.push(r);
            this.sel = r.id;
            this.drawInspector();
          }
          Object.assign(this.region(this.sel), { x: Math.min(x, d.x), y: Math.min(y, d.y), w: Math.max(w, 0.02), h: Math.max(h, 0.02) });
        } else {
          const { r, o } = d, dx = x - d.x, dy = y - d.y;
          if (d.m === 'move') this.nudge(r, { x: o.x + dx, y: o.y + dy });
          else {
            const [a, b] = d.h;
            if (a === 1) r.w = clamp(o.w + dx, min, 1 - o.x);
            if (a === 0) { r.x = clamp(o.x + dx, 0, Math.max(0, o.x + o.w - min)); r.w = o.x + o.w - r.x; }
            if (b === 1) r.h = clamp(o.h + dy, min, 1 - o.y);
            if (b === 0) { r.y = clamp(o.y + dy, 0, Math.max(0, o.y + o.h - min)); r.h = o.y + o.h - r.y; }
          }
        }
        this.light();
      });
      const drop = () => {
        if (!d) return;
        const { was, empty, id, m } = d;
        d = null;
        if (empty) this.removeLayer(id); // everything erased
        if (m === 'new' && this.tool !== 'move') this.tool = 'move';
        if (was !== this.snap()) { this.save(was); this.changed(); } else this.light();
      };
      stage.addEventListener('pointerup', drop);
      stage.addEventListener('pointercancel', drop);
      stage.addEventListener('keydown', (e) => {
        const box = e.target.closest('.rc-box');
        if (!box) return;
        const go = { ArrowLeft: [-0.01, 0], ArrowRight: [0.01, 0], ArrowUp: [0, -0.01], ArrowDown: [0, 0.01] }[e.key], r = this.region(box.dataset.id);
        if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); this.sel = r.id; this.all(); } else if (go || e.key === 'Delete') {
          e.preventDefault(); e.stopPropagation(); // the gallery listens to arrow keys too
          this.save();
          if (!go) this.removeLayer(r.id);
          else if (e.shiftKey) this.nudge(r, { w: Math.min(1 - r.x, r.w + go[0]), h: Math.min(1 - r.y, r.h + go[1]) });
          else this.nudge(r, { x: r.x + go[0], y: r.y + go[1] });
          if (go) this.sel = r.id;
          this.changed();
        } else return;
        const next = stage.querySelector(`[data-id="${this.sel}"]`);
        if (next) next.focus();
      });
    }
    removeLayer(id) {
      this.s.regions = this.s.regions.filter((r) => r.id !== id);
      this.s.links = this.s.links.filter((k) => k.id !== id).map((k) => ({ ...k, of: k.of.filter((m) => m !== id) }));
      if (this.sel === id) this.sel = this.s.regions.length ? this.s.regions[this.s.regions.length - 1].id : 'whole';
    }

    bindPanel() {
      const { root, el } = this, ins = el.inspector;
      root.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (!b) return;
        const { do: act, tool, preset, add } = b.dataset, row = b.closest('.rc-layer'), id = row ? row.dataset.id : this.sel, l = this.layer(id), rs = this.s.regions;
        if (tool) { this.tool = tool; this.light(); } else if (add) this.add(add);
        else if (preset) { this.save(); [this.s.until, this.s.end] = PRESETS[preset]; this.changed(); } else if (act === 'pick') { this.sel = id; this.all(); } else if (act === 'backdrop') this.backdrop();
        else if (act === 'undo') { if (this.hist.length) { this.s = { ...clean(JSON.parse(this.hist.pop())), on: this.s.on }; this.changed(); } } else if (act === 'save') { el.saving.hidden = false; el.saveName.focus(); } else if (act === 'saveNo') el.saving.hidden = true;
        else if (act === 'saveOk') {
          const name = el.saveName.value.trim();
          if (!name) return;
          if (!store({ ...saved(), [name]: { ...this.s, on: true } })) { el.hint.textContent = 'This browser does not allow saving.'; return; }
          el.saving.hidden = true; el.saveName.value = '';
          this.drawLayouts();
          el.hint.textContent = `Saved as ${name}.`;
        } else if (act) {
          if (act === 'copy' && this.full()) return;
          this.save();
          if (act === 'clear') { const { on, until, end, feather } = this.s; this.s = { ...blank(), on, until, end, feather }; }
          if (act === 'remove') this.removeLayer(id);
          if (act === 'hide') { if (l.hide) delete l.hide; else l.hide = true; }
          if (act === 'up' || act === 'down') { const i = rs.indexOf(l), j = i + (act === 'up' ? 1 : -1); if (rs[j]) [rs[i], rs[j]] = [rs[j], rs[i]]; }
          if (act === 'copy') { const r = this.make(l.kind, {}, {}), n = { ...JSON.parse(JSON.stringify(l)), id: r.id, name: r.name, c: r.c }; this.nudge(n, { x: l.x + 0.05, y: l.y + 0.03 }); rs.push(n); this.sel = n.id; }
          if (act === 'unlora') l.loras.splice(+b.closest('.rc-lora').dataset.j, 1);
          this.changed();
        }
      });
      // One undo step per field visited, not per letter.
      root.addEventListener('focusin', (e) => { this.before = e.target.closest('input, textarea, select') ? this.snap() : null; });
      const edited = () => { if (this.before && this.before !== this.snap()) { this.save(this.before); this.before = null; } };
      ins.addEventListener('input', (e) => {
        const t = e.target, { f, px } = t.dataset, lk = t.dataset.l, l = this.layer(this.sel), type = this.typeOf(this.sel);
        if (f === 'add') { // choosing from the list fires "input" with the whole name; typing waits for Enter
          if (e.inputType === 'insertReplacementText' || !e.inputType) this.addLora(t);
          return;
        }
        if (t.tagName === 'SELECT' || t.type === 'checkbox') return; // handled on change
        if (px) {
          const [W, H] = this.dims();
          if (t.value === '') return;
          const v = +t.value / (px === 'x' || px === 'w' ? W : H);
          this.nudge(l, { [px]: v });
        } else if (lk) {
          const x = l.loras[+t.closest('.rc-lora').dataset.j];
          if (t.value === '') return;
          if (lk === 'w') { x.w = +t.value; t.parentElement.querySelector('output').textContent = x.w.toFixed(2); } else x[lk] = clamp(+t.value / 100, 0, 1);
        } else if (f === 's') { l.s = +t.value / 100; t.parentElement.querySelector('output').textContent = pct(l.s); } else if (f === 'f') { l.f = +t.value; t.parentElement.querySelector('output').textContent = `${l.f} px`; } else if (f) l[f] = t.value;
        if (type) { edited(); this.changed(false); }
      });
      ins.addEventListener('change', (e) => {
        const t = e.target, { f, member } = t.dataset, lk = t.dataset.l, l = this.layer(this.sel);
        if (f === 'add') { this.addLora(t); return; }
        if (t.dataset.px) { t.blur(); this.sizeFields(); return; }
        if (member) { l.of = t.checked ? [...l.of, member] : l.of.filter((m) => m !== member); edited(); this.changed(false); return; }
        if (t.tagName !== 'SELECT') return;
        if (lk) {
          const j = +t.closest('.rc-lora').dataset.j, x = l.loras[j];
          if (lk === 'r') { x.r = t.value; [, , x.a, x.b] = ROLES[x.r]; } // its usual steps, free to change after
          if (lk === 'move' && t.value) { const to = this.layer(t.value); l.loras.splice(j, 1); if (!to.loras.some((y) => y.n === x.n)) to.loras.push(x); this.sel = t.value; }
        } else if (f === 'blend') { if (t.value) l.blend = t.value; else delete l.blend; } else if (f === 'shape') { l.shape = t.value; if (l.shape !== 'paint') delete l.m; } else if (f) l[f] = t.value;
        edited();
        this.changed();
      });
      ['until', 'end', 'feather'].forEach((k) => el[k].addEventListener('input', () => { this.s[k] = k === 'feather' ? +el[k].value : el[k].value / 100; edited(); this.changed(false); }));
      el.feather.addEventListener('change', () => this.drawInspector());
      el.step.addEventListener('input', () => { this.step = +el.step.value; this.light(); });
      el.brush.addEventListener('input', () => { this.brush = +el.brush.value; });
      el.on.addEventListener('change', () => { this.s.on = el.on.checked; this.changed(false); });
      el.saveName.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); root.querySelector('[data-do=saveOk]').click(); } });
      el.layouts.addEventListener('change', () => {
        const v = el.layouts.value, name = v.slice(2), all = saved();
        if (v[0] === 'b') this.applyLayout(name);
        if (v[0] === 's' && all[name]) { this.save(); this.s = clean(all[name]); this.sel = this.s.regions.length ? this.s.regions[0].id : 'whole'; this.changed(); }
        if (v[0] === 'd') { delete all[name]; store(all); }
        this.drawLayouts();
      });
      this.drawLayouts();
      root.addEventListener('pointerenter', () => loadInfo(false));
    }
  }

  // Gradio 4+ only mounts an accordion's content once it is opened, and may
  // mount it again later, so look for the panels instead of waiting for one event.
  setInterval(() => {
    app().querySelectorAll('.rcanvas[data-tab]').forEach((root) => {
      if (panels.has(root) || !app().querySelector(`#regional_canvas_state_${root.dataset.tab}`)) return;
      panels.set(root, new Panel(root));
      loadInfo(true);
    });
    panels.forEach((p, root) => {
      if (!root.isConnected) { p.resize.disconnect(); panels.delete(root); } else p.poll();
    });
  }, 400);

  window.RegionalCanvas = { panels, refresh: () => loadInfo(true) };
}());
