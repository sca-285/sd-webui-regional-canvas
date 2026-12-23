// Regional Canvas panel. Loaded by the WebUI from javascript/.
// Everything the generation needs is written as JSON into the hidden textbox
// #regional_canvas_state_<tab>; PNG info and presets come back the same way.
(function () {
  if (window.RegionalCanvas) return;

  const COLORS = ['#ff8a70', '#45d1bd', '#ffd257', '#b9a2ff', '#8fd16a', '#6fb8ff', '#ff9bd0', '#c9c2b4'];
  const MAX = COLORS.length;
  const PRESETS = { Soft: [0.55, 0.2], Balanced: [0.75, 0.35], Strict: [0.95, 0.7] };
  const LAYOUTS = {
    '2 side by side': [[0.03, 0.05, 0.45, 0.93], [0.52, 0.05, 0.45, 0.93]],
    '3 side by side': [[0.02, 0.05, 0.31, 0.93], [0.345, 0.05, 0.31, 0.93], [0.67, 0.05, 0.31, 0.93]],
    'Top / bottom': [[0.03, 0.03, 0.94, 0.45], [0.03, 0.52, 0.94, 0.45]],
  };
  const app = () => (typeof gradioApp === 'function' ? gradioApp() : document);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const num = (v, d) => (Number.isFinite(+v) && v !== null && v !== '' ? +v : d);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
  const r4 = (v) => Math.round(v * 1e4) / 1e4;
  const blank = () => ({ on: false, until: 0.75, end: 0.35, feather: 24, regions: [] });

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

  function clean(s) {
    const o = blank();
    if (!s || typeof s !== 'object') return o;
    o.on = !!s.on;
    o.until = clamp(num(s.until, o.until), 0, 1);
    o.end = clamp(num(s.end, o.end), 0, 1);
    o.feather = clamp(num(s.feather, o.feather), 0, 256);
    o.regions = (Array.isArray(s.regions) ? s.regions : []).slice(0, MAX).filter((r) => r && typeof r === 'object').map((r, i) => {
      const x = clamp(num(r.x, 0), 0, 0.98), y = clamp(num(r.y, 0), 0, 0.98);
      return {
        name: String(r.name || `Region ${i + 1}`), c: Number.isInteger(r.c) ? ((r.c % MAX) + MAX) % MAX : i,
        x, y, w: clamp(num(r.w, 0.3), 0.02, 1 - x), h: clamp(num(r.h, 0.3), 0.02, 1 - y),
        prompt: String(r.prompt || ''),
        loras: (Array.isArray(r.loras) ? r.loras : []).filter((l) => l && l.n).map((l) => ({ n: String(l.n), w: num(l.w, 1) })),
      };
    });
    return o;
  }

  class Panel {
    constructor(root) {
      this.root = root;
      this.tab = root.dataset.tab;
      this.s = blank();
      this.sel = 0;
      this.step = 0;
      this.hist = [];
      this.written = null;
      this.sizeKey = '';
      root.innerHTML = `
        <div class="rc-row rc-top"><label class="rc-row"><input type="checkbox" data-k="on"> <b>Enable</b></label><span class="rc-dim" data-k="model"></span></div>
        <div class="rc-grid"><div>
          <div class="rc-row" data-k="tools">${Object.keys(LAYOUTS).map((n) => `<button type="button" data-layout="${n}">${n}</button>`).join('')}<button type="button" data-do="undo">Undo</button><button type="button" data-do="clear">Clear</button></div>
          <div class="rc-frame"><div class="rc-stage" aria-label="Picture frame. Drag on an empty spot to add a region"><div data-k="boxes"></div></div></div>
          <div class="rc-row rc-top"><span class="rc-dim" data-k="size"></span><span class="rc-row"><button type="button" data-do="backdrop">Show last image</button></span></div>
        </div><div>
          <div data-k="cards"></div>
          <div class="rc-dim">The main prompt leads every region and fills everything outside them.</div>
        </div></div>
        <div class="rc-part"><div class="rc-row"><b>Blend back into one image</b>${Object.keys(PRESETS).map((n) => `<button type="button" data-preset="${n}">${n}</button>`).join('')}</div>
          <svg data-k="curve" role="img" aria-label="Region strength over the sampling steps"></svg>
          <label>Preview step <output data-k="stepOut"></output><input type="range" data-k="step" min="1"></label>
          <details><summary>Advanced</summary><div class="rc-two">
            <label>Regions apart until <output data-k="untilOut"></output><input type="range" data-k="until" min="0" max="100" step="5"></label>
            <label>Region LoRAs at the last step <output data-k="endOut"></output><input type="range" data-k="end" min="0" max="100" step="5"></label>
            <label>Edge softness <output data-k="featherOut"></output><input type="range" data-k="feather" min="0" max="128" step="4"></label>
          </div></details></div>
        <div class="rc-part"><b>Checks before you generate</b><ul data-k="checks" aria-live="polite"></ul></div>
        <datalist id="rcanvas_loras_${this.tab}"></datalist>`;
      this.el = {};
      root.querySelectorAll('[data-k]').forEach((e) => { this.el[e.dataset.k] = e; });
      this.stage = root.querySelector('.rc-stage');
      this.bind();
      this.resize = new ResizeObserver(() => {
        root.classList.toggle('rc-narrow', root.clientWidth < 640);
        this.fitStage();
        this.drawCurve();
      });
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
      if (v && v.on === false && !v.regions) this.s.on = false; // PNG info without regions: off, drawing kept
      else this.s = clean(v);
      this.sel = clamp(this.sel, 0, Math.max(0, this.s.regions.length - 1));
      return true;
    }
    push() {
      const el = this.box();
      const { on, until, end, feather, regions } = this.s;
      const text = JSON.stringify({ on, until, end, feather, regions: regions.map((r) => ({ ...r, x: r4(r.x), y: r4(r.y), w: r4(r.w), h: r4(r.h) })) });
      if (!el || text === el.value) return;
      this.written = text;
      el.value = text;
      if (typeof updateInput === 'function') updateInput(el);
      else el.dispatchEvent(new Event('input', { bubbles: true }));
    }
    save() {
      this.hist.push(JSON.stringify(this.s.regions));
      if (this.hist.length > 50) this.hist.shift();
    }

    // ---- the page around the panel
    field(id, fallback) {
      const el = app().querySelector(`#${this.tab}_${id} input[type=number]`) || app().querySelector(`#${this.tab}_${id} input`);
      const v = el ? parseInt(el.value, 10) : NaN;
      return v > 0 ? v : fallback;
    }
    dims() { return [this.field('width', 1024), this.field('height', 1024)]; }
    steps() { return clamp(this.field('steps', 28), 2, 1000); }
    poll() { // PNG info, "Send to", and the size and steps sliders have no event of their own
      const pulled = this.pull();
      const key = `${this.dims()}|${this.steps()}|${this.castOn()}`;
      if (pulled) this.all();
      else if (key !== this.sizeKey) this.light();
    }
    castOn() { // Marionette Cast splits the attention too: only one can run
      const on = app().querySelector(`#marionette_cast_on_${this.tab} input`);
      const st = app().querySelector(`#rigged_pose_state_${this.tab} textarea`);
      if (!on || !on.checked || !st) return false;
      try { return ((JSON.parse(st.value).cast || {}).characters || []).some((c) => (c.prompt || '').trim()); } catch (e) { return false; }
    }

    // ---- drawing
    ease(final) {
      const t = this.step / this.steps(), u = this.s.until;
      return t <= u || u >= 1 ? 1 : 1 + (final - 1) * (t - u) / (1 - u);
    }
    all() { this.drawCards(); this.light(); }
    light() {
      const [W, H] = this.dims(), n = this.steps();
      this.sizeKey = `${W},${H}|${n}|${this.castOn()}`;
      if (!this.step) this.step = Math.max(1, Math.round(n * 0.4));
      this.step = Math.min(this.step, n);
      this.fitStage();
      this.drawBoxes();
      this.drawCurve();
      this.drawChecks();
      const { el, s } = this;
      el.on.checked = s.on;
      el.step.max = n; el.step.value = this.step;
      el.until.value = Math.round(s.until * 100); el.end.value = Math.round(s.end * 100); el.feather.value = s.feather;
      el.stepOut.textContent = `${this.step} of ${n}`;
      el.untilOut.textContent = `${Math.round(s.until * 100)}%`; el.endOut.textContent = `${Math.round(s.end * 100)}%`; el.featherOut.textContent = `${s.feather} px`;
      el.model.textContent = info.model ? `Checkpoint: ${info.model}` : '';
      const r = s.regions[this.sel];
      el.size.textContent = r ? `${r.name}: ${Math.round(r.w * W)} × ${Math.round(r.h * H)} px of ${W} × ${H}` : `${W} × ${H}. Drag on the frame to add a region.`;
      this.root.querySelectorAll('[data-preset]').forEach((b) => {
        const [u, e] = PRESETS[b.dataset.preset];
        b.classList.toggle('rc-sel', Math.abs(u - s.until) < 0.005 && Math.abs(e - s.end) < 0.005);
      });
      this.root.querySelector('[data-do=undo]').disabled = !this.hist.length;
      const acc = app().querySelector(`#regional_canvas_${this.tab}`);
      if (acc) acc.classList.toggle('rcanvas-on', s.on && s.regions.length > 0);
      this.loraNow();
    }
    fitStage() { // tall pictures: keep the frame within about 560 px of height
      const [W, H] = this.dims();
      this.stage.style.aspectRatio = `${W} / ${H}`;
      this.stage.style.maxWidth = `${Math.round(560 * W / H)}px`;
    }
    drawBoxes() {
      const k = this.ease(0), scale = this.stage.clientWidth / this.dims()[0] || 0.4;
      this.el.boxes.innerHTML = this.s.regions.map((r, i) => `<div class="rc-box${i === this.sel ? ' rc-sel' : ''}" data-i="${i}" tabindex="0" role="button" aria-label="${esc(r.name)}: arrow keys move, Delete removes" style="--c:${COLORS[r.c]};left:${r.x * 100}%;top:${r.y * 100}%;width:${r.w * 100}%;height:${r.h * 100}%"><i style="opacity:${0.08 + 0.34 * k};filter:blur(${this.s.feather * scale / 2 + (1 - k) * 12}px)"></i><b>${esc(r.name)}</b>${[[0, 0], [1, 0], [0, 1], [1, 1]].map(([a, b]) => `<u data-h="${a}${b}" style="left:${a * 100}%;top:${b * 100}%;cursor:${a === b ? 'nwse' : 'nesw'}-resize"></u>`).join('')}</div>`).join('');
    }
    drawCards() {
      this.el.cards.innerHTML = this.s.regions.map((r, i) => `<div class="rc-card${i === this.sel ? ' rc-sel' : ''}" data-i="${i}" style="--c:${COLORS[r.c]}">
        <header><span class="rc-dot"></span><input type="text" data-f="name" aria-label="Region name" value="${esc(r.name)}"><button type="button" data-do="front"${i === this.s.regions.length - 1 ? ' disabled' : ''} title="Takes the area it shares with other regions">To front</button><button type="button" data-do="remove">Remove</button></header>
        <textarea data-f="prompt" aria-label="Prompt for ${esc(r.name)}" placeholder="What is in this region?">${esc(r.prompt)}</textarea>
        ${r.loras.map((l, j) => `<div class="rc-lora" data-j="${j}"><span${this.misfit(l.n) ? ' class="rc-bad"' : ''}>${esc(l.n)}</span><input type="range" data-f="weight" min="0" max="${Math.max(1.5, l.w)}" step="0.05" value="${l.w}" aria-label="${esc(l.n)} weight"><output>${l.w.toFixed(2)}</output><button type="button" data-do="unlora" aria-label="Remove ${esc(l.n)}">×</button></div>`).join('')}
        <div class="rc-row"><input type="text" data-f="add" list="rcanvas_loras_${this.tab}" placeholder="Add LoRA…" aria-label="Add a LoRA to ${esc(r.name)}" style="flex:1 1 150px"><span class="rc-dim" data-now></span></div></div>`).join('')
        || '<div class="rc-card rc-dim">No regions yet. Drag on the frame to draw one, or start from a layout above it.</div>';
    }
    loraNow() {
      const k = this.ease(this.s.end);
      this.el.cards.querySelectorAll('[data-now]').forEach((e, i) => {
        const r = this.s.regions[i];
        e.textContent = r && r.loras.length ? `LoRA at step ${this.step}: ${Math.round(k * 100)}%` : '';
      });
    }
    misfit(name) { const b = loraBase(name); return !!(b && info.model && b !== info.model); }
    drawCurve() {
      const svg = this.el.curve, W = svg.clientWidth;
      if (!W) return;
      const s = this.s, x = (t) => 6 + t * (W - 12), y = (k) => 76 - k * 62, u = s.until, t = this.step / this.steps();
      svg.setAttribute('viewBox', `0 0 ${W} 100`);
      svg.innerHTML = `<path d="M${x(0)} ${y(0)}V${y(1)}H${x(u)}L${x(1)} ${y(u < 1 ? 0 : 1)}V${y(0)}Z" fill="var(--rc-acc)" opacity=".2"/><path d="M${x(0)} ${y(1)}H${x(u)}L${x(1)} ${y(u < 1 ? 0 : 1)}" fill="none" stroke="var(--rc-acc)" stroke-width="3"/><path d="M${x(u)} ${y(1)}L${x(1)} ${y(u < 1 ? s.end : 1)}" fill="none" stroke="currentColor" stroke-width="2.5" stroke-dasharray="6 5"/><path d="M${x(0)} ${y(0)}H${x(1)}" stroke="var(--rc-line)"/><path d="M${x(t)} 6V${y(0)}" stroke="currentColor" stroke-width="2"/><circle cx="${x(t)}" cy="${y(this.ease(0))}" r="5" fill="var(--rc-acc)"/><text x="6" y="95">Step 1</text><text x="${W - 6}" y="95" text-anchor="end">Solid: region prompts. Dashed: LoRAs</text>`;
    }
    drawChecks() {
      const out = [], s = this.s, R = s.regions, [W, H] = this.dims(), warn = (t) => out.push([1, t]);
      if (!R.length) out.push([0, 'No regions: the main prompt is used as usual.']);
      else if (!s.on) warn('Regional Canvas is off. Only the main prompt will be used.');
      if (s.on && R.length) {
        if (info.model && !['SDXL', 'SD1', 'SD2'].includes(info.model)) warn(`${info.model} is not supported yet, so regions will be skipped. Use an SDXL checkpoint.`);
        if (this.castOn()) warn('Marionette Cast is on and has characters with prompts. Regions pause until you switch it off.');
        R.forEach((r, i) => {
          if (!r.prompt.trim() && !r.loras.length) warn(`${r.name} has no prompt and no LoRA, so it will be skipped.`);
          if (Math.min(r.w * W, r.h * H) < 192) warn(`${r.name} is small. Below about 192 px a region may not hold a full figure.`);
          r.loras.forEach((l) => {
            if (this.misfit(l.n)) warn(`${l.n} was made for ${loraBase(l.n)}, but the checkpoint is ${info.model}.`);
            else if (info.loras.length && !info.loras.some((k) => k.name === l.n)) warn(`${l.n} is not in your LoRA folder.`);
          });
          R.slice(i + 1).forEach((q) => {
            const a = Math.max(0, Math.min(r.x + r.w, q.x + q.w) - Math.max(r.x, q.x)) * Math.max(0, Math.min(r.y + r.h, q.y + q.h) - Math.max(r.y, q.y));
            const part = a / Math.min(r.w * r.h, q.w * q.h);
            if (part > 0.05) warn(`${r.name} and ${q.name} overlap by ${Math.round(part * 100)}%. ${q.name} is in front and takes the shared area.`);
          });
        });
        if (s.until >= 0.95) warn('Regions stay apart almost to the end. Seams may show at the edges.');
        if (!out.length) out.push([0, 'Everything looks fine.']);
        out.push([0, `${R.length} region${R.length > 1 ? 's' : ''}, still one model pass per step. Each region adds some attention work.`]);
      }
      this.el.checks.innerHTML = out.map(([w, t]) => `<li${w ? ' class="rc-warn"' : ''}>${esc(t)}</li>`).join('');
    }
    infoChanged() {
      const list = this.root.querySelector('datalist');
      list.innerHTML = info.loras.map((l) => `<option value="${esc(l.name)}">${esc(l.base)}</option>`).join('');
      this.el.cards.querySelectorAll('.rc-lora > span').forEach((e) => e.classList.toggle('rc-bad', this.misfit(e.textContent)));
      this.light();
    }

    // ---- actions
    changed(cards = true) { if (cards) this.all(); else this.light(); this.push(); }
    freeColor() { const used = this.s.regions.map((r) => r.c); return Math.max(0, COLORS.findIndex((_, i) => !used.includes(i))); }
    make(x, y, w, h) {
      const used = this.s.regions.map((r) => r.name);
      let n = this.s.regions.length + 1;
      while (used.includes(`Region ${n}`)) n += 1;
      return { name: `Region ${n}`, c: this.freeColor(), x, y, w, h, prompt: '', loras: [] };
    }
    added() { if (!this.s.regions.length) this.s.on = true; } // drawing the first region is asking for it
    layout(name) {
      this.save();
      const old = this.s.regions;
      this.added();
      this.s.regions = old.slice(0, LAYOUTS[name].length);
      LAYOUTS[name].forEach(([x, y, w, h], i) => {
        if (old[i]) Object.assign(old[i], { x, y, w, h });
        else this.s.regions.push(this.make(x, y, w, h));
      });
      this.sel = 0;
      this.changed();
    }
    backdrop() {
      const cur = this.stage.querySelector('img'), btn = this.root.querySelector('[data-do=backdrop]');
      if (cur) { cur.remove(); btn.textContent = 'Show last image'; return; }
      const src = [...app().querySelectorAll(`#${this.tab}_gallery img`)].find((i) => i.src);
      if (!src) { this.el.size.textContent = 'No image in the gallery yet.'; return; }
      const img = document.createElement('img');
      img.alt = ''; img.src = src.src;
      this.stage.prepend(img);
      btn.textContent = 'Hide image';
    }

    bind() {
      const { root, el, stage } = this;
      const at = (e) => { const b = stage.getBoundingClientRect(); return [clamp((e.clientX - b.left) / b.width, 0, 1), clamp((e.clientY - b.top) / b.height, 0, 1)]; };
      let d = null;
      stage.addEventListener('pointerdown', (e) => {
        if (e.button) return;
        const box = e.target.closest('.rc-box'), h = e.target.closest('u'), [x, y] = at(e), was = JSON.stringify(this.s.regions);
        if (box) {
          const i = +box.dataset.i;
          d = { m: h ? 'size' : 'move', i, x, y, o: { ...this.s.regions[i] }, h: h && [...h.dataset.h].map(Number), was };
          this.sel = i;
          this.all();
        } else if (this.s.regions.length < MAX) d = { m: 'new', x, y, was };
        else el.size.textContent = `Up to ${MAX} regions.`;
        if (d) { stage.setPointerCapture(e.pointerId); e.preventDefault(); }
      });
      stage.addEventListener('pointermove', (e) => {
        if (!d) return;
        const [x, y] = at(e), min = 0.04;
        if (d.m === 'new') {
          const w = Math.abs(x - d.x), h = Math.abs(y - d.y);
          if (!d.made) {
            if (w < 0.03 || h < 0.03) return;
            d.made = true;
            this.added();
            this.s.regions.push(this.make(0, 0, 0, 0));
            this.sel = this.s.regions.length - 1;
            this.drawCards();
          }
          Object.assign(this.s.regions[this.sel], { x: Math.min(x, d.x), y: Math.min(y, d.y), w: Math.max(w, 0.02), h: Math.max(h, 0.02) });
        } else {
          const r = this.s.regions[d.i], o = d.o, dx = x - d.x, dy = y - d.y;
          if (d.m === 'move') { r.x = clamp(o.x + dx, 0, 1 - o.w); r.y = clamp(o.y + dy, 0, 1 - o.h); } else {
            if (d.h[0]) r.w = clamp(o.w + dx, min, 1 - o.x); else { r.x = clamp(o.x + dx, 0, Math.max(0, o.x + o.w - min)); r.w = o.x + o.w - r.x; }
            if (d.h[1]) r.h = clamp(o.h + dy, min, 1 - o.y); else { r.y = clamp(o.y + dy, 0, Math.max(0, o.y + o.h - min)); r.h = o.y + o.h - r.y; }
          }
        }
        this.light();
      });
      const drop = () => {
        if (!d) return;
        const was = d.was;
        d = null;
        if (was !== JSON.stringify(this.s.regions)) { this.hist.push(was); this.changed(); }
      };
      stage.addEventListener('pointerup', drop);
      stage.addEventListener('pointercancel', drop);
      stage.addEventListener('keydown', (e) => {
        const box = e.target.closest('.rc-box');
        if (!box) return;
        const move = { ArrowLeft: [-0.01, 0], ArrowRight: [0.01, 0], ArrowUp: [0, -0.01], ArrowDown: [0, 0.01] }[e.key];
        const i = +box.dataset.i, r = this.s.regions[i];
        if (!move && e.key !== 'Delete') return;
        e.preventDefault(); e.stopPropagation(); // the gallery listens to arrow keys too
        this.save();
        if (move) { r.x = clamp(r.x + move[0], 0, 1 - r.w); r.y = clamp(r.y + move[1], 0, 1 - r.h); this.sel = i; } else { this.s.regions.splice(i, 1); this.sel = Math.max(0, i - 1); }
        this.changed();
        const next = stage.querySelector(`[data-i="${this.sel}"]`);
        if (next) next.focus();
      });
      root.addEventListener('click', (e) => {
        const b = e.target.closest('button');
        if (!b) return;
        const card = b.closest('.rc-card'), i = card ? +card.dataset.i : -1, R = this.s.regions, act = b.dataset.do;
        if (b.dataset.layout) this.layout(b.dataset.layout);
        else if (b.dataset.preset) { [this.s.until, this.s.end] = PRESETS[b.dataset.preset]; this.changed(false); } else if (act === 'backdrop') this.backdrop();
        else if (act === 'undo') { if (this.hist.length) { this.s.regions = JSON.parse(this.hist.pop()); this.sel = clamp(this.sel, 0, Math.max(0, this.s.regions.length - 1)); this.changed(); } } else if (act) {
          this.save();
          if (act === 'clear') { this.s.regions = []; this.sel = 0; }
          if (act === 'remove') { R.splice(i, 1); this.sel = clamp(this.sel, 0, Math.max(0, R.length - 1)); }
          if (act === 'front') { R.push(R.splice(i, 1)[0]); this.sel = R.length - 1; }
          if (act === 'unlora') R[i].loras.splice(+b.closest('.rc-lora').dataset.j, 1);
          this.changed();
        }
      });
      el.cards.addEventListener('focusin', (e) => {
        const card = e.target.closest('.rc-card[data-i]');
        if (!card || +card.dataset.i === this.sel) return;
        this.sel = +card.dataset.i;
        el.cards.querySelectorAll('.rc-card').forEach((c, i) => c.classList.toggle('rc-sel', i === this.sel));
        this.light();
      });
      el.cards.addEventListener('input', (e) => {
        const f = e.target.dataset.f, card = e.target.closest('.rc-card[data-i]');
        if (!card || !f) return;
        const r = this.s.regions[+card.dataset.i];
        if (f === 'add') {
          // choosing from the list fires "input" with the whole name; typing doesn't, until Enter
          if (e.inputType === 'insertReplacementText' || !e.inputType) this.addLora(r, e.target);
          return;
        }
        if (f === 'weight') { r.loras[+e.target.closest('.rc-lora').dataset.j].w = +e.target.value; e.target.nextElementSibling.textContent = (+e.target.value).toFixed(2); } else r[f] = e.target.value;
        this.changed(false);
      });
      el.cards.addEventListener('change', (e) => { if (e.target.dataset.f === 'add') this.addLora(this.s.regions[+e.target.closest('.rc-card').dataset.i], e.target); });
      ['until', 'end'].forEach((k) => el[k].addEventListener('input', () => { this.s[k] = el[k].value / 100; this.changed(false); }));
      el.feather.addEventListener('input', () => { this.s.feather = +el.feather.value; this.changed(false); });
      el.step.addEventListener('input', () => { this.step = +el.step.value; this.light(); });
      el.on.addEventListener('change', () => { this.s.on = el.on.checked; this.changed(false); });
      root.addEventListener('pointerenter', () => loadInfo(false));
    }
    addLora(r, input) {
      const hit = info.loras.find((l) => l.name.toLowerCase() === input.value.trim().toLowerCase());
      if (!hit || r.loras.some((l) => l.n === hit.name)) return;
      this.save();
      r.loras.push({ n: hit.name, w: 0.8 });
      this.changed();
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
      if (!root.isConnected) { p.resize.disconnect(); panels.delete(root); } else if (root.clientWidth) p.poll();
      else p.pull() && p.all();
    });
  }, 400);

  window.RegionalCanvas = { panels, refresh: () => loadInfo(true) };
}());
