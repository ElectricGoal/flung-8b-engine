/* Vanilla JS for the explainer. Everything degrades to static text if this fails. */
(function () {
  'use strict';
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var $ = function (id) { return document.getElementById(id); };
  function h(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
  function pct(v, lo, hi) { return Math.max(0, Math.min(100, (v - lo) / (hi - lo) * 100)); }

  /* ---------- 0. look toggle (XP / paper); the <head> script applies the saved look before first paint ---------- */
  var lookBtn = $('look');
  if (lookBtn) {
    var root = document.documentElement;
    var isPaper = function () { return root.getAttribute('data-look') === 'paper'; };
    lookBtn.setAttribute('aria-pressed', String(isPaper()));
    lookBtn.addEventListener('click', function () {
      var next = isPaper() ? 'xp' : 'paper';
      if (next === 'paper') root.setAttribute('data-look', 'paper'); else root.removeAttribute('data-look');
      lookBtn.setAttribute('aria-pressed', String(next === 'paper'));
      try { localStorage.setItem('look', next); } catch (e) { /* storage blocked: the switch still works for this visit */ }
      // a ?look= in the URL would override the new choice on reload
      if (/[?&]look=/.test(location.search) && history.replaceState) history.replaceState(null, '', location.pathname + location.hash);
    });
  }

  /* ---------- 1. denoising demo (illustrative) ---------- */
  var words = ['The', 'capital', 'of', 'France', 'is', 'Paris', ',', 'a', 'city', 'on', 'the', 'river', 'Seine', '.'];
  var settle = [3, 9, 4, 12, 6, 15, 5, 7, 16, 8, 4, 14, 18, 10]; // made-up step at which each slot settles
  var noiseGlyphs = ['q#z', 'wr~', 'x9', '??', 'f%', '~k', '7ß', '¤v', 'zq', 'ø4', '@l', 'b|'];
  var guesses = ['the', 'a', 'of', 'in', 'is', 'and', 'to', 'it', 'was', 'for'];
  var STOP = Math.max.apply(null, settle) + 4; // stable-stop 4
  function hash(i, s) { var x = (i * 73856093) ^ (s * 19349663); x = (x ^ (x >>> 13)) * 1274126177; return Math.abs(x ^ (x >>> 16)); }

  var grid = $('dn-grid');
  if (grid) {
    var cells = words.map(function () { var c = h('div', 'cell', ''); grid.appendChild(c); return c; });
    var slider = $('dn-step'), play = $('dn-play'), timer = null;
    var render = function () {
      var s = +slider.value, settled = 0;
      words.forEach(function (w, i) {
        var c = cells[i];
        if (s >= settle[i]) { c.textContent = w; c.className = 'cell set'; settled++; }
        else if (s >= settle[i] - 3 && s > 0) { c.textContent = guesses[hash(i, s) % guesses.length]; c.className = 'cell mid'; }
        else { c.textContent = s === 0 ? noiseGlyphs[i % noiseGlyphs.length] : noiseGlyphs[hash(i, s) % noiseGlyphs.length]; c.className = 'cell'; }
      });
      var t = 1 - 0.99 * s / 64;
      $('dn-s').textContent = s;
      $('dn-t').textContent = t.toFixed(2);
      $('dn-n').textContent = settled + ' / ' + words.length;
      $('dn-noise').style.width = (t * 100) + '%';
      var b = $('dn-stop');
      if (s >= STOP) { b.textContent = 'Words unchanged for 4 steps: the block stops at step ' + STOP + ' and skips the other ' + (64 - STOP) + '.'; b.className = 'stopbadge show'; }
      else b.className = 'stopbadge';
    };
    var stop = function () { clearInterval(timer); timer = null; play.textContent = '▶ Play'; play.setAttribute('aria-pressed', 'false'); };
    play.addEventListener('click', function () {
      if (timer) { stop(); return; }
      if (+slider.value >= STOP) slider.value = 0;
      play.textContent = '❚❚ Pause'; play.setAttribute('aria-pressed', 'true');
      timer = setInterval(function () {
        slider.value = Math.min(64, +slider.value + 1); render();
        if (+slider.value >= STOP) stop();
      }, reduce ? 350 : 260);
    });
    slider.addEventListener('input', function () { stop(); render(); });
    render();
  }

  /* ---------- 2. quantization demo (illustrative weights) ---------- */
  var qs = $('q-svg');
  if (qs) {
    var N = 32, seed = 7, W = [];
    function rnd() { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; }
    for (var i = 0; i < N; i++) W.push((rnd() + rnd() + rnd() - 1.5) * 0.8);
    var lo = Math.min.apply(null, W), hi = Math.max.apply(null, W);
    var X = function (i) { return 24 + i * (592 / (N - 1)); };
    var Y = function (v) { return 200 - (v - lo) / (hi - lo) * 180; };
    var qb = $('q-bits');
    var drawQ = function () {
      var bits = +qb.value, L = Math.pow(2, bits), scale = (hi - lo) / (L - 1), out = '', err = 0;
      if (L <= 32) for (var k = 0; k < L; k++) out += '<line class="lvl" x1="10" x2="630" y1="' + Y(lo + k * scale) + '" y2="' + Y(lo + k * scale) + '"/>';
      W.forEach(function (w, i) {
        var q = Math.round((w - lo) / scale), r = q * scale + lo; err += Math.abs(w - r);
        out += '<line class="err" x1="' + X(i) + '" x2="' + X(i) + '" y1="' + Y(w) + '" y2="' + Y(r) + '"/>';
        out += '<circle class="rnd" cx="' + X(i) + '" cy="' + Y(r) + '" r="4"/><circle class="orig" cx="' + X(i) + '" cy="' + Y(w) + '" r="5.5"/>';
      });
      qs.innerHTML = out;
      $('q-b').textContent = bits; $('q-l').textContent = L;
      $('q-e').textContent = (err / N / (hi - lo) * 100).toFixed(2) + '%';
    };
    qb.addEventListener('input', drawQ); drawQ();
    var qk = h('div', 'key', '<span><i class="ds" style="background:none;border:1.5px solid var(--mut);opacity:1"></i>original weight</span><span><i class="dm" style="width:9px;height:9px"></i>rounded weight</span><span><i class="l" style="border-color:var(--coral)"></i>rounding error</span>');
    qs.parentNode.insertBefore(qk, qs.nextSibling);
  }

  /* ---------- 3. generic chart builders ---------- */
  // ticks: [[value, label], ...]; an empty label draws only a gridline
  function gridlines(tr, o) { (o.ticks || []).forEach(function (t) { var g = h('i', 'gl'); g.style.left = pct(t[0], o.min || 0, o.max) + '%'; tr.appendChild(g); }); }
  function scale(el, o) {
    if (!o.scale) return;
    el.appendChild(h('div', 'axis', o.ticks.filter(function (t) { return t[1]; }).map(function (t) { return '<span style="left:' + pct(t[0], o.min || 0, o.max) + '%">' + t[1] + '</span>'; }).join('')));
    el.appendChild(h('div', 'scale', '<b>Scale:</b> ' + o.scale));
  }
  function barChart(el, rows, o) { // rows: {label, vals:[v|null,...], note}
    var cls = o.cls || ['', 'a'];
    rows.forEach(function (r) {
      var two = r.vals.length > 1, row = h('div', 'crow');
      row.appendChild(h('div', 'cl', '<span>' + r.label + '</span><span>' + r.vals.map(function (v) { return v == null ? 'n/a' : (o.dec ? v.toFixed(1) : v) + (o.unit || ''); }).join(' / ') + '</span>'));
      var tr = h('div', 'ctrack' + (two ? ' two' : '')); gridlines(tr, o);
      r.vals.forEach(function (v, k) {
        if (v == null) return;
        var b = h('div', 'cbar ' + cls[k] + (k ? ' b2' : ''));
        b.style.setProperty('--w', pct(v, o.min || 0, o.max) + '%'); tr.appendChild(b);
      });
      if (o.ref) { var l = h('div', 'ref'); l.style.left = pct(o.ref, o.min || 0, o.max) + '%'; tr.appendChild(l); }
      row.appendChild(tr); el.appendChild(row);
    });
    scale(el, o);
  }
  function dotChart(el, rows, o) {
    rows.forEach(function (r) {
      var row = h('div', 'crow');
      row.appendChild(h('div', 'cl', '<span>' + r.label + '</span><span>' + (r.mean == null ? 'not run' : r.mean.toFixed(2)) + '</span>'));
      var tr = h('div', 'ctrack'); gridlines(tr, o);
      o.refs.forEach(function (v, k) { var l = h('div', 'ref' + (k ? ' d' : '')); l.style.left = pct(v, o.min, o.max) + '%'; tr.appendChild(l); });
      (r.seeds || []).forEach(function (v) { var d = h('div', 'dot'); d.style.left = pct(v, o.min, o.max) + '%'; tr.appendChild(d); });
      if (r.mean != null) { var m = h('div', 'dot m'); m.style.left = pct(r.mean, o.min, o.max) + '%'; tr.appendChild(m); }
      row.appendChild(tr); el.appendChild(row);
    });
    scale(el, o);
  }

  var c;
  if ((c = $('vram'))) {
    barChart(c, [
      { label: '16-bit cache (fp16), 4096 tokens', vals: [6966] },
      { label: '8-bit cache (fp8), 4096 tokens', vals: [5905] },
      { label: '8-bit cache (fp8), 8192 tokens', vals: [6903] },
      { label: '8-bit cache (fp8), 12288 tokens', vals: [7901] }
    ], { max: 8192, unit: ' MB', ref: 7300, cls: ['a'], ticks: [[0, '0 MB'], [2048, ''], [4096, '4096 MB'], [6144, ''], [8192, '8 GB card']],
      scale: 'GPU memory in MB, 0 to 8 GB card (the red line is the 7.3 GB usable budget)' });
    c.appendChild(h('div', 'key', '<span><i class="l"></i>7.3 GB usable budget</span>'));
  }
  if ((c = $('agree'))) {
    barChart(c, [
      { label: 'W4 RTN', vals: [97.8] },
      { label: 'W4A8 per-token (earlier default)', vals: [98.47] },
      { label: 'W4A8 per-group (default)', vals: [98.54] },
      { label: 'W4 GPTQ, fp16 activations', vals: [98.6] },
      { label: 'W8 trunk + fp8 KV', vals: [99.54] },
      { label: 'W8 trunk (control)', vals: [99.75] }
    ], { min: 96, max: 100, unit: '%', cls: ['a'], ticks: [[96, '96% (axis starts here)'], [97, ''], [98, '98%'], [99, ''], [100, '100%']],
      scale: 'same word as the original, %, 96 to 100 (higher is better; axis does not start at 0)' });
  }
  if ((c = $('prof'))) {
    barChart(c, [
      { label: 'mlp0 (matrix multiply)', vals: [20.3, 10.3] }, { label: 'qkv (matrix multiply)', vals: [10.5, 5.6] },
      { label: 'mlp2 (matrix multiply)', vals: [9.6, 5.0] }, { label: 'output head (matrix multiply)', vals: [4.3, 3.8] },
      { label: 'proj (matrix multiply)', vals: [4.0, 2.6] }, { label: 'sampler (picks the words)', vals: [3.3, 3.1] },
      { label: 'attention', vals: [1.1, 1.0] }, { label: 'small steps (norms, SwiGLU, adding)', vals: [3.4, 3.4] }
    ], { max: 22, dec: true, cls: ['c', ''], ticks: [[0, '0 ms'], [5, '5 ms'], [10, '10 ms'], [15, '15 ms'], [22, '22 ms']],
      scale: 'milliseconds per forward pass, 0 to 22 (lower is faster)' });
  }
  if ((c = $('speedup'))) {
    barChart(c, [{ label: 'time per forward pass, ms (lower is better)', vals: [56.7, 35.0], max: 60 }].map(function (r) { return r; }), { max: 60, cls: ['c', ''], ticks: [[0, '0 ms'], [20, '20<span class="u"> ms</span>'], [40, '40<span class="u"> ms</span>'], [60, '60 ms']], scale: 'milliseconds per forward pass, 0 to 60 (lower is faster)' });
    barChart(c, [{ label: 'tokens per second, coding questions (higher is better)', vals: [104.1, 159.6] }], { max: 160, cls: ['c', ''], ticks: [[50, ''], [100, '']] });
    barChart(c, [{ label: 'tokens per second, math questions (higher is better)', vals: [73.1, 115.0] }], { max: 160, cls: ['c', ''], ticks: [[0, '0 tok/s'], [50, '50<span class="u"> tok/s</span>'], [100, '100<span class="u"> tok/s</span>'], [160, '160 tok/s']], scale: 'tokens per second for both tok/s rows, 0 to 160 (higher is faster)' });
    c.appendChild(h('div', 'key', '<span><i class="sw" style="background:var(--coral)"></i>16-bit activations (<code>--no-a8</code>)</span><span><i class="sw" style="background:var(--teal)"></i>8-bit activations, W4A8 (default)</span>'));
  }
  if ((c = $('newengine'))) {
    barChart(c, [
      { label: 'SVDQ, RTX 4060', vals: [40.7, 27.9] }, { label: 'GPTQ v1 (default), RTX 4060', vals: [36.9, 33.3] },
      { label: 'SVDQ, NVIDIA L4', vals: [34.0, 24.5] }, { label: 'GPTQ v1 (default), NVIDIA L4', vals: [28.1, 25.0] },
      { label: 'GPTQ v2, NVIDIA L4', vals: [28.8, 25.5] }
    ], { max: 45, dec: true, unit: ' ms', cls: ['c', ''], ticks: [[0, '0 ms'], [10, ''], [20, '20<span class="u"> ms</span>'], [30, ''], [45, '45 ms']], scale: 'milliseconds per forward pass, 0 to 45 (lower is faster)' });
    c.appendChild(h('div', 'key', '<span><i class="sw" style="background:var(--coral)"></i>earlier engine</span><span><i class="sw" style="background:var(--teal)"></i>faster engine</span>'));
  }
  var names = ['W4A16 (16-bit activations)', 'W4A8 (default)', 'wait for 6 stable steps, not 4', 'at most 32 steps, not 64', '8-bit qkv + proj, 8-bit cache', '8-bit proj + late mlp2, 8-bit cache', '8-bit trunk (W8), 8-bit cache'];
  var gsm = [[89.5, [89.5, 89.5, 89.5]], [88.33, [88.0, 88.5, 88.5]], [89.5, [90.0, 89.0, 89.5]], [89.5, [89.5, 90.0, 89.0]], [89.83, [88.0, 91.0, 90.5]], [89.67, [87.5, 90.5, 91.0]], [null, []]];
  var he = [[68.09, [68.9, 66.46, 68.9]], [68.70, [67.68, 67.68, 70.73]], [68.29, [71.34, 66.46, 67.07]], [66.66, [64.63, 67.68, 67.68]], [66.87, [68.29, 67.07, 65.24]], [68.09, [68.9, 65.85, 69.51]], [68.90, [69.51, 67.68, 69.51]]];
  function toRows(d) { return d.map(function (r, i) { return { label: names[i], mean: r[0], seeds: r[1] }; }); }
  if ((c = $('c-gsm'))) dotChart(c, toRows(gsm), { min: 86, max: 92, refs: [87.9, 88.5], ticks: [[86, '86%'], [88, '88%'], [90, '90%'], [92, '92%']], scale: 'accuracy %, 86 to 92 (higher is better; axis does not start at 0)' });
  if ((c = $('c-he'))) dotChart(c, toRows(he).concat({ label: 'the original model, run by me', mean: 68.90, seeds: [68.9, 69.51, 68.29] }), { min: 62, max: 72, refs: [70.7, 70.3], ticks: [[62, '62%'], [64, '64%'], [66, '66%'], [68, '68%'], [70, '70%'], [72, '72%']], scale: 'accuracy %, 62 to 72 (higher is better; axis does not start at 0)' });
  if ((c = $('c-tps'))) {
    var tps = [[73.1, 104.1], [115.0, 159.6], [63.1, 84.5], [88.4, 123.4], [74.3, 99.6], [77.4, 100.7], [null, 106.9]];
    barChart(c, tps.map(function (v, i) { return { label: names[i], vals: v }; }), { max: 160, cls: ['', 'a'], ticks: [[0, '0 tok/s'], [50, '50<span class="u"> tok/s</span>'], [100, '100<span class="u"> tok/s</span>'], [160, '160 tok/s']],
      scale: 'tokens per second, 0 to 160 (higher is faster)' });
  }

  /* ---------- 4. layer-by-layer check sweep ---------- */
  var lr = $('lay-r'), le = $('lay-e');
  if (lr && le) {
    var cr = [], ce = [];
    for (var n = 0; n < 34; n++) { var a = h('i'), b = h('i'); lr.appendChild(a); le.appendChild(b); cr.push(a); ce.push(b); }
    var run = function () {
      if (reduce) { cr.concat(ce).forEach(function (x) { x.className = 'ok'; }); return; }
      cr.forEach(function (x, k) { setTimeout(function () { x.className = 'ok'; ce[k].className = 'ok'; }, 100 + k * 90); });
    };
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (es) { if (es[0].isIntersecting) { run(); io.disconnect(); } }, { threshold: 0.4 });
      io.observe(lr);
    } else run();
  }
  /* ---------- 5. architecture notes + optimization walkthrough (numbers from RESULTS.md, README.md, PLAN.md) ---------- */
  var archSvg = $('arch-svg'), archNote = $('arch-note');
  if (archSvg && archNote) {
    var showNote = function (e) {
      var g = e.target.closest && e.target.closest('.part');
      var t = g && g.querySelector('title');
      if (t) archNote.textContent = t.textContent;
    };
    ['mouseover', 'focusin', 'click'].forEach(function (ev) { archSvg.addEventListener(ev, showNote); });
  }
  var tsvg = $('t-svg');
  if (archSvg && tsvg) {
    var clone = archSvg.cloneNode(true);
    clone.removeAttribute('id'); clone.removeAttribute('aria-labelledby'); clone.setAttribute('aria-hidden', 'true');
    Array.prototype.forEach.call(clone.querySelectorAll('[id]'), function (x) { x.removeAttribute('id'); });
    Array.prototype.forEach.call(clone.querySelectorAll('[tabindex]'), function (x) { x.removeAttribute('tabindex'); });
    tsvg.appendChild(clone);
    var parts = {};
    Array.prototype.forEach.call(clone.querySelectorAll('.part'), function (g) { parts[g.getAttribute('data-k')] = g; });
    // a step can swap a box's small line of text (sub); keep the originals to put back
    var subs = {};
    Object.keys(parts).forEach(function (k) { var x = parts[k].querySelectorAll('text'); subs[k] = { el: x[x.length - 1], txt: x[x.length - 1].textContent }; });
    // gauge: [label, max]; per step: [bar value or null, shown text, note]
    var G = [['Weights', 18], ['Time per pass', 60], ['Speed', 180], ['HumanEval', 100], ['Context', 10000], ['Passes/block', 64]];
    var D = '–';
    var steps = [
      { t: 'The starting point: too big', x: 'The original model is 18 GB. My GPU has 8 GB of memory, so it does not even load. The lab\'s published scores are the bar I have to match.',
        hot: [], g: [[18, '18 GB', 'does not fit in 8 GB'], [null, D, ''], [null, D, ''], [70.7, '70.7', 'GSM8K 87.9 (lab, bf16)'], [null, D, ''], [null, D, '']] },
      { t: 'Do the repeated work once (modulation table)', x: 'At each step the model works out settings that depend only on the step number, never on your text. So I work them all out in advance and keep the answers in a small table of about 94 MB. The 2.62 billion weights that made them (29% of the model) are no longer needed on the GPU.',
        hot: ['mod', 'ln1', 'ln2', 'proj', 'mlp2'], g: [[null, '−2.62B params', 'table ~94 MB for 64 steps'], [null, D, ''], [null, D, ''], [null, D, ''], [null, D, ''], [null, D, '']] },
      { t: 'Shrink the weights (quantization)', x: 'Weights are the numbers a model learned in training, and they take up most of its memory. Each one is stored in 16 bits. I round them to 4 bits, a bit like writing 3.14 instead of 3.14159, so they need about a quarter of the space. Only boxes that hold weights can shrink. Attention and SwiGLU are just math: they have no weights, so there is nothing to round. The input projection and output head keep 8 bits, because rounding the head to 4 bits made the answers drift from the original model. Section 2 shows how the rounding is done.',
        key: true, math: ['ln1', 'qkn', 'attn', 'ln2', 'swi'],
        sub: { qkv: 'has weights: 16 → 4 bits', proj: 'has weights: 16 → 4 bits', mlp0: 'has weights: 16 → 4 bits', mlp2: 'has weights: 16 → 4 bits',
          inproj: 'has weights: 16 → 8 bits', head: 'has weights: 16 → 8 bits',
          ln1: 'just math, no weights', attn: 'just math, no weights', ln2: 'just math, no weights', swi: 'just math, no weights', qkn: 'math + a few tiny weights, not rounded' },
        hot: ['qkv', 'proj', 'mlp0', 'mlp2', 'trunk'], keep: ['head', 'inproj'], g: [[4.61, '4.61 GB', 'engine file; 4565 MB in VRAM'], [56.7, '56.7 ms', 'fp16 activations'], [104, '104 tok/s', 'HumanEval prompts; GSM8K 73 tok/s'], [68.1, '68.1', 'GSM8K 89.5'], [4700, '~4.7k', 'tokens in 7.3 GB, fp16 KV cache'], [null, D, '']] },
      { t: 'Round the moving numbers too (W4A8)', x: 'The last step rounded the weights. Now the numbers flowing into the same four boxes are rounded as well, to 8-bit whole numbers, which the GPU multiplies much faster. One forward pass drops from 56.7 to 35.0 ms, and the tests show no measurable quality loss.',
        hot: ['qkv', 'proj', 'mlp0', 'mlp2'], g: [[4.61, '4.61 GB', 'engine file'], [35.0, '35.0 ms', 'was 56.7 ms'], [160, '160 tok/s', 'HumanEval prompts; GSM8K 115 tok/s'], [68.7, '68.7', 'GSM8K 88.3'], [4700, '~4.7k', 'tokens in 7.3 GB, fp16 KV cache'], [null, D, '']] },
      { t: 'Smaller notes, longer texts (optional)', x: 'The KV cache is where the model keeps its notes about the text so far, and it fills up the memory that is left. Storing it in 8 bits instead of 16 halves it, so about 9.8k tokens fit instead of 4.7k.',
        hot: ['kv', 'attn', 'clean'], g: [[4.61, '4.61 GB', 'engine file'], [null, D, ''], [null, D, ''], [null, D, ''], [9800, '~9.8k', 'tokens in 7.3 GB, fp8 KV (was ~4.7k)'], [null, D, '']] },
      { t: 'Less waiting between jobs (CUDA graphs)', x: 'Every step runs the same list of GPU jobs. I record that list once and then start it with a single command, so the GPU does not wait for the CPU between jobs. Picking the words (the sampler) also runs on the GPU and looks only at the likely words.',
        hot: ['trunk', 'head', 'sampler', 'inproj'], g: [[4.61, '4.61 GB', 'engine file'], [null, D, ''], [null, D, ''], [null, D, ''], [null, D, ''], [null, D, '']] },
      { t: 'Stop when the words stop changing', x: 'A block may take up to 64 steps, but most settle much sooner. If no word has changed for 4 steps in a row, I stop. In my tests that took about 17 to 22 forward passes per block on average, instead of 64.',
        hot: ['sampler', 'stop'], keep: ['clean'], g: [[4.61, '4.61 GB', 'engine file'], [null, D, ''], [null, D, ''], [null, D, ''], [null, D, ''], [21.5, '~17–22', 'coding / math; the limit is 64']] }
    ];
    var gEl = $('t-gauges'), bars = [];
    G.forEach(function (gd, gi) {
      var row = h('div', 'crow');
      var lab = h('div', 'cl'); var name = h('span'); name.textContent = gd[0]; var val = h('span'); lab.appendChild(name); lab.appendChild(val);
      var tr = h('div', 'ctrack'); var bar = h('div', 'cbar'); bar.style.setProperty('--w', '0%'); tr.appendChild(bar);
      if (gi === 0) { var r = h('div', 'ref'); r.style.left = (8 / 18 * 100) + '%'; r.title = '8 GB VRAM'; tr.appendChild(r); }
      var sm = h('small');
      row.appendChild(lab); row.appendChild(tr); row.appendChild(sm); gEl.appendChild(row);
      bars.push({ val: val, bar: bar, sm: sm, max: gd[1] });
    });
    var cur = 0, timer = null, playBtn = $('t-play');
    var show = function (i) {
      cur = Math.max(0, Math.min(steps.length - 1, i));
      var st = steps[cur];
      $('t-step').textContent = 'Step ' + (cur + 1) + ' of ' + steps.length;
      $('t-title').textContent = st.t; $('t-text').textContent = st.x;
      clone.classList.toggle('on', st.hot.length > 0);
      Object.keys(parts).forEach(function (k) {
        parts[k].classList.toggle('hot', st.hot.indexOf(k) >= 0);
        parts[k].classList.toggle('keep', (st.keep || []).indexOf(k) >= 0);
        parts[k].classList.toggle('math', (st.math || []).indexOf(k) >= 0);
        subs[k].el.textContent = (st.sub && st.sub[k]) || subs[k].txt;
      });
      $('t-key').hidden = !st.key;
      st.g.forEach(function (v, k) {
        var b = bars[k];
        b.val.textContent = v[1]; b.sm.textContent = v[2];
        b.bar.style.setProperty('--w', (v[0] == null ? 0 : pct(v[0], 0, b.max)) + '%');
        b.bar.className = 'cbar' + (k === 0 && v[0] > 8 ? ' c' : '');
      });
      var first = st.hot.length && parts[st.hot[0]];
      if (first && tsvg.scrollWidth > tsvg.clientWidth) { // narrow screens: bring the first lit part into view
        var x = first.getBoundingClientRect().left - tsvg.getBoundingClientRect().left + tsvg.scrollLeft - 16;
        tsvg.scrollTo({ left: x, behavior: reduce ? 'auto' : 'smooth' });
      }
      $('t-prev').disabled = cur === 0; $('t-next').disabled = cur === steps.length - 1;
    };
    var stop = function () { clearInterval(timer); timer = null; playBtn.textContent = '▶ Play'; playBtn.setAttribute('aria-pressed', 'false'); };
    playBtn.addEventListener('click', function () {
      if (timer) { stop(); return; }
      if (cur === steps.length - 1) show(0);
      playBtn.textContent = '❚❚ Pause'; playBtn.setAttribute('aria-pressed', 'true');
      timer = setInterval(function () { show(cur + 1); if (cur >= steps.length - 1) stop(); }, 4000);
    });
    $('t-prev').addEventListener('click', function () { stop(); show(cur - 1); });
    $('t-next').addEventListener('click', function () { stop(); show(cur + 1); });
    $('tour').addEventListener('keydown', function (e) {
      if (e.key === 'ArrowRight') { stop(); show(cur + 1); e.preventDefault(); }
      else if (e.key === 'ArrowLeft') { stop(); show(cur - 1); e.preventDefault(); }
    });
    show(0);
  }
})();
