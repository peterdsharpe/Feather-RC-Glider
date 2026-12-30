// The design explorer of Feather: draws window.FEATHER (see make_explorer.py) into the page's tabs.
// Plain JavaScript and the inlined Plotly; nothing is loaded from the network.
'use strict';
(function () {
  const F = window.FEATHER || { order: [], designs: {}, trades: null, built: '' };
  F.order = (F.order || []).filter(n => F.designs[n]);
  const G = 9.81; // [m/s^2], as feather.hardware.g
  const SPAR_STRENGTH = 1.37e9; // [Pa] flexural strength of the spar's carbon, feather.hardware.spar_flexural_strength
  const LAUNCH = [30, 60, 100]; // [m], feather.analysis.mission.launch_heights
  const STATIC_MARGIN_MIN = 0.08; // feather.design.Settings.static_margin_min
  const CLIMB_RATE_MIN = 1.5; // [m/s], feather.design.Settings.climb_rate_min
  const TURN_SIDESLIP_MAX = 10; // [deg], feather.design.Settings.turn_sideslip_max
  const RUDDERVATOR_TRAVEL = 25; // [deg] each way, feather.hardware.ruddervator_travel
  const RHO = 1.225; // [kg/m^3], asb.Atmosphere() at sea level, as the analyses fly
  // A design's name on the page: its label (make_explorer.py's), else its file name
  const long = n => { const l = F.designs[n] && F.designs[n].label; return l || n; };
  // Short names: "Built-up 300 m" for option_<construction>_ascent_<h>, else the label up to its first comma or colon
  const ASCENT = /^option_(.+)_ascent_(\d+)$/;
  const CONSTRUCTION = { built_up: 'Built-up', foam_core: 'EPS core', xps_core: 'XPS core', cast_foam: 'Cast foam' };
  const constructionName = (c, n) => CONSTRUCTION[c] || long(n).split(/[,:]/)[0].replace(/^Hot-wire /, '').replace(/ wing$/, '') || c.replace(/_/g, ' ');
  const short = n => {
    const m = n.match(ASCENT);
    return m ? `${constructionName(m[1], n)} ${m[2]} m` : long(n).split(/[,:]/)[0];
  };
  // Designs with identical params are one design saved under several names: SAME[n] lists them, in order
  const sorted = v => (v && typeof v === 'object' && !Array.isArray(v) ? Object.fromEntries(Object.keys(v).sort().map(k => [k, sorted(v[k])])) : Array.isArray(v) ? v.map(sorted) : v);
  const SAME = {};
  {
    const groups = {};
    for (const n of F.order) {
      const key = F.designs[n].params ? JSON.stringify(sorted(F.designs[n].params)) : `name:${n}`;
      (groups[key] = groups[key] || []).push(n);
    }
    for (const g of Object.values(groups)) for (const n of g) SAME[n] = g;
  }
  // The name of a design and its duplicates: "Built-up 200/300/400 m (= 2026)"
  function groupName(n) {
    const g = SAME[n] || [n];
    if (g.length < 2) return short(n);
    const asc = {}, other = [];
    for (const m of g) {
      const x = m.match(ASCENT);
      if (x) (asc[x[1]] = asc[x[1]] || { n: m, h: [] }).h.push(+x[2]); else other.push(short(m).replace(/ design$/, ''));
    }
    const parts = Object.entries(asc).map(([c, a]) => `${constructionName(c, a.n)} ${a.h.sort((p, q) => p - q).join('/')} m`);
    if (!parts.length) return other.join(' = ');
    return parts.join(' = ') + (other.length ? ` (= ${other.join(', ')})` : '');
  }
  // Each design once, in order; a group of duplicates stands as the selected design when it holds it
  const unique = () => F.order.filter(n => SAME[n][0] === n).map(n => (SAME[n].includes(current) ? current : n));
  let current = F.order[0];
  let shownTab = null;
  const rendered = {}; // tab id -> the state it was drawn for

  ///// Small helpers

  const $ = (sel, el = document) => el.querySelector(sel);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const ok = x => typeof x === 'number' && isFinite(x);
  const f = (x, n = 2) => (ok(x) ? x.toFixed(n) : '—');
  const sig = (x, n = 3) => {
    if (!ok(x)) return '—';
    if (x === 0) return '0';
    const a = Math.abs(x);
    if (a >= 1e5 || a < 1e-3) return x.toExponential(n - 1);
    return String(Number(x.toPrecision(n)));
  };
  const pct = (x, n = 1) => (ok(x) ? (100 * x).toFixed(n) : '—');
  const get = (o, ...path) => path.reduce((v, k) => (v == null ? null : v[k]), o);
  const finite = a => (a || []).flat(Infinity).filter(ok);
  const minOf = a => Math.min(...finite(a));
  const maxOf = a => Math.max(...finite(a));
  const D = () => F.designs[current];
  // The envelope's speeds that the design was optimized at, over its min-sink speed
  const speedRatios = d => { const p = (d && d.performance) || {}; return (p.envelope_speeds || []).map(v => Number((v / p.speed).toFixed(3))); };
  // The wing constructions of 2026-12-27 (feather.constructions), each with its own color (page.html's --c-*)
  const KINDS = ['A', "A'", 'H', "B'", 'B'];
  const KIND_VAR = { A: '--c-A', "A'": '--c-A1', H: '--c-H', "B'": '--c-B1', B: '--c-B' };
  const KIND_NAME = { A: 'A', "A'": 'A′', H: 'H', "B'": 'B′', B: 'B' };
  const KIND_TEXT = { A: 'built up, bottom open', "A'": 'built up, bottom covered', H: 'foam nose, built-up aft', "B'": 'molded, carbon tissue', B: 'molded, glass' };
  const kindOf = d => get(d, 'params', 'wing_construction');
  const isNew = d => KINDS.includes(kindOf(d));
  const partName = n => String(n).replace(/_/g, ' ').replace(/\bdtube\b/g, 'D-tube').replace(/\bdbox\b/g, 'D-box').replace(/\bvtail\b/g, 'V-tail').replace(/^brick$/, 'receiver, ESC, and servos').replace(/^./, c => c.toUpperCase());
  const narrow = () => document.documentElement.clientWidth < 640;

  function theme() {
    const s = getComputedStyle(document.documentElement);
    const v = n => s.getPropertyValue(n).trim();
    return { bg: v('--bg'), panel: v('--panel'), ink: v('--ink'), ink2: v('--ink2'), ink3: v('--ink3'), rule: v('--rule'), rule2: v('--rule2'), a: v('--a'), b: v('--b'), ctx: v('--context'), c: Object.fromEntries(KINDS.map(k => [k, v(KIND_VAR[k])])) };
  }
  function rgba(hex, alpha) {
    const h = hex.replace('#', '');
    const n = parseInt(h.length === 3 ? h.split('').map(c => c + c).join('') : h, 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
  }

  // "Not available": where an analysis failed, with its traceback
  function na(d, key, what) {
    const tb = d && d.errors && d.errors[key];
    return `<div class="na">${esc(what)}: not available${tb ? '; the analysis failed.' : '.'}${tb ? `<details><summary>Traceback</summary><pre>${esc(tb)}</pre></details>` : ''}</div>`;
  }
  // A block of a tab: its failure shows as "not available" and leaves the rest of the page
  function block(parent, html, draw) {
    const div = document.createElement('div');
    div.innerHTML = html;
    parent.appendChild(div);
    if (draw) {
      try { draw(div); } catch (e) {
        console.warn(e);
        div.insertAdjacentHTML('beforeend', `<div class="na">This part could not be drawn: ${esc(e.message)}</div>`);
      }
    }
    return div;
  }
  const table = (head, rows, cls = '') =>
    `<div class="scroll"><table class="${cls}"><thead><tr>${head.map(h => (typeof h === 'string' ? `<th>${h}</th>` : `<th class="${h.cls || ''}">${h.text}</th>`)).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`;
  const row = (cells, cls = '') => `<tr class="${cls}">${cells.map((c, k) => (k === 0 ? `<th>${c}</th>` : typeof c === 'object' && c !== null ? `<td class="${c.cls || ''}">${c.text}</td>` : `<td class="num">${c}</td>`)).join('')}</tr>`;
  const card = (title, big, unit, note) => `<div class="card"><h3>${title}</h3><div class="big">${big}${unit ? ` <small>${unit}</small>` : ''}</div>${note ? `<p>${note}</p>` : ''}</div>`;

  ///// Charts: Plotly, styled after the page; stacked panels share the x axis, each with its quantity above it

  const CONFIG = { displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d', 'autoScale2d', 'toggleSpikelines'] };
  const FONT = 'system-ui, "Segoe UI", Roboto, Arial, sans-serif';

  function axis(t, title, extra) {
    return Object.assign({
      title: title ? { text: title, standoff: 6, font: { color: t.ink2 } } : undefined,
      gridcolor: t.rule2, zerolinecolor: t.rule, linecolor: t.rule, tickcolor: t.rule, ticks: 'outside', ticklen: 4,
      showline: true, automargin: false, color: t.ink2,
    }, extra || {});
  }
  function base(t, extra) {
    return Object.assign({
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)',
      font: { family: FONT, size: narrow() ? 12 : 13, color: t.ink },
      showlegend: false, hovermode: 'closest', dragmode: 'zoom',
      hoverlabel: { bgcolor: t.panel, bordercolor: t.rule, font: { color: t.ink, family: FONT } },
    }, extra || {});
  }
  // A text label in the plot, with a quiet halo of the page's color
  function label(x, y, text, color, o) {
    const t = theme();
    return Object.assign({ x, y, text, showarrow: false, font: { color, size: narrow() ? 11 : 12.5 }, bgcolor: rgba(t.bg, 0.78), borderpad: 1, xanchor: 'left', yanchor: 'middle', xshift: 5 }, o || {});
  }
  const vline = (x, color, dash = 'dot') => ({ type: 'line', x0: x, x1: x, y0: 0, y1: 1, yref: 'domain', line: { color, width: 1, dash } });
  const hline = (y, color, dash = 'dot') => ({ type: 'line', y0: y, y1: y, x0: 0, x1: 1, xref: 'domain', line: { color, width: 1, dash } });
  function range(values, pad = 0.06, zero = false) {
    let lo = minOf(values), hi = maxOf(values);
    if (!isFinite(lo)) return undefined;
    if (zero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const span = hi - lo || Math.abs(hi) || 1;
    return [zero && lo === 0 ? 0 : lo - pad * span, zero && hi === 0 ? 0 : hi + pad * span];
  }
  // Direct labels at the end of each line (its last point inside the plot), moved up or down until they
  // do not overlap: [{xs, ys, text, color, bold}]
  function endLabels(items, xRange, yRange, plotW, panelPx, mr, xref, yref) {
    const inside = (v, r) => v >= Math.min(...r) && v <= Math.max(...r);
    const fs = narrow() ? 11 : 12.5, lh = fs + 3;
    const placed = [];
    const out = [];
    const pts = items.map(it => {
      for (let k = it.ys.length - 1; k >= 0; k--) {
        if (ok(it.ys[k]) && ok(it.xs[k]) && inside(it.ys[k], yRange) && inside(it.xs[k], xRange)) return { it, x: it.xs[k], y: it.ys[k] };
      }
      return null;
    }).filter(Boolean);
    // The focus first, so that it keeps its place
    pts.sort((p, q) => (q.it.bold ? 1 : 0) - (p.it.bold ? 1 : 0));
    for (const p of pts) {
      const X = (p.x - xRange[0]) / (xRange[1] - xRange[0]) * plotW;
      const Y = (p.y - yRange[0]) / (yRange[1] - yRange[0]) * panelPx;
      const w = 0.58 * fs * p.it.text.replace(/<[^>]*>/g, '').length + 6;
      const right = X + 5 + w <= plotW + mr - 2;
      const x0 = right ? X + 5 : X - 5 - w, x1 = x0 + w;
      let shift = 0;
      for (const s of [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 8, -8]) {
        const y0 = Y + s * lh - lh / 2 + (right ? 0 : lh / 2 + 2), y1 = y0 + lh;
        if (y0 >= -2 && y1 <= panelPx + 2 && !placed.some(b => x0 < b[2] && x1 > b[0] && y0 < b[3] && y1 > b[1])) { shift = s * lh + (right ? 0 : lh / 2 + 2); placed.push([x0, y0, x1, y1]); break; }
      }
      const text = p.it.bold ? `<b>${p.it.text}</b>` : p.it.text;
      out.push(label(p.x, p.y, text, p.it.color, { xref, yref, xanchor: right ? 'left' : 'right', xshift: right ? 5 : -5, yshift: shift, font: { color: p.it.color, size: fs } }));
    }
    return out;
  }

  // panels: [{title, traces, ann, shapes, y (axis options), h (relative height), labels (end labels),
  //   free and xtitle (a panel with an x axis of its own)}]
  function chart(el, spec) {
    const t = theme();
    const n = spec.panels.length;
    const nar = narrow();
    const ml = spec.ml || (nar ? 46 : 58), mb = spec.mb || 46, mt = spec.mt || 26;
    const anyLabels = spec.panels.some(p => p.labels && p.labels.length);
    const mr = spec.mr != null ? spec.mr : anyLabels ? (nar ? 60 : 110) : 16;
    const gap = spec.gap || 40;
    const weights = spec.panels.map(p => p.h || 1);
    const total = weights.reduce((a, b) => a + b, 0);
    const panelPx = spec.panelPx || (nar ? 170 : 210);
    const height = spec.height || Math.round(mt + mb + panelPx * total + gap * (n - 1));
    const plotH = height - mt - mb;
    const unit = (plotH - gap * (n - 1)) / total;
    const layout = base(t, { height, margin: { l: ml, r: mr, t: mt, b: mb } });
    const traces = [], annotations = [], shapes = [];
    const plotW = Math.max(100, (el.clientWidth || 800) - ml - mr);
    const xAll = anyLabels ? range(spec.panels.filter(p => !p.free).flatMap(p => (p.traces || []).map(tr => tr.x)), 0.02) : null;
    if (anyLabels && !(spec.x && spec.x.range)) spec.x = Object.assign({}, spec.x, { range: xAll });
    let top = plotH;
    spec.panels.forEach((p, k) => {
      const i = k === 0 ? '' : String(k + 1);
      const xr = 'x' + i, yr = 'y' + i;
      const hpx = unit * weights[k];
      layout['yaxis' + i] = axis(t, null, Object.assign({ domain: [Math.max(0, (top - hpx) / plotH), Math.min(1, top / plotH)], anchor: xr }, p.y || {}));
      layout['xaxis' + i] = p.free
        ? axis(t, p.xtitle, Object.assign({ anchor: yr, showticklabels: true }, p.x || {}))
        : axis(t, k === n - 1 ? spec.xtitle : p.xtitle || null, Object.assign({ anchor: yr, showticklabels: k === n - 1 || !!p.xtitle }, k && !spec.panels[0].free ? { matches: 'x' } : {}, spec.x || {}, p.x || {}));
      top -= hpx + gap;
      for (const tr of p.traces || []) traces.push(Object.assign({ xaxis: xr, yaxis: yr, hoverlabel: { namelength: -1 } }, tr));
      if (p.title) annotations.push({ text: p.title, xref: 'paper', x: 0, xanchor: 'left', xshift: -ml + 2, yref: yr + ' domain', y: 1, yanchor: 'bottom', yshift: 5, showarrow: false, font: { color: t.ink, size: nar ? 12.5 : 14 } });
      for (const a of p.ann || []) annotations.push(Object.assign({ xref: xr, yref: yr }, a, a.xref === 'domain' ? { xref: xr + ' domain' } : {}, a.yref === 'domain' ? { yref: yr + ' domain' } : {}));
      for (const s of p.shapes || []) shapes.push(Object.assign({}, s, { xref: s.xref === 'domain' ? xr + ' domain' : xr, yref: s.yref === 'domain' ? yr + ' domain' : yr }));
      if (p.labels && p.labels.length) {
        // On a log axis, ranges and annotations are in decades
        const logY = p.y && p.y.type === 'log';
        const tf = logY ? (v => (ok(v) && v > 0 ? Math.log10(v) : null)) : (v => v);
        const yRange = (p.y && p.y.range) || range(p.traces.map(tr => (tr.y || []).map(tf)));
        if (!(p.y && p.y.range)) layout['yaxis' + i].range = yRange;
        const xRange = p.free ? (p.x && p.x.range) || range(p.traces.map(tr => tr.x), 0.02) : (spec.x && spec.x.range) || (p.x && p.x.range) || xAll;
        if (p.free && !(p.x && p.x.range)) layout['xaxis' + i].range = xRange;
        const items = p.labels.map(it => Object.assign({}, it, { ys: it.ys.map(tf) }));
        annotations.push(...endLabels(items, xRange, yRange, plotW, hpx, mr, xr, yr));
      }
    });
    layout.annotations = annotations;
    layout.shapes = shapes;
    Object.assign(layout, spec.layout || {});
    Plotly.react(el, traces, layout, CONFIG);
    return el;
  }
  function plotDiv(parent, cls = 'plot') {
    const div = document.createElement('div');
    div.className = cls;
    parent.appendChild(div);
    return div;
  }
  const line = (x, y, color, o) => Object.assign({ x, y, type: 'scatter', mode: 'lines', line: { color, width: 2 } }, o || {});
  const mark = (x, y, color, name, o) => Object.assign({ x: [x], y: [y], type: 'scatter', mode: 'markers', name, marker: { color, size: 9, line: { color: theme().bg, width: 1.5 } } }, o || {});

  // In a comparison, the selected design in the accent color and the others in gray, drawn under it
  function compareOrder() { return [...unique().filter(n => n !== current), current].filter(n => F.designs[n]); }
  function compareStyle(n, t) {
    const focus = n === current;
    return { color: focus ? t.a : t.ctx, width: focus ? 2.6 : 1.3, opacity: focus ? 1 : 0.75, focus };
  }

  ///// Derived numbers

  // Robustness of a speed polar: where the sink rate is within `frac` of its minimum, and where L/D >= 6,
  // interpolated linearly between the polar's points
  function robustness(polar) {
    const V = polar.speed, s = polar.sink_rate, CL = polar.CL, el = polar.elevator, LD = polar.LD;
    const idx = V.map((_, k) => k).filter(k => ok(V[k]) && ok(s[k]));
    if (idx.length < 3) return null;
    const fine = { V: [], s: [], CL: [], el: [], LD: [] };
    const lerp = (a, b, u) => (ok(a) && ok(b) ? a + (b - a) * u : null);
    for (let m = 0; m + 1 < idx.length; m++) {
      const p = idx[m], q = idx[m + 1];
      for (let j = 0; j < 40; j++) {
        const u = j / 40;
        fine.V.push(lerp(V[p], V[q], u)); fine.s.push(lerp(s[p], s[q], u)); fine.CL.push(lerp(CL[p], CL[q], u));
        fine.el.push(lerp(el[p], el[q], u)); fine.LD.push(lerp(LD[p], LD[q], u));
      }
    }
    const last = idx[idx.length - 1];
    fine.V.push(V[last]); fine.s.push(s[last]); fine.CL.push(CL[last]); fine.el.push(el[last]); fine.LD.push(LD[last]);
    const N = fine.V.length;
    let kmin = 0;
    for (let k = 1; k < N; k++) if (fine.s[k] < fine.s[kmin]) kmin = k;
    const smin = Math.min(fine.s[kmin], ok(get(polar, 'min_sink', 'sink_rate')) ? polar.min_sink.sink_rate : Infinity);
    const band = frac => {
      const thr = smin * (1 + frac);
      let lo = kmin, hi = kmin;
      while (lo > 0 && fine.s[lo - 1] <= thr) lo--;
      while (hi < N - 1 && fine.s[hi + 1] <= thr) hi++;
      const els = fine.el.slice(lo, hi + 1).filter(ok);
      return {
        V: [fine.V[lo], fine.V[hi]], CL: [fine.CL[hi], fine.CL[lo]], atStall: lo === 0, atEnd: hi === N - 1,
        elevator: els.length ? Math.max(...els) - Math.min(...els) : null,
      };
    };
    const good = fine.LD.map((x, k) => (ok(x) && x >= 6 ? k : -1)).filter(k => k >= 0);
    const ld6 = good.length ? { V: [fine.V[good[0]], fine.V[good[good.length - 1]]], atStall: good[0] === 0, atEnd: good[good.length - 1] === N - 1 } : null;
    return { smin, b5: band(0.05), b10: band(0.10), ld6 };
  }
  // Labels of the optimizer's numbers that the page's analyses also give
  const climbOptLabel = p => `the optimizer's climb (${ok(p.climb_rate) && p.climb_rate - CLIMB_RATE_MIN < 0.005 ? 'at' : 'its'} ${CLIMB_RATE_MIN} m/s floor)`;
  const turnLabel = p => {
    const b = Math.abs(p.turn_sideslip);
    return `the optimizer's turn model${ok(b) ? `, sideslip ${f(b, 1)}°${b >= TURN_SIDESLIP_MAX - 0.05 ? ` at its ${TURN_SIDESLIP_MAX}° bound` : ` (its bound ${TURN_SIDESLIP_MAX}°)`}` : ''}`;
  };
  const rangeText = (r, n = 2) => (r ? `${r.atStall ? '≤' : ''}${f(r.V[0], n)}–${f(r.V[1], n)}${r.atEnd ? '+' : ''}` : '—');

  // The key numbers of a design, from its analyses where they ran and from the optimizer's results otherwise
  function keys(d) {
    const p = d.performance || {};
    const polar = d.polar;
    const ms = get(polar, 'min_sink') || {};
    const bg = get(polar, 'best_glide') || {};
    const cheap = get(d, 'power', 'mission_cheapest');
    const fast = get(d, 'power', 'fastest');
    return {
      mass: ok(get(d, 'mass', 'total')) ? d.mass.total : p.mass,
      span: get(d, 'geometry', 'wing_span') ?? p.span,
      area: get(d, 'geometry', 'wing_area') ?? p.wing_area,
      AR: get(d, 'geometry', 'wing_aspect_ratio') ?? p.wing_aspect_ratio,
      sink: ms.sink_rate ?? p.sink_rate,
      sinkSpeed: ms.speed ?? p.speed,
      sinkSource: ok(ms.sink_rate) ? 'this page\'s analysis' : 'the optimizer\'s',
      sinkOpt: p.sink_rate, // At the optimizer's design point
      sinkOptSpeed: p.speed,
      // The page's min sink and the optimizer's differ by more than 5%
      sinkDiffers: ok(ms.sink_rate) && ok(p.sink_rate) && Math.abs(ms.sink_rate / p.sink_rate - 1) > 0.05,
      CL: ms.CL ?? p.CL,
      LD: bg.LD,
      LDspeed: bg.speed,
      climb: fast ? fast.climb_rate : null, // The fastest, full throttle: this page's analysis
      climbSpeed: fast ? fast.airspeed : null,
      climbOpt: p.climb_rate, // The optimizer's climb, which its floor holds up
      climbOptSpeed: p.climb_speed,
      flight: cheap ? cheap.flight_time.map(x => (ok(x) ? x / 60 : null)) : null,
      ascent: p.total_ascent, // [m] climbed per charge in still air, in the newer designs' results
      heights: cheap ? cheap.heights : LAUNCH,
      stall: get(polar, 'stall', 'speed'),
      thermal: get(d, 'circling', 'midday', 'best', 'climb_rate'),
      thermalEarly: get(d, 'circling', 'early_morning', 'best', 'climb_rate'),
      sm: get(d, 'stability', 'neutral_points', 'AeroBuildup', 'static_margin'),
      smOpt: p.static_margin,
      xnp: get(d, 'stability', 'neutral_points', 'AeroBuildup', 'x_np') ?? p.x_np,
      xcg: get(d, 'mass', 'cg', 0) ?? p.x_cg,
    };
  }

  // Leading edges root to tip, trailing edges tip to root: a closed outline of a surface in coordinates (i, j)
  // (0 x, 1 y, 2 z), mirrored to the left side with `mirror`
  function outline(secs, i, j, mirror) {
    const pts = [...secs.map(s => [s.le[i], s.le[j]]), ...[...secs].reverse().map(s => [s.te[i], s.te[j]])];
    pts.push(pts[0]);
    return pts.map(([a, b]) => [mirror && i === 1 ? -a : a, mirror && j === 1 ? -b : b]);
  }

  // The trimmed lift curve (data.lift_curve): stretches where C_L falls as alpha rises, below the stall
  // (alphaStall, the polar's: the highest lift before it falls 5%; else the curve's highest C_L), as
  // [alpha0, alpha1] [deg]
  function liftDips(lc, alphaStall) {
    const a = lc.alpha, c = lc.CL, bands = [];
    let kmax = -1;
    for (let k = 0; k < a.length; k++) {
      if (!ok(c[k]) || !ok(a[k]) || (ok(alphaStall) && a[k] > alphaStall + 1e-9)) continue;
      if (kmax < 0 || c[k] > c[kmax]) kmax = k;
    }
    for (let k = 0; k + 1 <= kmax; k++) {
      if (!ok(c[k]) || !ok(c[k + 1])) continue;
      if (c[k + 1] <= c[k]) {
        const last = bands[bands.length - 1];
        if (last && Math.abs(last[1] - a[k]) < 1e-9) last[1] = a[k + 1]; else bands.push([a[k], a[k + 1]]);
      }
    }
    return { bands, alphaMax: kmax >= 0 ? a[kmax] : null, CLmax: kmax >= 0 ? c[kmax] : null };
  }
  // The speeds [m/s] the curve flies over an alpha band
  function bandSpeeds(lc, band) {
    const v = lc.alpha.map((x, k) => (x >= band[0] - 1e-9 && x <= band[1] + 1e-9 ? lc.speed[k] : null)).filter(ok);
    return v.length ? [Math.min(...v), Math.max(...v)] : null;
  }
  const dipShapes = (bands, t) => bands.map(b => ({ type: 'rect', x0: b[0], x1: b[1], y0: 0, y1: 1, yref: 'domain', fillcolor: rgba(t.b, 0.18), line: { width: 0 }, layer: 'below' }));
  const dipLabels = (bands, t) => bands.map((b, k) => label((b[0] + b[1]) / 2, 0, 'lift dip', t.b, { yref: 'domain', yanchor: 'bottom', xanchor: 'center', xshift: 0, yshift: 2 + 14 * (k % 2) }));
  // An elevator axis [deg] clipped to the ruddervators' travel, with the travel marked where it shows
  function travelAxis(panel, r, t) {
    if (!r) return;
    const T = RUDDERVATOR_TRAVEL, lo = Math.max(r[0], -T - 2), hi = Math.min(r[1], T + 2);
    panel.y = { range: [lo, hi] };
    for (const v of [-T, T]) {
      if (v < lo || v > hi) continue;
      panel.shapes = (panel.shapes || []).concat([hline(v, t.ctx, 'dash')]);
      panel.ann = (panel.ann || []).concat([label(1, v, `ruddervator travel ${v > 0 ? '+' : '−'}${T}°`, t.ink2, { xref: 'domain', xanchor: 'right', yanchor: v > 0 ? 'top' : 'bottom', xshift: -2 })]);
    }
  }
  // A speed range to draw the elevator over: the slow end of the curve to 3 times the min-sink speed
  function lcSpeedRange(curves, msSpeed) {
    const lo = minOf(curves.map(lc => lc.speed)), hi = maxOf(curves.map(lc => lc.speed));
    return [0.95 * lo, Math.min(hi * 1.02, ok(msSpeed) ? 3 * msSpeed : hi)];
  }

  // Where a circling polar's trimmed glides start and end over its sweep of bank angles, and why they stop
  function circlingEndText(c, who) {
    if (!c) return '';
    const m = c.midday, b = m.bank_angle;
    const idx = b.map((_, k) => k).filter(k => ok(m.sink_rate[k]));
    if (!idx.length) return `${who} trim found no steady turn at any bank.`;
    const throw_ = k => Math.abs(m.elevator[k] || 0) + Math.abs(m.rudder[k] || 0); // Of one ruddervator: elevator plus rudder
    const why = k => (throw_(k) >= 0.95 * RUDDERVATOR_TRAVEL
      ? `where the ruddervators reach their ±${RUDDERVATOR_TRAVEL}° travel (elevator plus rudder ${f(throw_(k), 1)}°)`
      : `with elevator plus rudder at ${f(throw_(k), 1)}° of the ruddervators’ ±${RUDDERVATOR_TRAVEL}°: past it no steady turn trims at any speed below the stall`);
    const lo = idx[0], hi = idx[idx.length - 1];
    let text = `${who} curves run from ${f(b[lo], 0)}° to ${f(b[hi], 0)}° bank.`;
    if (hi < b.length - 1) text += ` They end at ${f(b[hi], 0)}°, ${why(hi)}.`;
    if (lo > 0) text += ` Below ${f(b[lo], 0)}° no turn trimmed either.`;
    return text;
  }

  ///// Tabs

  const TABS = {};

  // 1. Overview: the 2023 one-pager's contents
  TABS.overview = (el, d) => {
    const k = keys(d), p = d.performance || {}, P = d.params || {};
    const flight = k.flight;
    block(el, `<h2>${esc(long(d.name))}</h2>
      <div class="cards">
        ${card('All-up mass', f(1e3 * k.mass, 1), 'g')}
        ${card('Span', f(k.span, 2), 'm')}
        ${card('Wing area', f(k.area, 3), 'm²')}
        ${card('Aspect ratio', f(k.AR, 1), '')}
        ${card('Minimum sink', f(k.sink, 3), 'm/s', `${k.sinkSource}: at ${f(k.sinkSpeed, 2)} m/s, C<sub>L</sub> ${f(k.CL, 2)}${k.sinkSource !== 'the optimizer\'s' ? `. <span class="${k.sinkDiffers ? 'bad' : ''}">The optimizer's: ${f(k.sinkOpt, 3)} m/s at ${f(k.sinkOptSpeed, 2)} m/s${k.sinkDiffers ? ', more than 5% off' : ''}</span>` : ''}`)}
        ${card('Best glide ratio', f(k.LD, 1), '', ok(k.LDspeed) ? `L/D at ${f(k.LDspeed, 2)} m/s` : '')}
        ${card('Fastest climb', f(k.climb, 2), 'm/s', `this page's analysis: full throttle, at ${f(k.climbSpeed, 2)} m/s. ${climbOptLabel(p).replace(/^t/, 'T')}: ${f(k.climbOpt, 2)} m/s`)}
        ${ok(k.ascent) ? card('Height climbed per charge', f(k.ascent, 0), 'm', 'in still air, on the motor (the optimizer\'s)') : ''}
        ${card('Flight time per charge', flight ? f(flight[1], 0) : '—', 'min', flight ? `climbs to ${k.heights[1]} m on the cheapest climb, glides down in still air; ${k.heights[0]} m: ${f(flight[0], 0)} min, ${k.heights[2]} m: ${f(flight[2], 0)} min` : 'the mission analysis is not available')}
      </div>`);
    block(el, '<h2>Drawing sheet</h2>', div => {
      if (!d.drawing) { div.insertAdjacentHTML('beforeend', na(d, 'drawing', 'The drawing sheet')); return; }
      const fig = document.createElement('figure');
      fig.innerHTML = `<img class="sheet" alt="Drawing sheet of ${esc(long(d.name))}: three views with dimensions" src="data:image/png;base64,${d.drawing}"><figcaption>Click to enlarge. Drawn from the design's parameters by <code>feather/drawing.py</code>.</figcaption>`;
      div.appendChild(fig);
      $('img', fig).onclick = () => enlarge($('img', fig).src);
    });
    const props = [
      ['Mass, all up', f(1e3 * k.mass, 1), 'g'],
      [`Minimum sink rate (${k.sinkSource})`, f(k.sink, 3), 'm/s'],
      ['… at airspeed', f(k.sinkSpeed, 2), 'm/s'],
      ['… at C<sub>L</sub>', f(k.CL, 3), '–'],
      ['… at angle of attack', f(get(d, 'polar', 'min_sink', 'alpha') ?? p.alpha, 2), 'deg'],
      ['… with elevator', f(get(d, 'polar', 'min_sink', 'elevator') ?? p.elevator, 2), 'deg'],
      ['… wing Reynolds number', (r => (ok(r) ? `${f(r / 1e3, 1)}k` : '—'))(get(d, 'polar', 'min_sink', 'reynolds') ?? p.reynolds), '–'],
      ['Minimum sink rate (the optimizer\'s, at its design point)', `${k.sinkDiffers ? '<span class="bad" title="more than 5% from this page\'s">≠</span> ' : ''}${f(p.sink_rate, 3)}`, 'm/s'],
      ['… at airspeed', f(p.speed, 2), 'm/s'],
      ['Best glide ratio L/D', f(k.LD, 1), '–'],
      ['… at airspeed', f(k.LDspeed, 2), 'm/s'],
      ['Stall speed (trimmed)', f(k.stall, 2), 'm/s'],
      ['Static margin (this page\'s analysis, AeroBuildup)', pct(k.sm), '% MAC'],
      ['… the optimizer\'s', pct(p.static_margin), '% MAC'],
      [`Neutral point x<sub>np</sub> (${ok(get(d, 'stability', 'neutral_points', 'AeroBuildup', 'x_np')) ? 'this page\'s analysis' : 'the optimizer\'s'})`, f(k.xnp, 4), 'm'],
      ['CG x<sub>cg</sub>', f(k.xcg, 4), 'm'],
      ['C<sub>nβ</sub>', f(p.Cnb, 4), '1/rad'],
      ['C<sub>lβ</sub>', f(p.Clb, 4), '1/rad'],
      ['Spiral parameter', f(p.spiral_parameter, 2), '–'],
      ['Horizontal tail volume', f(p.horizontal_tail_volume, 3), '–'],
      ['Vertical tail volume', f(p.vertical_tail_volume, 4), '–'],
      [`Turn at 25° bank (${turnLabel(p)}): sink rate`, f(p.turn_sink_rate, 3), 'm/s'],
      ['… radius', f(p.turn_radius, 2), 'm'],
      ['Best climb in a midday thermal', f(k.thermal, 2), 'm/s'],
      ['… in an early-morning thermal', f(k.thermalEarly, 2), 'm/s'],
      ['Fastest climb, full throttle (this page\'s analysis)', f(k.climb, 2), 'm/s'],
      [climbOptLabel(p).replace(/^t/, 'T'), f(k.climbOpt, 2), 'm/s'],
      ...(ok(k.ascent) ? [['Height climbed per charge (optimizer)', f(k.ascent, 0), 'm']] : []),
      ['Dive speed V<sub>D</sub>', f(p.dive_speed, 1), 'm/s'],
      ['NeuralFoil confidence at min sink', f(p.confidence, 2), '–'],
    ];
    const mass = get(d, 'mass', 'parts');
    const massRows = mass ? [...mass].sort((a, b) => b.mass - a.mass).map(m => row([esc(partName(m.name)), f(1e3 * m.mass, 2), pct(m.mass / d.mass.total)])) : [];
    if (mass) massRows.push(row(['<b>Total</b>', `<b>${f(1e3 * d.mass.total, 2)}</b>`, '100.0']));
    block(el, `<div class="grid2">
      <div><h2>Overall properties</h2>${table(['Quantity', { text: 'Value', cls: 'num' }, { text: 'Unit', cls: 'unit' }], props.map(([q, v, u]) => row([q, v, { text: u, cls: 'unit' }])), 'narrow')}<p class="meta">From this page's analyses where they ran. C<sub>nβ</sub>, C<sub>lβ</sub>, the spiral parameter, the tail volumes, the 25° turn, V<sub>D</sub> and the confidence are the optimizer's (<code>designs/*.performance.json</code>), as are the drawing sheet's numbers.</p></div>
      <div><h2>Mass breakdown</h2>${mass ? table(['Part', { text: 'Mass [g]', cls: 'num' }, { text: 'Share [%]', cls: 'num' }], massRows, 'narrow') : na(d, 'mass', 'The mass breakdown')}</div>
    </div>`);
    block(el, `<div class="grid2">
      <div><h2>Flight dynamics</h2>${modesTable(d)}${modesNote(d)}</div>
      <div><h2>Construction and control</h2><div class="text">${construction(d)}</div></div>
    </div>`);
  };

  function modesTable(d) {
    const modes = get(d, 'stability', 'modes');
    if (!modes) return na(d, 'stability', 'The modes');
    const names = { phugoid: 'Phugoid', short_period: 'Short period', roll_subsidence: 'Roll', dutch_roll: 'Dutch roll', spiral: 'Spiral' };
    const rows = modes.map(m => {
      const re = get(m, 'eigenvalue', 'real'), im = get(m, 'eigenvalue', 'imag');
      const half = ok(m.time_constant) ? m.time_constant * Math.LN2 : null;
      const twice = ok(m.time_to_double) ? m.time_to_double : null;
      return row([names[m.mode] || esc(m.mode), Math.abs(im) > 1e-9 ? `${sig(re, 3)} ± ${sig(Math.abs(im), 3)}i` : sig(re, 3), f(m.damping_ratio, 3), ok(m.frequency) && m.frequency > 0 ? f(m.frequency, 3) : '—', half != null ? sig(half, 3) : twice != null ? `<span class="bad">(${sig(twice, 3)})</span>` : '—']);
    });
    return table(['Mode', { text: 'Eigenvalue λ [1/s]', cls: 'num' }, { text: 'Damping ratio', cls: 'num' }, { text: 'Frequency [Hz]', cls: 'num' }, { text: 'Time to half (or double) [s]', cls: 'num' }], rows, 'modes');
  }
  // What the modes table needs said: the overdamped modes, and why the phugoid is slow
  function modesNote(d) {
    const modes = get(d, 'stability', 'modes');
    if (!modes) return '';
    const out = ['Rigid-body modes at the minimum-sink trim (AeroBuildup\'s stability derivatives); a pair of complex roots shows as λ = Re ± Im·i. Time to half (or, in parentheses, to double): ln 2 / |Re λ|.'];
    const over = modes.filter(m => ['phugoid', 'short_period', 'dutch_roll'].includes(m.mode) && !(Math.abs(get(m, 'eigenvalue', 'imag')) > 1e-9));
    if (over.length) out.push(`${over.map(m => ({ phugoid: 'The phugoid', short_period: 'The short period', dutch_roll: 'The Dutch roll' })[m.mode]).join(' and ')} ${over.length > 1 ? 'are' : 'is'} overdamped: two real roots, of which the table shows the slower.`);
    const ph = modes.find(m => m.mode === 'phugoid');
    const im = ph && Math.abs(get(ph, 'eigenvalue', 'imag'));
    const m = get(d, 'mass', 'total') ?? get(d, 'performance', 'mass'), S = get(d, 'geometry', 'wing_area'), c = get(d, 'geometry', 'wing_mac');
    const V = get(d, 'polar', 'min_sink', 'speed') ?? get(d, 'performance', 'speed');
    if (im > 1e-9 && ok(m) && ok(S) && ok(c) && ok(V)) {
      const T = 2 * Math.PI / im, TL = Math.PI * Math.SQRT2 * V / G, mu = 2 * m / (RHO * S * c);
      out.push(`<b>The phugoid is slow:</b> its period, ${f(T, 2)} s, is ${f(T / TL, 1)} times Lanchester's π√2·V/g = ${f(TL, 2)} s at V = ${f(V, 2)} m/s. Lanchester's period holds for a heavy airplane; this one is light for its wing: its relative density μ = 2m/(ρ S c̄) is ${f(mu, 1)}, where full-size airplanes run 20–100. At so low a μ the pitch damping couples into the phugoid and lengthens it. Not a bug: for the 2026 design (3.64 s against 1.22 s) it was checked against AeroSandbox's linearized matrix.`);
    }
    return `<p class="meta">${out.join(' ')}</p>`;
  }

  // A wing of the constructions of 2026-12-27, in words (feather/constructions.py's docstring)
  function constructionText(d) {
    const P = d.params || {}, k = kindOf(d), cs = P.construction_settings || {}, mm = x => f(1e3 * x, 0);
    const n = capLayers({ cap_layers: P.cap_layers, ...d.geometry }).n[0], strip = esc((cs.cap_stock || 'strip 0.3 x 3 mm').replace(/^(strip|rod) (.*)$/, '$2 carbon $1'));
    const caps = `spar caps of ${strip}, ${n > 1 ? `${f(n, Number.isInteger(n) ? 0 : 1)} layers at the root, stacked and staggered` : 'one layer'}, on a vertical-grain balsa web`;
    const ribs = `Cricut-cut balsa ribs every ${mm(P.rib_spacing)} mm, their tails capped with carbon`;
    return `<b>Wing (${KIND_NAME[k]}, ${KIND_TEXT[k]}):</b> ` + {
      A: `${ribs}; ${caps}; a 1/64 in balsa D-box over riblets every ${mm(P.riblet_spacing)} mm; a carbon trailing-edge strip; heat-shrunk Mylar on top aft of the spar, the bottom open there.`,
      "A'": `${ribs}; ${caps}; a 1/64 in balsa D-box over riblets every ${mm(P.riblet_spacing)} mm; a carbon trailing-edge strip; heat-shrunk Mylar top and bottom, glued to every rib.`,
      H: `a hot-wired ${esc(cs.foam || 'EPS')} nose under one ply of glass, the ${caps} at its aft face; aft of the spar ${ribs.replace(/^C/, 'c')}, Mylar on top, the bottom open.`,
      "B'": `a hot-wired ${esc(cs.foam || 'EPS')} core with carbon tissue on both faces, vacuum-bagged on Mylar sheets, with ${caps} in a slot at the spar.`,
      B: `a hot-wired ${esc(cs.foam || 'EPS')} core with one ply of glass a face, vacuum-bagged on Mylar sheets, with ${caps} in a slot at the spar.`,
    }[k];
  }

  function construction(d) {
    const P = d.params || {}, p = d.performance || {}, g = d.geometry || {};
    const mm = x => f(1e3 * x, 1);
    const spar = isNew(d) ? [] : (P.spar_diameters || []).filter(x => x > 0); // The 2026-12-27 constructions' caps: in the wing's text
    const ws = g.wing || [];
    const taper = ws.length > 1 ? ws[ws.length - 1].chord / ws[0].chord : null;
    const wing = {
      built_up: `<b>Wing:</b> built up: balsa ribs (1/16 in, 2 in apart), leading and trailing edges, and a D-tube of ${mm(P.dtube_thickness)} mm balsa sheet from the spar round the nose, covered with Polyspan.`,
      foam_core: `<b>Wing:</b> a core of ${f(P.foam_density, 0)} kg/m³ EPS cut with a hot wire on printed templates, covered with tissue, with a balsa trailing-edge strip.`,
      xps_core: `<b>Wing:</b> a core of ${f(P.foam_density, 0)} kg/m³ XPS (Foamular 150) cut with a CNC hot wire, covered with tissue, with a balsa trailing-edge strip.`,
      cast_foam: `<b>Wing:</b> cast from ${f(P.foam_density, 0)} kg/m³ pour foam in 3D-printed molds around the spar (the 2023 concept).`,
    }[P.wing_construction] || (isNew(d) ? constructionText(d) : `<b>Wing:</b> ${esc(P.wing_construction || 'unknown construction')}.`);
    const parts = [
      wing,
      `Its planform: ${f(p.span ?? P.span, 2)} m span, ${f(1e3 * P.wing_root_chord, 0)} mm root chord, ${ok(taper) ? `${f(1e3 * ws[ws.length - 1].chord, 0)} mm at the tip (tip/root chord ratio ${f(taper, 2)})` : ''}, ${f(P.wing_dihedral, 1)}° dihedral; ${g.wing_airfoil_figures ? `a root airfoil ${pct(g.wing_airfoil_figures.root.thickness)}% thick with ${pct(g.wing_airfoil_figures.root.camber)}% camber, blended linearly along the span to a tip airfoil ${pct(g.wing_airfoil_figures.tip.thickness)}% thick with ${pct(g.wing_airfoil_figures.tip.camber)}% camber` : `one optimized airfoil, ${pct(p.airfoil_max_thickness)}% thick with ${pct(p.airfoil_max_camber)}% camber`}.`,
      spar.length ? `<b>Spar:</b> pultruded carbon tubes stepped down from ${mm(spar[0])} mm at the root to ${mm(spar[spar.length - 1])} mm, ending at ${f(100 * (g.spar_end ?? NaN), 0)}% of the half-span.` : '',
      `<b>Tail:</b> a V-tail of ${f(P.vtail_dihedral, 1)}° dihedral and aspect ratio ${f(P.vtail_aspect_ratio, 1)}, ${P.vtail_skin ? `sandwich panels of a ${mm(P.vtail_sheet_thickness)} mm ${esc(P.vtail_core || 'balsa')} core under ${esc(P.vtail_skin)} skins at ±45°` : `flat-plate panels of ${mm(P.vtail_sheet_thickness)} mm balsa sheet`}; on a carbon-tube boom from the nose to the tail, ${f(p.boom_length, 3)} m long.`,
      `<b>Propulsion:</b> the EX1103 6000 kV motor on a 1S ${f((P.battery_capacity || 540) / 3.6, 0)} mAh LiPo${P.battery_capacity ? ' (its capacity sized by the optimizer)' : ' (the pack on hand)'}, ${P.folding_propeller ? 'with a folding propeller (HyperFlight’s 5.5 × 3.3 in blades in a 25.5 mm spinner, on a hub on the motor’s shaft), which folds back along the pod in the glide' : 'with a rigid GWS EP-5030 5 × 3 in propeller, which stops or windmills in the glide and adds about a fifth of the drag at minimum sink'}.`,
      `<b>Control:</b> no control surfaces on the wing. The two ruddervators of the V-tail work as elevator and rudder, driven by the brick's two linear servos (it also holds the receiver, ESC and flight controller) through Spectra-line linkages.`,
    ];
    return parts.filter(Boolean).map(s => `<p>${s}</p>`).join('');
  }

  function enlarge(src) {
    const box = document.createElement('div');
    box.className = 'lightbox';
    box.innerHTML = `<img alt="Drawing sheet, enlarged" src="${src}">`;
    const close = () => { box.remove(); removeEventListener('keydown', onKey); };
    const onKey = e => { if (e.key === 'Escape') close(); };
    box.onclick = close;
    addEventListener('keydown', onKey);
    document.body.appendChild(box);
  }

  // 2. Compare: every design's key numbers and polars
  TABS.compare = el => {
    const t = theme();
    const names = unique();
    const K = Object.fromEntries(names.map(n => [n, keys(F.designs[n])]));
    const R = Object.fromEntries(names.map(n => {
      try { return [n, F.designs[n].polar ? robustness(F.designs[n].polar) : null]; } catch (e) { console.warn(e); return [n, null]; }
    }));
    const head = ['Quantity', { text: 'Unit', cls: 'unit' }, ...names.map(n => ({ text: esc(groupName(n)), cls: `num pick${n === current ? ' focus' : ''}" data-design="${esc(n)}` }))];
    const qrow = (q, unit, fn) => `<tr><th>${q}</th><td class="unit">${unit}</td>${names.map(n => `<td class="num${n === current ? ' focus' : ''}">${(() => { try { return fn(K[n], R[n], F.designs[n]); } catch (e) { return '—'; } })()}</td>`).join('')}</tr>`;
    const group = (text) => `<tr class="group"><th colspan="${names.length + 2}">${text}</th></tr>`;
    const flag = '<span class="bad" title="this page\'s and the optimizer\'s differ by more than 5%">≠</span> ';
    const pageSink = (k, d) => ok(get(d, 'polar', 'min_sink', 'sink_rate'));
    const massDiffers = names.some(n => ok(get(F.designs[n], 'mass', 'total')) && ok(get(F.designs[n], 'performance', 'mass')) && Math.abs(F.designs[n].mass.total / F.designs[n].performance.mass - 1) > 1e-3);
    const wingMass = d => { const ps = get(d, 'mass', 'parts'); return ps ? ps.filter(q => /^wing/.test(q.name)).reduce((s, q) => s + q.mass, 0) : null; };
    const rows = [
      qrow(massDiffers ? 'Mass (this page\'s mass model)' : 'Mass', 'g', k => f(1e3 * k.mass, 1)),
      ...(massDiffers ? [qrow('… the optimizer\'s', 'g', (k, r, d) => f(1e3 * get(d, 'performance', 'mass'), 1))] : []),
      qrow('Wing structure (every part of the wing, spar included)', 'g', (k, r, d) => f(1e3 * wingMass(d), 1)),
      ...(names.some(n => isNew(F.designs[n])) ? [qrow('Hands-on hours to build the wing (constructions of 2026-12-27)', 'h', (k, r, d) => (isNew(d) ? f(get(d, 'performance', 'build_hours'), 1) : '—'))] : []),
      qrow('Span', 'm', k => f(k.span, 2)),
      qrow('Wing area', 'm²', k => f(k.area, 3)),
      qrow('Aspect ratio', '–', k => f(k.AR, 1)),
      qrow('Minimum sink rate (this page\'s analysis)', 'm/s', (k, r, d) => (pageSink(k, d) ? `${k.sinkDiffers ? flag : ''}${f(k.sink, 3)}` : '—')),
      qrow('… at airspeed', 'm/s', (k, r, d) => (pageSink(k, d) ? f(k.sinkSpeed, 2) : '—')),
      qrow('Minimum sink rate (the optimizer\'s, at its design point)', 'm/s', k => `${k.sinkDiffers ? flag : ''}${f(k.sinkOpt, 3)}`),
      qrow('… at airspeed', 'm/s', k => f(k.sinkOptSpeed, 2)),
      qrow('Best L/D', '–', k => f(k.LD, 1)),
      qrow('Stall speed', 'm/s', k => f(k.stall, 2)),
      qrow('Fastest climb, full throttle (this page\'s analysis)', 'm/s', k => f(k.climb, 2)),
      qrow(`The optimizer's climb (its floor: ${CLIMB_RATE_MIN} m/s)`, 'm/s', k => f(k.climbOpt, 2)),
      qrow(`Flight time per charge, ${LAUNCH[1]} m climbs`, 'min', k => (k.flight ? f(k.flight[1], 0) : '—')),
      ...(names.some(n => ok(K[n].ascent)) ? [qrow('Height climbed per charge (the optimizer\'s)', 'm', k => f(k.ascent, 0))] : []),
      qrow('Best climb, midday thermal', 'm/s', k => f(k.thermal, 2)),
      qrow('Best climb, early-morning thermal', 'm/s', k => f(k.thermalEarly, 2)),
      qrow('Static margin (this page\'s analysis, AeroBuildup)', '% MAC', k => pct(k.sm)),
      qrow('… the optimizer\'s', '% MAC', k => pct(k.smOpt)),
      group('Robustness, from the speed polar (≤: reaches the stall end of the polar; +: its fast end)'),
      qrow('Speeds within 5% of min sink', 'm/s', (k, r) => rangeText(r && r.b5)),
      qrow('… C<sub>L</sub> range', '–', (k, r) => (r ? `${f(r.b5.CL[0], 2)}–${f(r.b5.CL[1], 2)}` : '—')),
      qrow('… elevator travel', 'deg', (k, r) => (r ? f(r.b5.elevator, 2) : '—')),
      qrow('Speeds within 10% of min sink', 'm/s', (k, r) => rangeText(r && r.b10)),
      qrow('… C<sub>L</sub> range', '–', (k, r) => (r ? `${f(r.b10.CL[0], 2)}–${f(r.b10.CL[1], 2)}` : '—')),
      qrow('… elevator travel', 'deg', (k, r) => (r ? f(r.b10.elevator, 2) : '—')),
      qrow('Speeds with L/D ≥ 6', 'm/s', (k, r) => rangeText(r && r.ld6, 1)),
      qrow('… width', 'm/s', (k, r) => (r && r.ld6 ? f(r.ld6.V[1] - r.ld6.V[0], 1) : '—')),
    ];
    const tdiv = block(el, `<h2>Key numbers</h2><p class="meta">Click a design's name to select it. A design saved under several names (the same parameters) has one column. Where a number has two sources, the row says which: this page's analyses, run on the saved design, or the optimizer's own model at its design point; ${flag}marks a design whose two minimum sink rates differ by more than 5%. The ranges are interpolated linearly along each design's speed polar, which runs from 1.02 times the trimmed stall speed to 3 times the minimum-sink speed.</p><div class="scroll"><table class="wide"><thead><tr>${head.map(h => (typeof h === 'string' ? `<th>${h}</th>` : `<th class="${h.cls}">${h.text}</th>`)).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>`);
    tdiv.querySelectorAll('th[data-design]').forEach(th => (th.onclick = () => select(th.dataset.design)));

    block(el, '<h2>Speed polars</h2>', div => {
      const order = compareOrder().filter(n => F.designs[n].polar);
      const panels = [
        { title: 'Sink rate [m/s]', key: 'sink_rate' },
        { title: 'Glide ratio L/D [–]', key: 'LD' },
      ].map(pn => {
        const traces = [], labels = [];
        for (const n of order) {
          const pol = F.designs[n].polar, st = compareStyle(n, t);
          traces.push(line(pol.speed, pol[pn.key], st.color, { name: groupName(n), opacity: st.opacity, line: { color: st.color, width: st.width } }));
          const ys = pol[pn.key].filter(ok);
          labels.push({ xs: pol.speed, ys: pol[pn.key], text: groupName(n), color: st.color, bold: st.focus });
          if (pn.key === 'sink_rate' && pol.min_sink) traces.push(mark(pol.min_sink.speed, pol.min_sink.sink_rate, st.color, `${groupName(n)}: min sink`, { marker: { color: st.color, size: st.focus ? 9 : 6, line: { color: t.bg, width: 1 } } }));
        }
        const all = order.map(n => F.designs[n].polar[pn.key]);
        const mins = order.map(n => get(F.designs[n].polar, 'min_sink', 'sink_rate')).filter(ok);
        const yr = pn.key === 'sink_rate' ? [0, Math.min(maxOf(all) * 1.02, Math.max(1, 1.5 * maxOf(mins)))] : range(all, 0.05);
        return { title: pn.title, traces, labels, y: { range: yr }, shapes: pn.key === 'LD' ? [hline(6, t.ctx)] : [], ann: pn.key === 'LD' ? [label(0, 6, 'L/D = 6', t.ctx, { xref: 'domain', yanchor: 'bottom', xshift: 2 })] : [] };
      });
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panels, panelPx: narrow() ? 230 : 280 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Trimmed straight glides; the dots mark each design's minimum sink. The selected design is in color, the others in gray. The sink-rate axis stops at 1 m/s, or 1.5 times the highest minimum.</p>`);
    });

    block(el, '<h2>Trimmed lift curves</h2>', div => {
      const order = compareOrder().filter(n => F.designs[n].lift_curve);
      if (!order.length) { div.insertAdjacentHTML('beforeend', '<div class="na">The trimmed lift curves: not available in this data.</div>'); return; }
      const mk = (title, xk, yk) => {
        const traces = [], labels = [];
        for (const n of order) {
          const lc = F.designs[n].lift_curve, st = compareStyle(n, t);
          traces.push(line(lc[xk], lc[yk], st.color, { name: groupName(n), opacity: st.opacity, line: { color: st.color, width: st.width } }));
          labels.push({ xs: lc[xk], ys: lc[yk], text: groupName(n), color: st.color, bold: st.focus });
        }
        return { title, traces, labels };
      };
      const p1 = Object.assign(mk('Trimmed lift coefficient C<sub>L</sub> [–]', 'alpha', 'CL'), { free: true, xtitle: 'Angle of attack [deg]' });
      const p2 = Object.assign(mk('Elevator to trim, trailing edge down [deg]', 'speed', 'elevator'), { free: true, xtitle: 'Airspeed [m/s]' });
      const sel = F.designs[current].lift_curve;
      if (sel) {
        const { bands } = liftDips(sel, get(F.designs[current].polar, 'stall', 'alpha'));
        const sb = bands.map(b => bandSpeeds(sel, b)).filter(Boolean);
        p1.shapes = dipShapes(bands, t); p1.ann = dipLabels(bands, t);
        p2.shapes = dipShapes(sb, t); p2.ann = dipLabels(sb, t);
      }
      p2.x = { range: lcSpeedRange(order.map(n => F.designs[n].lift_curve), maxOf(order.map(n => get(F.designs[n].polar, 'min_sink', 'speed')))) };
      // The axis spans the glides below each design's stall: past it the elevator hooks down to its travel
      travelAxis(p2, range(order.map(n => {
        const lc = F.designs[n].lift_curve, sa = get(F.designs[n].polar, 'stall', 'alpha');
        return lc.elevator.map((v, k) => (lc.speed[k] <= p2.x.range[1] && (!ok(sa) || lc.alpha[k] <= sa) ? v : null));
      }), 0.05), t);
      chart(plotDiv(div), { panels: [p1, p2], gap: 84, panelPx: narrow() ? 220 : 270 });
      const missing = unique().filter(n => !F.designs[n].lift_curve);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Trimmed straight glides on the undeformed wing. The shaded bands mark where the selected design's C<sub>L</sub> falls as α rises, below its highest C<sub>L</sub>: a flat spot in its elevator–speed relation.${missing.length ? ` Not available for: ${missing.map(n => esc(groupName(n))).join(', ')}.` : ''}</p>`);
    });

    block(el, '<h2>Planforms</h2>', div => {
      const order = compareOrder().filter(n => F.designs[n].geometry);
      const traces = [], labels = [];
      let xmin = Infinity, xmax = -Infinity, ymax = 0;
      for (const n of order) {
        const g = F.designs[n].geometry, st = compareStyle(n, t);
        // The right half only, so that each outline reads; the V-tail behind
        for (const secs of [g.wing, g.vtail]) {
          const pts = outline(secs, 1, 0, false);
          traces.push(line(pts.map(q => q[0]), pts.map(q => q[1]), st.color, { name: groupName(n), opacity: st.opacity, line: { color: st.color, width: st.focus ? 2.2 : 1.1 }, hoverinfo: 'name', fill: st.focus ? 'toself' : 'none', fillcolor: rgba(t.a, 0.1) }));
          for (const q of pts) { xmin = Math.min(xmin, q[1]); xmax = Math.max(xmax, q[1]); ymax = Math.max(ymax, q[0]); }
        }
        const tip = g.wing[g.wing.length - 1];
        labels.push({ xs: [tip.te[1]], ys: [tip.te[0]], text: groupName(n), color: st.focus ? t.a : t.ink2, bold: st.focus });
      }
      const plot = plotDiv(div);
      const w = plot.clientWidth || 800, ml = narrow() ? 46 : 58, mr = narrow() ? 60 : 110;
      const xr = [-0.02, ymax * 1.03], yr = [xmax + 0.03, xmin - 0.03];
      const height = Math.round((w - ml - mr) * Math.abs(yr[1] - yr[0]) / (xr[1] - xr[0]) + 30 + 46);
      chart(plot, { xtitle: 'Spanwise y [m]', height, ml, mr, mt: 30, x: { range: xr, zeroline: false }, panels: [{ title: 'Right halves of the wings and V-tails, seen from above: chordwise x [m], nose up', traces, labels, y: { range: yr, scaleanchor: 'x', scaleratio: 1, zeroline: false } }] });
      div.insertAdjacentHTML('beforeend', '<p class="meta">At equal scales, x from each wing\'s root leading edge; labels at the wing tips.</p>');
    });

    block(el, '<h2>Circling polars</h2>', div => {
      const order = compareOrder().filter(n => F.designs[n].circling);
      const mk = (title, get_) => {
        const traces = [], labels = [];
        for (const n of order) {
          const c = F.designs[n].circling, st = compareStyle(n, t);
          const y = get_(c);
          traces.push(line(c.midday.bank_angle, y, st.color, { name: groupName(n), opacity: st.opacity, line: { color: st.color, width: st.width } }));
          const ys = y.filter(ok);
          labels.push({ xs: c.midday.bank_angle, ys: y, text: groupName(n), color: st.color, bold: st.focus });
        }
        return { title, traces, labels, y: { range: range(traces.map(tr => tr.y), 0.05) } };
      };
      const panels = [
        mk('Sink rate in the turn [m/s]', c => c.midday.sink_rate),
        mk('Turn radius [m]', c => c.midday.radius),
        mk('Climb rate, midday thermal [m/s]', c => c.midday.climb_rate),
        mk('Climb rate, early-morning thermal [m/s]', c => c.early_morning.climb_rate),
      ];
      chart(plotDiv(div), { xtitle: 'Bank angle [deg]', panels, panelPx: narrow() ? 190 : 220 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Steady banked glides, each at its own speed of least sink below the stall, trimmed by the ruddervators, circling about the center of an Allen thermal 30 m up (midday: w* = 1 m/s, z<sub>i</sub> = 500 m; early morning: w* = 0.5 m/s, z<sub>i</sub> = 100 m). Each curve spans the banks at which a steady turn trims; the steeper the bank, the faster the turn flies. ${circlingEndText(F.designs[current].circling, 'The selected design\'s')}${unique().some(n => !F.designs[n].circling) ? ` Not available for: ${unique().filter(n => !F.designs[n].circling).map(n => esc(groupName(n))).join(', ')}.` : ''}</p>`);
    });
  };

  // 2b. Constructions: the wings of 2026-12-27 (feather.constructions), each optimized with its own structure, mass,
  // section aerodynamics, aft flex and Peter's hands-on hours; and for the selected one, what sizes it
  const MEMBERS = {
    cap_compressive_strength: ['cap compression', 'Spar caps: compressive strength of the top stack’s outer fibre, at the ultimate load'],
    caps_fit: ['room for the web', 'The web’s depth between the caps’ stacks, over 5% of the chord: the stacks and skins must leave room for it'],
    cap_buckling_on_web: ['cap buckling on web', 'Spar caps: buckling of the top stack on the web as an elastic foundation, at the ultimate load'],
    web_shear_strength: ['web shear', 'Web: shear strength of the vertical-grain balsa, at the ultimate load'],
    web_shear_buckling: ['web shear buckling', 'Web: shear buckling of the orthotropic strip, at the ultimate load'],
    dbox_buckling_1g: ['D-box buckling, 1 g', 'D-box: the 1/64 in sheet on top must not buckle at 1 g, where its stiffness is counted'],
    dbox_shear_buckling: ['D-box shear buckling', 'D-box: its sheets must not buckle in shear between riblets under the torque at the dive speed, up to which its torsional stiffness is counted'],
    rib_tail_depth: ['rib tails, thinnest cut', 'Rib tails: the thinnest that can be cut over their depth (a judged limit of the Cricut)'],
    rib_tail_strength: ['rib tails', 'Rib tails: bending strain under the aft section’s ultimate load'],
    rib_tail_shear: ['rib tail shear', 'Rib tails: shear in the balsa between the two caps, at the aft section’s ultimate load'],
    rib_cap_wrinkling: ['rib cap wrinkling', 'Rib caps: the compressed one rippling on the balsa’s edge, under the aft section’s ultimate load and the film’s pull'],
    rib_tail_sideways: ['rib tails sideways', 'Rib tails: folding sideways at the aft section’s ultimate load, the compressed top edge held by the taut film'],
    covering_taut_1g: ['top film taut, 1 g', 'Top film: its shrink pre-strain exceeds the bending strain at 1 g'],
    te_strip_strength: ['TE strip', 'Trailing-edge strip: strength between ribs under the films’ pull'],
    te_strip_buckling: ['TE strip buckling', 'Trailing-edge strip: buckling between ribs, held by the films, under their spanwise pull'],
    nose_skin_wrinkling: ['nose ply wrinkling', 'Nose ply: face wrinkling on the foam, at the ultimate load'],
    face_wrinkling: ['face wrinkling', 'Skins: face wrinkling on the core, at the ultimate load'],
    core_shear: ['core shear', 'Core: shear in the aft section at the spar, at the aft section’s ultimate load'],
    core_cells_across: ['core cells across', 'Core: enough foam cells across its thinnest point to be a continuum'],
  };
  const TASKS = {
    setup: 'Set up board and jig', cricut_mat: 'Cricut mats', rib: 'Ribs', rib_cap: 'Rib caps', riblet: 'Riblets',
    tab_removal: 'Jig tabs off', cap_layer: 'Spar cap layers', web_piece: 'Web pieces', dbox_m: 'D-box sheeting',
    le_m: 'Leading edge', te_m: 'Trailing edge', sanding_m2: 'Sanding the frame', cover_panel: 'Film panels',
    cover_m2: 'Film: iron and shrink', cover_rib: 'Bottom film to ribs', join: 'Join halves, tips',
    hotwire_setup: 'Hot-wire setups', hotwire_pass: 'Hot-wire passes', slot: 'Spar slots', panel_joint: 'Core joints',
    ply_half: 'Nose ply', ply_m2: 'Nose ply, by area', bag_half: 'Vacuum bagging', bag_m2: 'Bagging, by area',
    demold_half: 'Demold and trim', le_finish_m: 'Finish bagged LE', nose_finish_m: 'Finish glassed nose', template_m: 'Templates',
  };
  // The optimizer's margin of each member is g = (C − D) / (C + D + floor) (constructions._margin), so its demand over
  // capacity is (1 − g) / (1 + g), give or take the floor; caps_fit is geometric: the web's depth over 5% of the chord
  const GEOMETRIC = 'caps_fit';
  const BIND_DC = 0.95; // A member binds where its demand / capacity reaches this anywhere along the span
  const BIND_ROOM = 0.1; // The web's room binds below this
  const memberName = k => (MEMBERS[k] || [k.replace(/_/g, ' ')])[0];
  const memberText = k => (MEMBERS[k] || [k, k.replace(/_/g, ' ')])[1];
  const toDC = g => (ok(g) ? (1 - g) / (1 + g) : null);
  const along = (m, k) => (Array.isArray(m.margins[k]) ? m.margins[k] : m.y.map(() => m.margins[k]));
  // A member's margin against the distance from the root: at the stations, and where each cap layer ends if the design says
  const series = (m, k) => {
    const at = m.y.map((y, i) => [y, along(m, k)[i]]);
    const ends = get(m, 'margins_at_cap_ends', k);
    if (ends) at.push(...m.y_cap_ends.map((y, i) => [y, ends[i]]));
    at.sort((a, b) => a[0] - b[0]);
    return { y: at.map(p => p[0]), v: at.map(p => p[1]) };
  };
  // The layers of cap stock against the fraction of the half-span: as built where the design says where each ends
  const capLayers = g => (g.cap_layer_steps ? { x: g.cap_layer_steps.eta, n: g.cap_layer_steps.layers } : { x: g.stations, n: g.cap_layers || [] });
  // Each member's highest demand / capacity along the span, and the web's least room
  function worst(c) {
    const m = get(c, 'members');
    if (!m) return {};
    return Object.fromEntries(Object.keys(m.margins).map(k => [k, k === GEOMETRIC ? minOf(series(m, k).v) : maxOf(series(m, k).v.map(toDC))]));
  }
  const binds = (k, v) => (k === GEOMETRIC ? v < BIND_ROOM : v >= BIND_DC);
  const bindingOf = c => Object.entries(worst(c)).filter(([k, v]) => binds(k, v)).map(([k]) => k);
  const kindColor = (t, d) => t.c[kindOf(d)] || t.a;

  // The members along the span, the web's room and the caps' layers: the Constructions and Structure tabs. Each
  // member's demand / capacity on a log axis: it fails at 1, and the members far from it spread out
  function membersChart(div, d, t) {
    const c = d.construction, m = c.members, color = kindColor(t, d);
    const W = worst(c);
    const keys = Object.keys(m.margins).filter(k => k !== GEOMETRIC).sort((a, b) => W[a] - W[b]); // Binding ones on top
    const FLOOR = 1e-3;
    const traces = [], labels = [];
    for (const k of keys) {
      const { y, v: margin } = series(m, k), dc = margin.map(toDC);
      const v = dc.map(x => (ok(x) ? Math.max(x, FLOOR) : null));
      const b = binds(k, W[k]), col = b ? color : t.ctx;
      traces.push(line(y, v, col, { name: memberName(k), mode: 'lines+markers', marker: { size: b ? 5 : 3, color: col }, line: { color: col, width: b ? 2.4 : 1.2 }, customdata: dc, hovertemplate: `${esc(memberName(k))}: demand / capacity %{customdata:.3f} at %{x:.3f} m<extra>${esc(memberText(k))}</extra>` }));
      let j = 0; // Labeled where it comes closest to failing
      v.forEach((u, i) => { if (ok(u) && !(u <= v[j])) j = i; });
      labels.push({ xs: [y[j]], ys: [v[j]], text: memberName(k), color: b ? color : t.ink2, bold: b });
    }
    const top = Math.max(1.5, 1.2 * maxOf(traces.map(tr => tr.y)));
    const layers = capLayers({ stations: m.eta, cap_layers: get(d, 'params', 'cap_layers'), ...d.geometry });
    const half = (get(d, 'performance', 'span') || 1) / 2;
    const panels = [
      // An annotation on a log axis is placed in decades
      { title: 'Each member’s demand / capacity, at its load [–]', traces, labels, y: { type: 'log', dtick: 1, range: [Math.log10(FLOOR), Math.log10(top)] }, shapes: [hline(1, t.b, 'solid')], ann: [label(0, 0, 'fails above 1', t.b, { xref: 'domain', yanchor: 'bottom', yshift: 2, xshift: 2 })], h: 2.2 },
    ];
    if (m.margins[GEOMETRIC] != null) {
      const { y, v: room } = series(m, GEOMETRIC), b = binds(GEOMETRIC, W[GEOMETRIC]), col = b ? color : t.ctx;
      panels.push({ title: 'Room for the web: its depth between the caps’ stacks over 5% of the chord [–]', traces: [line(y, room, col, { mode: 'lines+markers', marker: { size: 4, color: col }, line: { color: col, width: b ? 2.4 : 1.6 }, hovertemplate: '%{y:.3f} at %{x:.3f} m<extra></extra>' })], shapes: [hline(0, t.b, 'solid')], ann: [label(0, 0, 'no room below 0', t.b, { xref: 'domain', yanchor: 'top', yshift: -2, xshift: 2 })], y: { range: [Math.min(-0.1, minOf(room) - 0.1), 1.1 * Math.max(1, maxOf(room))] } });
    }
    panels.push({ title: `Layers of cap stock (${esc(get(c, 'settings', 'cap_stock') || '')}) in each cap [–]`, traces: [line(layers.x.map(e => e * half), layers.n, color, { line: { color, width: 2.2, shape: 'hv' }, mode: 'lines+markers', marker: { size: 5, color }, hovertemplate: '%{y:.2f} layers from %{x:.3f} m<extra></extra>' })], y: { range: [0, 1.15 * Math.max(1, maxOf(layers.n))] } });
    chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels, panelPx: narrow() ? 150 : 180, x: { range: [0, half * 1.01] }, mr: narrow() ? 90 : 150 });
    const binding = bindingOf(c);
    const all = [...keys].reverse().concat(m.margins[GEOMETRIC] != null ? [GEOMETRIC] : []);
    const rows = all.map(k => {
      const geo_ = k === GEOMETRIC, { y, v } = series(m, k), vals = geo_ ? v : v.map(toDC);
      let j = 0;
      vals.forEach((x, i) => { if (ok(x) && (geo_ ? x < vals[j] : !(x <= vals[j]))) j = i; });
      const bad = geo_ ? W[k] < 0 : W[k] > 1;
      return row([`<span style="color:${binds(k, W[k]) ? color : 'inherit'}">${esc(memberName(k))}</span>`, geo_ ? '—' : `<span class="${bad ? 'bad' : ''}">${f(W[k], 3)}</span>`, geo_ ? `<span class="${bad ? 'bad' : ''}">${f(W[k], 3)}</span>` : '—', f(y[j], 3), { text: esc(memberText(k)), cls: '' }]);
    });
    div.insertAdjacentHTML('beforeend', `<p class="meta">At the loads the optimizer sizes the wing for: the 1 g lift less the wing’s weight, times ${f(m.n_ultimate, 2)} for the ultimate load, and the aft section’s ultimate moment about the spar (the worse of the limit load at the stall and V<sub>D</sub> on the fastest speed’s aft load). Demand / capacity is (1 − g) / (1 + g) of the optimizer’s margin g = (C − D) / (C + D + floor), give or take its small floor; each member is labeled where it comes closest to failing, and below ${FLOOR} sits at the floor of the axis. ${binding.length ? `In color, what binds (demand / capacity ≥ ${BIND_DC} somewhere, or room for the web below ${BIND_ROOM}): ${binding.map(k => esc(memberName(k))).join(', ')}.` : `Nothing binds: no demand / capacity reaches ${BIND_DC}, and the web has room.`}</p>` +
      table(['Member', { text: 'Highest demand / capacity [–]', cls: 'num' }, { text: 'Least room for the web [–]', cls: 'num' }, { text: 'There, from the root [m]', cls: 'num' }, 'What it checks'], rows, 'narrow'));
  }

  TABS.constructions = (el, d) => {
    const t = theme();
    const names = unique().filter(n => isNew(F.designs[n]) && ok(get(F.designs[n], 'performance', 'build_hours')));
    const older = unique().filter(n => !isNew(F.designs[n]));
    const P = n => F.designs[n].performance;
    const bank = get(F.designs[names[0]], 'stall', 'bank_angle') || 25;
    block(el, `<h2>Sink against hands-on hours</h2><p>Each way to build the wing, optimized with its own structure, mass, section aerodynamics and aft-section flex, with Peter’s hands-on hours priced in sink rate (the weight on hours). A curve per construction joins its designs that no other of its designs beats in both objective and hours; an open circle is beaten. Click a point to select its design.${older.length ? ` The earlier constructions (${older.map(n => esc(groupName(n))).join(', ')}) have no model of hours and are not shown.` : ''}</p>`, div => {
      if (!names.length) { div.insertAdjacentHTML('beforeend', '<div class="na">No design of the constructions of 2026-12-27 (A, A′, H, B′, B) in this data.</div>'); return; }
      const groups = {};
      for (const n of names) (groups[kindOf(F.designs[n])] = groups[kindOf(F.designs[n])] || []).push(n);
      const kinds = KINDS.filter(k => groups[k]);
      const front = {};
      for (const k of kinds) {
        groups[k].sort((a, b) => P(a).build_hours - P(b).build_hours);
        let best = Infinity;
        front[k] = groups[k].filter(n => (P(n).objective < best - 1e-9 ? ((best = P(n).objective), true) : false));
      }
      const specs = [
        ['Objective: the mean of still-air and circling sink [m/s]', p => p.objective, 4],
        ['Still-air sink, the minimum [m/s]', p => p.sink_rate, 4],
        [`Circling sink, ${f(bank, 0)}° bank [m/s]`, p => p.turn_sink_rate, 4],
        ['All-up mass [g]', p => 1e3 * p.mass, 1],
        ['Span [m]', p => p.span, 2],
        ['Height climbed per charge [m]', p => p.total_ascent, 0],
      ];
      const panels = specs.map(([title, fn, nd], i) => {
        const traces = [], labels = [], ann = [];
        for (const k of kinds) {
          const col = t.c[k], fr = front[k];
          traces.push(line(fr.map(n => P(n).build_hours), fr.map(n => fn(P(n))), col, { hoverinfo: 'skip', line: { color: col, width: 2 } }));
          for (const n of groups[k]) {
            const onFront = fr.includes(n), sel = n === current;
            traces.push(mark(P(n).build_hours, fn(P(n)), col, short(n), {
              customdata: [n], marker: { color: onFront ? col : t.bg, size: sel ? 13 : 9, symbol: 'circle', line: { color: sel ? t.ink : col, width: sel ? 2.5 : 1.8 } },
              hovertemplate: `${esc(short(n))}: %{y:.${nd}f} at %{x:.1f} h<extra></extra>`,
            }));
            if (i === 0) ann.push(label(P(n).build_hours, fn(P(n)), sel ? `<b>${esc(short(n))}</b>` : esc(short(n)), col, { yanchor: 'bottom', yshift: 7, xanchor: 'center', xshift: 0, font: { color: col, size: narrow() ? 10.5 : 11.5 } }));
          }
          if (i > 0) labels.push({ xs: groups[k].map(n => P(n).build_hours), ys: groups[k].map(n => fn(P(n))), text: `${KIND_NAME[k]}, ${KIND_TEXT[k]}`, color: col, bold: kindOf(d) === k });
        }
        const r = range(traces.map(tr => tr.y), 0.12);
        return { title, traces, labels, ann, y: { range: i === 0 && r ? [r[0], r[1] + 0.15 * (r[1] - r[0])] : r } };
      });
      const hours = names.map(n => P(n).build_hours);
      const plot = plotDiv(div);
      chart(plot, { xtitle: 'Peter’s hands-on hours to build the wing [h]', panels, panelPx: narrow() ? 150 : 175, x: { range: range(hours, 0.1) }, mr: narrow() ? 90 : 200 });
      plot.on('plotly_click', e => { const n = get(e, 'points', 0, 'customdata'); if (n && F.designs[n]) select(n); });
      div.insertAdjacentHTML('beforeend', '<p class="meta">The optimizer’s numbers (<code>*.performance.json</code>). Hours count Peter’s own hands-on time (gluing, not cure; loading a Cricut mat, not its run), from per-task minutes in <code>feather/constructions.py</code>. The selected design has the dark ring.</p>');
    });

    if (names.length) {
      const rows = names.map(n => {
        const D_ = F.designs[n], p = D_.performance, c = D_.construction || {};
        const bind = bindingOf(c);
        const wing = get(c, 'mass', 'parts');
        const wingMass = wing ? Object.values(wing).reduce((a, b) => a + b, 0) + c.mass.glue + c.mass.joint : null;
        const crit = v => (ok(v) ? `<span class="${v >= 0 ? 'good' : 'bad'}">${f(v, 3)}</span>` : '—');
        const sel = n === current ? ' focus' : '';
        return `<tr><th class="pick${sel}" data-design="${esc(n)}" style="color:${t.c[kindOf(D_)]}">${esc(short(n))}</th>${[
          esc(`${KIND_NAME[kindOf(D_)]}, ${(D_.params.construction_settings || {}).cap_stock || ''}${(D_.params.construction_settings || {}).foam && ['H', "B'", 'B'].includes(kindOf(D_)) ? ', ' + D_.params.construction_settings.foam : ''}`),
          f(p.build_hours, 1), f(p.objective, 4), f(p.sink_rate, 4), f(p.turn_sink_rate, 4), f(1e3 * p.mass, 1), f(1e3 * wingMass, 1), f(p.span, 2), f(p.total_ascent, 0),
          crit(p.stall_criterion), crit(p.turn_stall_criterion), bind.length ? esc(bind.map(memberName).join(', ')) : 'none',
        ].map((v, k) => `<td class="${k === 0 || k === 11 ? '' : 'num'}${sel}">${v}</td>`).join('')}</tr>`;
      });
      const tdiv = block(el, `<h2>The designs</h2>${table(['Design', 'Construction, stock', { text: 'Hours [h]', cls: 'num' }, { text: 'Objective [m/s]', cls: 'num' }, { text: 'Still-air sink [m/s]', cls: 'num' }, { text: 'Circling sink [m/s]', cls: 'num' }, { text: 'Mass [g]', cls: 'num' }, { text: 'Wing, with growth [g]', cls: 'num' }, { text: 'Span [m]', cls: 'num' }, { text: 'Height per charge [m]', cls: 'num' }, { text: 'Stall, straight [–]', cls: 'num' }, { text: 'Stall, turn [–]', cls: 'num' }, 'Binding members'], rows)}<p class="meta">Click a design’s name to select it. Stall: the damping in roll that TN 713’s roll disturbance (0.1 of c<sub>l</sub> per 0.7 b/2 from the center) leaves the wing once a fifth of its lift slope is stalled, as a share of the unstalled, less that of a wing that stalls at the center with 0.1 at 0.7 b/2, in the turn of that wing in the same turn (≥ 0 passes). Binding members: those whose demand / capacity reaches ${BIND_DC} somewhere along the span, and the room for the web if it falls below ${BIND_ROOM}.</p>`);
      tdiv.querySelectorAll('th[data-design]').forEach(th => (th.onclick = () => select(th.dataset.design)));
    }

    if (!isNew(d)) {
      block(el, `<h2>${esc(long(d.name))}</h2><div class="na">The selected design’s wing is of an earlier construction (${esc(kindOf(d) || 'unknown')}), with a tube spar: its structure is on the Structure tab. Select a design of A, A′, H, B′ or B to see its members, mass, hours, stall progression, flex and sections.</div>`);
      return;
    }
    const c = d.construction, p = d.performance || {}, color = kindColor(t, d);
    if (!c) { el.insertAdjacentHTML('beforeend', na(d, 'construction', 'The construction’s analyses')); return; }
    const half = (p.span || 1) / 2;
    const wingParts = Object.entries(c.mass.parts);
    const wingBare = wingParts.reduce((a, [, m]) => a + m, 0);
    const binding = bindingOf(c);
    const sv = c.settings || {}, cv = c.variables || {};
    const mm = x => f(1e3 * x, 1);
    block(el, `<h2>${esc(long(d.name))}</h2>
      <div class="cards">
        ${card('Hands-on hours', f(c.hours.total, 1), 'h', `${f(c.hours.cricut_mats_packed, 0)} Cricut mats of balsa, packed`)}
        ${card('Objective', f(p.objective, 4), 'm/s', `still air ${f(p.sink_rate, 4)}, circling ${f(p.turn_sink_rate, 4)} m/s`)}
        ${card('Wing mass', f(1e3 * (wingBare + c.mass.glue + c.mass.joint), 1), 'g', `${f(1e3 * wingBare, 1)} g of parts, ${f(1e3 * (c.mass.glue + c.mass.joint), 1)} g of expected growth`)}
        ${card('Binding members', String(binding.length), '', binding.length ? esc(binding.map(memberName).join(', ')) : `no demand / capacity reaches ${BIND_DC}`)}
      </div>
      <p>${esc(KIND_NAME[c.construction])}: ${esc(KIND_TEXT[c.construction])}. Caps of ${esc(sv.cap_stock || '')}, ${f(get(c, 'sections', 'root', 'cap_layers'), 2)} layers at the root${['A', "A'", 'H'].includes(c.construction) ? `; ribs every ${mm(cv.rib_spacing)} mm, their tails capped with ${f(1e3 * cv.rib_cap_thickness, 2)} mm carbon` : ''}${['A', "A'"].includes(c.construction) ? `; riblets under the D-box every ${mm(cv.riblet_spacing)} mm` : ''}${['H', "B'", 'B'].includes(c.construction) ? `; a ${esc(sv.foam || '')} core in ${f(sv.panels_per_half, 0)} hot-wired panels a half` : ''}.</p>`);

    const grid = block(el, '<div class="grid2"><div class="mass-box"></div><div class="hours-box"></div></div>');
    block($('.mass-box', grid), '<h2>Wing mass by part</h2>', div => {
      const growth = [[`Glue (${pct(c.mass.glue_fraction, 0)}% of the parts)`, c.mass.glue], ['Center joint and tips', c.mass.joint]];
      const items = [...wingParts.map(([k, m]) => [partName(k), m, false]).sort((a, b) => a[1] - b[1]), ...growth.map(([k, m]) => [k, m, true])];
      const bar = { type: 'bar', orientation: 'h', x: items.map(q => 1e3 * q[1]), y: items.map(q => q[0]), marker: { color: items.map(q => (q[2] ? rgba(color, 0.4) : color)), line: { color, width: 1 } }, text: items.map(q => `${f(1e3 * q[1], 2)} g${q[2] ? ', growth' : ''}`), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink }, hovertemplate: '%{y}: %{x:.2f} g<extra></extra>' };
      Plotly.react(plotDiv(div), [bar], base(t, {
        height: 70 + 28 * items.length, margin: { l: narrow() ? 130 : 190, r: 20, t: 10, b: 46 }, bargap: 0.3,
        xaxis: axis(t, 'Mass, both halves [g]', { range: [0, 1.4e3 * maxOf(items.map(q => q[1]))] }),
        yaxis: axis(t, null, { automargin: true, ticks: '', showline: false }),
      }), CONFIG);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each part from its section’s mass per length along both halves (<code>constructions.section</code>). The pale bars are the expected growth that the parts leave out, carried apart from the margin: glue at ${pct(c.mass.glue_fraction, 0)}% of the parts, and the center joint and tips (<code>hardware.wing_glue_fraction</code>, <code>wing_joint_mass</code>).</p>`);
    });
    block($('.hours-box', grid), '<h2>Hours by task</h2>', div => {
      const items = Object.entries(c.hours.breakdown).filter(([, h]) => h > 1e-6).sort((a, b) => a[1] - b[1]);
      const per = k => (c.hours.minutes[k] || [null, ''])[0];
      const bar = { type: 'bar', orientation: 'h', x: items.map(q => q[1]), y: items.map(q => TASKS[q[0]] || q[0]), marker: { color }, text: items.map(([k, h]) => `${f(h, 1)} h: ${sig(c.hours.counts[k], 3)} × ${per(k)} min`), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink }, customdata: items.map(([k]) => (c.hours.minutes[k] || [0, ''])[1]), hovertemplate: '%{y}: %{x:.2f} h<br>%{customdata}<extra></extra>' };
      Plotly.react(plotDiv(div), [bar], base(t, {
        height: 70 + 28 * items.length, margin: { l: narrow() ? 130 : 170, r: 20, t: 10, b: 46 }, bargap: 0.3,
        xaxis: axis(t, 'Peter’s hands-on time [h]', { range: [0, 1.75 * maxOf(items.map(q => q[1]))] }),
        yaxis: axis(t, null, { automargin: true, ticks: '', showline: false }),
      }), CONFIG);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Total ${f(c.hours.total, 1)} h, both halves: each task’s count times its minutes (judged, or from build logs; hover a bar for what a unit is). Counts are continuous, as the optimizer trades them.</p>`);
    });

    block(el, '<h2>What sizes the structure</h2>', div => membersChart(div, d, t));

    block(el, '<h2>Stall progression</h2>', div => {
      const st = d.stall;
      if (!st || !st.straight) { div.insertAdjacentHTML('beforeend', na(d, 'stall', 'The stall progression')); return; }
      const S = st.straight, T = st.turn, x = S.eta.map(e => e * half), xt = T.eta.map(e => e * half);
      const sub = (a, b) => a.map((v, k) => (ok(v) && ok(b[k]) ? v - b[k] : null));
      const L = (xs, ys, col, name, dash, w = 2.2) => line(xs, ys, col, { name, line: { color: col, width: w, dash }, hovertemplate: `${name}: %{y:.3f} at %{x:.3f} m<extra></extra>` });
      const e07 = st.tn713_eta * half;
      const v07 = [vline(e07, t.ctx, 'dash')];
      const a07 = label(e07, 1, '0.7 b/2', t.ink2, { yref: 'domain', yanchor: 'top', xshift: 4 });
      const inner = 'inner half', outer = 'outer half';
      const ramp = col => ({ type: 'line', x0: 0, x1: half, y0: 0, y1: st.tn713_margin / st.tn713_eta, line: { color: col, width: 1.6, dash: 'solid' } });
      const panels = [
        { title: `Straight, at the stall onset (α ${f(S.alpha_stall, 2)}°, ${f(S.speed, 2)} m/s): section c<sub>l</sub> and c<sub>l,max</sub> [–]`,
          traces: [L(x, S.strips.right.cl_max, t.ctx, 'c_l,max', 'solid', 1.6), L(x, S.strips.right.cl_stall, color, 'c_l', 'solid')],
          labels: [{ xs: x, ys: S.strips.right.cl_max, text: 'c<sub>l,max</sub>', color: t.ink2 }, { xs: x, ys: S.strips.right.cl_stall, text: 'c<sub>l</sub>', color, bold: true }], shapes: v07, ann: [a07] },
        { title: `In the ${f(st.bank_angle, 0)}° turn, at the stall onset (α ${f(T.alpha_stall, 2)}°, ${f(T.speed, 2)} m/s) [–]`,
          traces: [L(xt, T.strips.right.cl_max, t.ctx, `c_l,max, ${inner}`, 'solid', 1.6), L(xt, T.strips.left.cl_max, t.ctx, `c_l,max, ${outer}`, 'dash', 1.6),
            L(xt, T.strips.right.cl_stall, color, `c_l, ${inner}`, 'solid'), L(xt, T.strips.left.cl_stall, color, `c_l, ${outer}`, 'dash')],
          labels: [{ xs: xt, ys: T.strips.right.cl_max, text: `c<sub>l,max</sub>, ${inner}`, color: t.ink2 }, { xs: xt, ys: T.strips.left.cl_max, text: `c<sub>l,max</sub>, ${outer}`, color: t.ink2 },
            { xs: xt, ys: T.strips.right.cl_stall, text: `c<sub>l</sub>, ${inner}`, color, bold: true }, { xs: xt, ys: T.strips.left.cl_stall, text: `c<sub>l</sub>, ${outer}`, color }], shapes: v07 },
        { title: 'Margin to the section’s stall, c<sub>l,max</sub> − c<sub>l</sub> [–]',
          traces: [L(x, sub(S.strips.right.cl_max, S.strips.right.cl_stall), color, 'straight', 'solid'),
            L(xt, sub(T.strips.right.cl_max, T.strips.right.cl_stall), color, `turn, ${inner}`, 'dash', 1.8), L(xt, sub(T.strips.left.cl_max, T.strips.left.cl_stall), color, `turn, ${outer}`, 'dot', 1.8)],
          labels: [{ xs: x, ys: sub(S.strips.right.cl_max, S.strips.right.cl_stall), text: 'straight', color, bold: true },
            { xs: xt, ys: sub(T.strips.right.cl_max, T.strips.right.cl_stall), text: `turn, ${inner}`, color }, { xs: xt, ys: sub(T.strips.left.cl_max, T.strips.left.cl_stall), text: `turn, ${outer}`, color }],
          shapes: [...v07, hline(0, t.ctx, 'solid'), ramp(t.b)],
          ann: [label(e07, st.tn713_margin, `roll disturbance: ${f(st.tn713_margin, 2)} per 0.7 b/2 from the center`, t.b, { yanchor: 'bottom', yshift: 2, xanchor: 'right', xshift: -2 })] },
      ];
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels, panelPx: narrow() ? 160 : 190, x: { range: [0, half * 1.01] }, mr: narrow() ? 90 : 150 });
      const passes = v => (ok(v) ? `<span class="${v >= 0 ? 'good' : 'bad'}">${f(v, 3)} (${v >= 0 ? 'passes' : 'fails'})</span>` : '—');
      const rowsS = [
        ['Speed', f(S.speed, 2), f(T.speed, 2), 'm/s'],
        ['Angle of attack at the stall onset', f(S.alpha_stall, 2), f(T.alpha_stall, 2), 'deg'],
        ['… of the trimmed flight it starts from', f(S.alpha, 2), f(T.alpha, 2), 'deg'],
        ['Wing C<sub>L</sub> at the stall onset', f(S.CL_stall, 3), '—', '–'],
        ['Where the stall starts, η', f(S.eta_stall, 2), `${f(T.eta_stall, 2)} (${f(100 * T.right_stall, 0)}% on the inner half)`, '–'],
        ['Margin at 0.7 b/2, inner (right) / outer (left) half', `${f(S.margin_07.right, 3)}`, `${f(T.margin_07.right, 3)} / ${f(T.margin_07.left, 3)}`, '–'],
        ['Least margin outboard of 0.7 b/2', f(S.margin_outboard.right, 3), `${f(T.margin_outboard.right, 3)} / ${f(T.margin_outboard.left, 3)}`, '–'],
        ['TN 713’s required margin', f(S.required_07, 3), f(T.required_07, 3), '–'],
        ['TN 713 over the outer wing: least margin outboard less the required (≥ 0)', passes(S.criterion_outboard.right), `${passes(T.criterion_outboard.right)} / ${passes(T.criterion_outboard.left)}`, '–'],
        ['Criterion, share of the damping in roll kept once a fifth of the lift slope is stalled, less a center-stalling wing’s (≥ 0)', passes(S.criterion_damping), passes(T.criterion_damping), '–'],
        ['… the optimizer’s', passes(p.stall_criterion), passes(p.turn_stall_criterion), '–'],
      ].map(([q, a, b, u]) => row([q, a, b, { text: u, cls: 'unit' }]));
      div.insertAdjacentHTML('beforeend', table(['Quantity', { text: 'Straight', cls: 'num' }, { text: `Turn, ${f(st.bank_angle, 0)}°`, cls: 'num' }, { text: 'Unit', cls: 'unit' }], rowsS, 'narrow') +
        `<p class="meta">A lifting line of both halves with NeuralFoil’s c<sub>l,max</sub> at each strip’s own Reynolds number, on the section the air sees at the mean chord, the wing twisted as it flies there (<code>feather.handling</code>): the angle of attack raised from the slowest glide of the envelope, and from the design turn, until the first section reaches its c<sub>l,max</sub>. NACA TN 713 asks a margin of ${f(st.tn713_margin, 2)} at 0.7 b/2 there (more if the stall starts outboard of it), of wings that all stalled first at the center. The margin is for damping in roll, and a roll rate changes each section’s angle of attack in proportion to its distance from the center: the optimizer asks that a roll disturbance of that size, ${f(st.tn713_margin, 2)} of c<sub>l</sub> per 0.7 b/2 from the center, lose no more damping in roll to stalled sections than on a wing that stalls at the center with ${f(st.tn713_margin, 2)} at 0.7 b/2, as TN 713’s wings did, each once a fifth of its lift slope is stalled: past the stall onset drawn here, so that one narrow strip that stalls early does not decide. In the turn the inner half flies slower and stalls first on any planform: there both halves count together, against that wing in the same turn. NeuralFoil is optimistic about c<sub>l,max</sub> below Re 100k, the more so toward the tip, so the real margin outboard is smaller.</p>`);
    });

    block(el, '<h2>Aft section’s flex</h2>', div => {
      const fx = c.flex;
      const x = fx.eta.map(e => e * half);
      const te = cam => cam.map((v, k) => (ok(v) ? 1e3 * v * Math.PI / 180 * fx.aft_length[k] : null)); // The flap turns as far as the trailing edge deflects over the aft length
      const film = fx.covering_te_rotation.map(r => -r * 180 / Math.PI); // [rad, trailing edge up] to the flap's [deg, down]
      const cases = [[`min sink, ${f(fx.min_sink_speed, 2)} m/s`, fx.min_sink, 'solid', 2.4], [`fastest, ${f(fx.fastest_speed, 2)} m/s`, fx.fastest, 'dash', 2]];
      const hasFilm = film.some(v => Math.abs(v) > 1e-6);
      const mk = (title, fn) => ({
        title,
        traces: [...cases.map(([n, cam, dash, w]) => line(x, fn(cam), color, { name: n, mode: 'lines+markers', marker: { size: 4, color }, line: { color, width: w, dash }, hovertemplate: `${n}: %{y:.3f} at %{x:.3f} m<extra></extra>` })),
          ...(hasFilm ? [line(x, fn(film), t.ctx, { name: 'the film’s pull alone', line: { color: t.ctx, width: 1.4, dash: 'dot' }, hovertemplate: 'the film’s pull alone: %{y:.3f}<extra></extra>' })] : [])],
        labels: [...cases.map(([n, cam]) => ({ xs: x, ys: fn(cam), text: n, color, bold: n.startsWith('min') })), ...(hasFilm ? [{ xs: x, ys: fn(film), text: 'the film’s pull alone', color: t.ink2 }] : [])],
        shapes: [hline(0, t.ctx, 'solid')],
      });
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels: [mk('Aft section’s turn, as a flap at the spar, trailing edge down [deg]', cam => cam), mk('Trailing edge’s deflection, down [mm]', te)], panelPx: narrow() ? 160 : 190, x: { range: [0, half * 1.01] }, mr: narrow() ? 90 : 170 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">The optimizer’s flight shape at each station (<code>design.flight_shape</code>): the aft section’s compliance times the moment of its load about the spar (NeuralFoil’s edge velocities), plus the covering’s own pull${hasFilm ? ' (the dotted line: film on top only bends the rib tails up)' : ''}; flown as a flap at the spar that turns as far as the trailing edge deflects over the aft length (${f(1e3 * fx.aft_length[0], 0)} mm at the root).</p>`);
    });

    block(el, '<h2>Sections, as built and as the air sees them</h2>', div => {
      for (const where of ['root', 'tip']) {
        const sc = c.sections[where];
        if (!sc) continue;
        const X = pts => pts.map(q => 1e3 * q[0]), Z = pts => pts.map(q => 1e3 * q[1]);
        const same = sc.rib.length === sc.air.length && sc.rib.every((q, k) => Math.abs(q[1] - sc.air[k][1]) < 2e-5);
        const traces = [
          line(X(sc.rib), Z(sc.rib), t.ctx, { name: 'rib', fill: 'toself', fillcolor: rgba(t.ctx, 0.22), line: { color: t.ctx, width: 1.2 }, hovertemplate: 'rib: %{x:.1f}, %{y:.2f} mm<extra></extra>' }),
          line(X(sc.air), Z(sc.air), color, { name: 'the air sees', line: { color, width: 2 }, hovertemplate: 'the air sees: %{x:.1f}, %{y:.2f} mm<extra></extra>' }),
        ];
        const shapes = [], w = 1e3 * sc.cap_width, xs = 1e3 * sc.x_spar, h = 1e3 * sc.stack;
        if (h > 0) for (const zc of [sc.z_cap_top, sc.z_cap_bottom]) shapes.push({ type: 'rect', x0: xs - w / 2, x1: xs + w / 2, y0: 1e3 * zc - h / 2, y1: 1e3 * zc + h / 2, fillcolor: t.ink, line: { width: 0 } });
        shapes.push({ type: 'line', x0: xs, x1: xs, y0: 1e3 * sc.z_cap_bottom + h / 2, y1: 1e3 * sc.z_cap_top - h / 2, line: { color: t.ink2, width: 1.5 } });
        const zc = 1e3 * sc.chord, zr = [minOf(Z(sc.rib).concat(Z(sc.air))) - 0.03 * zc - 1, maxOf(Z(sc.rib).concat(Z(sc.air))) + 0.06 * zc + 2];
        const xr = [-4, 1e3 * sc.chord + 4];
        const plot = plotDiv(div);
        const W = plot.clientWidth || 800, ml = narrow() ? 46 : 58, mr = 16, mt = 30, mb = 46;
        const height = Math.max(150, Math.round((W - ml - mr) * (zr[1] - zr[0]) / (xr[1] - xr[0]) + mt + mb));
        const ann = [label(xs, 1e3 * sc.z_cap_top + h / 2, `caps: ${f(sc.cap_layers, 2)} layers, ${f(h, 2)} mm`, t.ink, { yanchor: 'bottom', yshift: 4, xanchor: 'center', xshift: 0 }),
          label(1e3 * sc.chord, 0, same ? 'the air sees the airfoil itself' : 'the air sees (color); the rib (gray)', same ? t.ink2 : color, { xanchor: 'right', yanchor: 'top', yshift: -10, xshift: -2 })];
        chart(plot, { xtitle: 'Chordwise x [mm]', height, ml, mr, mt, mb, x: { range: xr, zeroline: false }, panels: [{ title: `${where === 'root' ? 'Root' : 'Tip'}, ${f(1e3 * sc.chord, 0)} mm chord at η ${f(sc.eta, 2)}: z [mm]`, traces, shapes, ann, y: { range: zr, scaleanchor: 'x', scaleratio: 1, zeroline: false } }] });
      }
      div.insertAdjacentHTML('beforeend', `<p class="meta">At equal scales, in mm. Gray: the rib (or core) cut to the airfoil; color: the section the air sees (<code>design.air_sections</code>): ${['B', "B'"].includes(c.construction) ? 'molded on Mylar, the air sees the airfoil itself' : `films sagged between ribs ${mm(cv.rib_spacing)} mm apart${c.construction !== "A'" ? ', and under the open bottom the flow reattaching on the film behind the spar’s step' : ''}`}. Black: the spar caps’ stacks, ${f(1e3 * get(c, 'sections', 'root', 'cap_width'), 1)} mm wide, on the web.</p>`);
    });
  };

  // 3. Geometry: three views, airfoils and the spar
  TABS.geometry = (el, d) => {
    const g = d.geometry;
    if (!g) { el.insertAdjacentHTML('beforeend', na(d, 'geometry', 'The geometry')); return; }
    const t = theme();
    const fill = rgba(t.a, 0.12);
    const poly = (pts, o) => line(pts.map(p => p[0]), pts.map(p => p[1]), t.a, Object.assign({ fill: 'toself', fillcolor: fill, line: { color: t.a, width: 1.6 }, hoverinfo: 'skip' }, o || {}));
    const body = g.body || [];
    const dim = (x0, y0, x1, y1, text, o) => {
      o = o || {};
      return {
        shapes: [{ type: 'line', x0, y0, x1, y1, line: { color: t.ink2, width: 1 } }],
        ann: [label((x0 + x1) / 2, (y0 + y1) / 2, text, t.ink, Object.assign({ xanchor: 'center', xshift: 0, yshift: o.yshift ?? 0 }, o))],
        traces: [{ x: [x0, x1], y: [y0, y1], type: 'scatter', mode: 'markers', marker: { symbol: o.symbols || ['line-ns', 'line-ns'], size: 9, color: t.ink2, line: { color: t.ink2, width: 1 } }, hoverinfo: 'skip' }],
      };
    };
    const merge = (p, ...dims) => { for (const m of dims) { p.traces.push(...m.traces); p.ann.push(...m.ann); p.shapes.push(...m.shapes); } return p; };
    const wing = g.wing, tail = g.vtail;
    const root = wing[0], tip = wing[wing.length - 1];
    const half = g.wing_span / 2; // Along the wing
    const reach = tip.le[1]; // Across, from the plane of symmetry to the tip
    const xs = [...wing.flatMap(s => [s.le[0], s.te[0]]), ...tail.flatMap(s => [s.le[0], s.te[0]]), ...body.map(b => b.xyz[0])];
    const xmin = Math.min(...xs), xmax = Math.max(...xs);

    // A view with equal aspect, as tall as its contents at the width of the page
    const view = (div, panel, xr, yr, xtitle, ytitle) => {
      const w = div.clientWidth || 800;
      const ml = narrow() ? 46 : 58, mr = 16, mt = 30, mb = 46;
      const height = Math.max(140, Math.round((w - ml - mr) * Math.abs(yr[1] - yr[0]) / Math.abs(xr[1] - xr[0]) + mt + mb));
      panel.title = ytitle;
      panel.y = { range: yr, scaleanchor: 'x', scaleratio: 1, zeroline: false };
      chart(div, { xtitle, panels: [panel], height, ml, mr, mt, mb, x: { range: xr, zeroline: false } });
    };

    // Top view: span across, nose up
    block(el, `<h2>Three views</h2><p class="meta">Wing span ${f(g.wing_span, 3)} m along the wing and ${f(2 * reach, 3)} m from tip to tip, area ${f(g.wing_area, 4)} m², aspect ratio ${f(g.wing_aspect_ratio, 2)}, mean aerodynamic chord ${f(1e3 * g.wing_mac, 1)} mm; V-tail area ${f(1e4 * g.vtail_area, 1)} cm² (both panels). Equal scales; dimensions in mm. The outlines join the sections' leading and trailing edges; the pod and boom are drawn from their sections.</p>`, div => {
      const top = { traces: [], ann: [], shapes: [] };
      for (const m of [false, true]) {
        top.traces.push(poly(outline(wing, 1, 0, m)), poly(outline(tail, 1, 0, m)));
      }
      if (body.length) {
        const bx = body.map(b => b.xyz[0]);
        top.traces.push(poly([...body.map(b => [b.width / 2, b.xyz[0]]), ...[...body].reverse().map(b => [-b.width / 2, b.xyz[0]])], { fillcolor: rgba(t.ctx, 0.35), line: { color: t.ctx, width: 1 } }));
      }
      const yTop = xmin - 0.06;
      merge(top,
        dim(-reach, yTop, reach, yTop, `${f(2e3 * reach, 0)} from tip to tip`, { yanchor: 'bottom', yshift: 2, symbols: ['line-ew', 'line-ew'] }),
        dim(root.le[1] + 0.02, root.le[0], root.le[1] + 0.02, root.te[0], `root chord ${f(1e3 * root.chord, 0)}`, { xanchor: 'left', xshift: 4, symbols: ['line-ew', 'line-ew'] }),
      );
      const tTip = tail[tail.length - 1];
      top.ann.push(label(tTip.le[1], (tTip.le[0] + tTip.te[0]) / 2, `V-tail, ${f(1e3 * 2 * tTip.le[1], 0)} across`, t.ink2, { xshift: 10 }));
      top.ann.push(label(-reach, (tip.le[0] + tip.te[0]) / 2, `tip chord ${f(1e3 * tip.chord, 0)}`, t.ink2, { xanchor: 'left', xshift: 6 }));
      const pad = 0.05 * g.wing_span;
      view(plotDiv(div), top, [-reach - pad, reach + pad], [xmax + 0.03, yTop - 0.06], 'Spanwise y [m]', 'Top view: chordwise x [m], nose up');
    });

    // Front view
    block(el, '', div => {
      const fr = { traces: [], ann: [], shapes: [] };
      for (const s of [1, -1]) {
        for (const secs of [wing, tail]) {
          fr.traces.push(line(secs.map(q => s * q.le[1]), secs.map(q => q.le[2]), t.a, { line: { color: t.a, width: 2 }, hoverinfo: 'skip' }));
          fr.traces.push(line(secs.map(q => s * q.te[1]), secs.map(q => q.te[2]), t.a, { line: { color: t.a, width: 1, dash: 'dot' }, hoverinfo: 'skip' }));
        }
      }
      if (body.length) {
        const b = body.reduce((p, q) => (q.width * q.height > p.width * p.height ? q : p));
        const th = Array.from({ length: 41 }, (_, k) => (2 * Math.PI * k) / 40);
        fr.traces.push(line(th.map(a => (b.width / 2) * Math.cos(a)), th.map(a => b.xyz[2] + (b.height / 2) * Math.sin(a)), t.ctx, { fill: 'toself', fillcolor: rgba(t.ctx, 0.35), line: { color: t.ctx, width: 1 }, hoverinfo: 'skip' }));
      }
      const P = d.params || {};
      fr.ann.push(label(reach * 0.55, tip.le[2] * 0.55 + root.le[2] * 0.45, `dihedral ${f(P.wing_dihedral, 1)}°`, t.ink2, { yanchor: 'top', yshift: -8 }));
      const tTip = tail[tail.length - 1];
      fr.ann.push(label(tTip.le[1], tTip.le[2], `V-tail ${f(P.vtail_dihedral, 1)}°`, t.ink2, { xshift: 8 }));
      merge(fr, dim(reach + 0.03, root.le[2], reach + 0.03, tip.le[2], `${f(1e3 * (tip.le[2] - root.le[2]), 0)}`, { xanchor: 'left', xshift: 4, symbols: ['line-ew', 'line-ew'] }));
      const zs = [...wing, ...tail].flatMap(s => [s.le[2], s.te[2]]).concat(body.map(b => b.xyz[2] - b.height / 2));
      const pad = 0.05 * g.wing_span;
      view(plotDiv(div), fr, [-reach - pad, reach + (narrow() ? 2.5 : 1) * pad], [Math.min(...zs) - 0.03, Math.max(...zs) + 0.04], 'Spanwise y [m]', `Front view: height z [m]${narrow() ? '' : '. Solid: leading edges; dotted: trailing edges'}`);
      if (narrow()) div.insertAdjacentHTML('beforeend', '<p class="meta">Solid: leading edges; dotted: trailing edges.</p>');
    });

    // Side view
    block(el, '', div => {
      const sd = { traces: [], ann: [], shapes: [] };
      sd.traces.push(poly(outline(wing, 0, 2, false), { fillcolor: rgba(t.a, 0.06), line: { color: t.a, width: 1 } }));
      sd.traces.push(poly(outline(tail, 0, 2, false)));
      if (body.length) sd.traces.push(poly([...body.map(b => [b.xyz[0], b.xyz[2] + b.height / 2]), ...[...body].reverse().map(b => [b.xyz[0], b.xyz[2] - b.height / 2])], { fillcolor: rgba(t.ctx, 0.35), line: { color: t.ctx, width: 1 } }));
      const zs = [...wing, ...tail].flatMap(s => [s.le[2], s.te[2]]).concat(body.flatMap(b => [b.xyz[2] - b.height / 2, b.xyz[2] + b.height / 2]));
      const zlo = Math.min(...zs), zhi = Math.max(...zs);
      const cg = get(d, 'mass', 'cg');
      if (cg) {
        sd.traces.push(mark(cg[0], cg[2], t.b, 'CG', { marker: { symbol: 'circle-cross-open', size: 12, color: t.b, line: { width: 2, color: t.b } } }));
        sd.ann.push(label(cg[0], cg[2], 'CG', t.b, { yanchor: 'bottom', yshift: 8, xanchor: 'center', xshift: 0 }));
      }
      const xnp = get(d, 'performance', 'x_np');
      if (ok(xnp)) { sd.shapes.push(vline(xnp, t.ink2, 'dash')); sd.ann.push(label(xnp, 1, 'neutral point', t.ink2, { yref: 'domain', yanchor: 'top' })); }
      const yd = zlo - 0.03;
      merge(sd, dim(xmin, yd, xmax, yd, `length ${f(1e3 * (xmax - xmin), 0)}`, { yanchor: 'top', yshift: -2, symbols: ['line-ew', 'line-ew'] }));
      const pad = 0.04 * (xmax - xmin);
      view(plotDiv(div), sd, [xmin - pad, xmax + pad], [yd - 0.04, zhi + 0.03], 'Chordwise x [m]', 'Side view: height z [m]');
    });

    // Airfoils
    block(el, `<h2>Airfoils</h2>`, div => {
      const grid = document.createElement('div');
      grid.className = 'grid2';
      div.appendChild(grid);
      const p = d.performance || {};
      const foil = (coords, title, note) => {
        const box = document.createElement('div');
        grid.appendChild(box);
        const c = plotDiv(box);
        const x = coords.map(q => q[0]), y = coords.map(q => q[1]);
        const panel = { title, traces: [line(x, y, t.a, { fill: 'toself', fillcolor: rgba(t.a, 0.12), hovertemplate: 'x/c %{x:.3f}, y/c %{y:.4f}<extra></extra>' })], ann: [] };
        const w = c.clientWidth || 500;
        const yr = [Math.min(...y) - 0.03, Math.max(...y) + 0.05];
        const ml = narrow() ? 46 : 58;
        const height = Math.round((w - ml - 16) * (yr[1] - yr[0]) / 1.06 + 76);
        panel.y = { range: yr, scaleanchor: 'x', scaleratio: 1 };
        chart(c, { xtitle: 'x/c [–]', panels: [panel], height, x: { range: [-0.03, 1.03] }, mt: 30, ml });
        box.insertAdjacentHTML('beforeend', `<p class="meta">${note}</p>`);
      };
      const tailNote = `${pct(2 * maxOf(g.vtail_airfoil.map(q => q[1])), 0)}% thick: how the aerodynamics take the flat panel`; // Symmetric
      // Where the surfaces cross (negative thickness), if they do
      const crossing = coords => {
        const k0 = coords.reduce((m, q, k) => (q[0] < coords[m][0] ? k : m), 0);
        const up = coords.slice(0, k0 + 1).reverse(), lo = coords.slice(k0);
        const at = (pts, x) => { for (let k = 1; k < pts.length; k++) if (pts[k][0] >= x) { const u = (x - pts[k - 1][0]) / (pts[k][0] - pts[k - 1][0] || 1); return pts[k - 1][1] + u * (pts[k][1] - pts[k - 1][1]); } return null; };
        const xs = Array.from({ length: 99 }, (_, k) => (k + 1) / 100).filter(x => at(up, x) - at(lo, x) < 0);
        return xs.length ? [xs[0], xs[xs.length - 1]] : null;
      };
      if (g.wing_tip_airfoil) { // A tip airfoil of its own, blended linearly in eta to the root's
        const fig = g.wing_airfoil_figures, ends = [['root', g.wing_airfoil], ['tip', g.wing_tip_airfoil]];
        for (const [end, coords] of ends) foil(coords, `Wing airfoil, ${end} (eta ${f(fig[end].eta, 0)}): y/c [–]`, `${pct(fig[end].thickness)}% thick, ${pct(fig[end].camber)}% camber`);
        foil(g.vtail_airfoil, 'V-tail airfoil: y/c [–]', tailNote);
        for (const [end, coords] of ends) {
          const cr = crossing(coords);
          if (cr) div.insertAdjacentHTML('beforeend', `<p class="meta"><span class="b">The wing’s ${end} airfoil’s surfaces cross</span> from x/c ${f(cr[0], 2)} to ${f(cr[1], 2)}: its thickness there is negative.</p>`);
        }
        div.insertAdjacentHTML('beforeend', `<p class="meta">Between the root and the tip, each station’s airfoil is the two blended linearly in eta, the fraction of the half-span.</p>`);
        return;
      }
      const cross = crossing(g.wing_airfoil);
      foil(g.wing_airfoil, 'Wing airfoil: y/c [–]', `${pct(p.airfoil_max_thickness)}% thick, ${pct(p.airfoil_max_camber)}% camber`);
      foil(g.vtail_airfoil, 'V-tail airfoil: y/c [–]', tailNote);
      if (cross) div.insertAdjacentHTML('beforeend', `<p class="meta"><span class="b">The wing airfoil's surfaces cross</span> from x/c ${f(cross[0], 2)} to ${f(cross[1], 2)}: its thickness there is negative.</p>`);
    });

    // Spar
    block(el, `<h2>Spar</h2>`, div => {
      if (!g.spar_diameters) { // The constructions of 2026-12-27: stacked caps on a web, to the tip
        const layers = capLayers(g), color = kindColor(t, d);
        chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panelPx: 200, x: { range: [0, half * 1.02] }, panels: [{
          title: `Layers of cap stock (${esc(get(d, 'params', 'construction_settings', 'cap_stock') || 'strip 0.3 x 3 mm')}) in each spar cap [–]`,
          traces: [line(layers.x.map(e => e * half), layers.n, color, { line: { color, width: 2.4, shape: 'hv' }, mode: 'lines+markers', marker: { size: 6, color }, hovertemplate: '%{y:.2f} layers from %{x:.3f} m<extra></extra>' })],
          y: { range: [0, 1.15 * Math.max(1, maxOf(layers.n))] },
        }] });
        div.insertAdjacentHTML('beforeend', `<p class="meta">Carbon caps, top and bottom, stacked and staggered on a vertical-grain balsa web, at ${pct(g.spar_x_over_c, 0)}% of the local chord, from the root to the tip; ${g.cap_layer_steps ? 'each step is where a layer ends' : 'each step holds from its station to the next'}.${document.getElementById('constructions') ? ' Their margins are on the Constructions tab.' : ''}</p>`);
        return;
      }
      const eta = g.stations, dia = g.spar_diameters;
      const y = eta.map(e => e * half);
      const panel = {
        title: 'Spar outer diameter [mm]',
        traces: [line(y, dia.map(x => 1e3 * x), t.a, { line: { color: t.a, width: 2.4, shape: 'hv' }, mode: 'lines+markers', marker: { size: 6, color: t.a }, hovertemplate: '%{y:.2f} mm from %{x:.3f} m<extra></extra>' })],
        shapes: ok(g.spar_end) ? [vline(g.spar_end * half, t.ctx, 'dash')] : [],
        ann: ok(g.spar_end) ? [label(g.spar_end * half, 1, 'spar ends', t.ink2, { yref: 'domain', yanchor: 'top' })] : [],
        y: { range: [0, 1.15 * maxOf(dia) * 1e3] },
      };
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels: [panel], panelPx: 220, x: { range: [0, half * 1.02] } });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each tube runs from its station to the next at that station's diameter; the spar sits at ${pct(g.spar_x_over_c, 0)}% of the local chord.</p>`);
    });
  };

  // 4. 3D: the mesh of each part, with an exploded view
  TABS.view3d = (el, d) => {
    const parts = d.mesh;
    if (!parts) { el.insertAdjacentHTML('beforeend', na(d, 'mesh', 'The 3D model')); return; }
    const t = theme();
    const groups = [...new Set(parts.map(p => p.group))];
    const groupNames = { wing: 'Wing', tail: 'V-tail', fuselage: 'Pod and boom', avionics: 'Brick and battery', propulsion: 'Motor and propeller', spar: 'Spar' };
    const div = block(el, `<h2>3D model</h2>
      <div class="controls">
        <label>Explode <input type="range" min="0" max="1.5" step="0.05" value="0" id="explode"> <span id="explode-value">0.00</span>×</label>
        ${groups.map(g => `<label><input type="checkbox" data-group="${esc(g)}" checked> ${esc(groupNames[g] || g)}</label>`).join('')}
        <button id="reset-view" type="button">Reset view</button>
      </div>`);
    const plot = plotDiv(div);
    const camera = { eye: { x: -0.95, y: -1.0, z: 0.65 }, up: { x: 0, y: 0, z: 1 }, center: { x: 0, y: 0, z: 0 }, projection: { type: 'orthographic' } };
    const visible = Object.fromEntries(groups.map(g => [g, true]));
    const ON_DARK = { '#222222': '#6b7480', '#3c424b': '#b4bcc7', '#59616d': '#8f99a6' }; // Carbon, on the dark page
    const traces = parts.map(p => ({
      type: 'mesh3d', name: p.name, x: p.x, y: p.y, z: p.z, i: p.i, j: p.j, k: p.k,
      color: (t.bg !== '#fff' && ON_DARK[p.color]) || p.color, flatshading: !!p.flat, opacity: p.opacity ?? 1,
      lighting: { ambient: 0.75, diffuse: 0.55, specular: 0.1, roughness: 0.7, fresnel: 0.05, facenormalsepsilon: 0 }, lightposition: { x: -1e3, y: -2e3, z: 4e3 },
      hovertemplate: `${esc(p.name)}<extra></extra>`,
    }));
    // The axes' ranges with the parts moved by the factor s, at equal scales; a meter as long on the screen whatever s
    const frame = s => {
      const at = (k, i) => {
        let lo = Infinity, hi = -Infinity;
        for (const p of parts) for (const v of p[k]) { lo = Math.min(lo, v + s * p.explode[i]); hi = Math.max(hi, v + s * p.explode[i]); }
        return [lo - 0.03, hi + 0.03];
      };
      return ['x', 'y', 'z'].map(at);
    };
    const widest = Math.max(...frame(0).map(r => r[1] - r[0])), perMeter = (narrow() ? 1.7 : 2.9) / widest;
    const aspect = ranges => Object.fromEntries(ranges.map((r, i) => ['xyz'[i], perMeter * (r[1] - r[0])]));
    const ranges = frame(0);
    const sceneAxis = (title, range) => ({ range, title: { text: title, font: { color: t.ink2 } }, color: t.ink2, gridcolor: t.rule2, zerolinecolor: t.rule, linecolor: t.rule, backgroundcolor: 'rgba(0,0,0,0)', showbackground: false, showspikes: false });
    Plotly.react(plot, traces, base(t, {
      height: narrow() ? 460 : 680, margin: { l: 0, r: 0, t: 0, b: 0 },
      scene: { aspectmode: 'manual', aspectratio: aspect(ranges), camera, xaxis: sceneAxis('x [m]', ranges[0]), yaxis: sceneAxis('y [m]', ranges[1]), zaxis: sceneAxis('z [m]', ranges[2]), dragmode: 'orbit' },
    }), CONFIG);
    const slider = $('#explode', div), out = $('#explode-value', div);
    slider.oninput = () => {
      const s = Number(slider.value);
      out.textContent = s.toFixed(2);
      Plotly.restyle(plot, {
        x: parts.map(p => p.x.map(v => v + s * p.explode[0])),
        y: parts.map(p => p.y.map(v => v + s * p.explode[1])),
        z: parts.map(p => p.z.map(v => v + s * p.explode[2])),
      });
      const r = frame(s);
      Plotly.relayout(plot, { 'scene.xaxis.range': r[0], 'scene.yaxis.range': r[1], 'scene.zaxis.range': r[2], 'scene.aspectratio': aspect(r) });
    };
    div.querySelectorAll('input[data-group]').forEach(box => (box.onchange = () => {
      visible[box.dataset.group] = box.checked;
      Plotly.restyle(plot, { visible: parts.map(p => visible[p.group]) });
    }));
    $('#reset-view', div).onclick = () => Plotly.relayout(plot, { 'scene.camera': camera });
    div.insertAdjacentHTML('beforeend', `<p class="meta">Orthographic, at equal scales. Drag to turn, scroll to zoom. The exploded view moves each part along its own direction by the factor [m].</p>`);
  };

  // 5. Mass
  TABS.mass = (el, d) => {
    const m = d.mass;
    if (!m) { el.insertAdjacentHTML('beforeend', na(d, 'mass', 'The mass breakdown')); return; }
    const t = theme();
    const parts = [...m.parts].sort((a, b) => a.mass - b.mass);
    block(el, `<h2>Mass: ${f(1e3 * m.total, 1)} g</h2>
      <div class="cards">${card('All-up mass', f(1e3 * m.total, 2), 'g')}${card('CG, x', f(1e3 * m.cg[0], 1), 'mm', `from the wing's root leading edge; z ${f(1e3 * m.cg[2], 1)} mm`)}${card('Inertia I<sub>xx</sub>, I<sub>yy</sub>, I<sub>zz</sub>', `${sig(1e3 * m.inertia.Ixx, 3)}, ${sig(1e3 * m.inertia.Iyy, 3)}, ${sig(1e3 * m.inertia.Izz, 3)}`, 'g·m²', 'about the CG')}</div>`);
    block(el, '', div => {
      const nar = narrow();
      const bar = { type: 'bar', orientation: 'h', x: parts.map(p => 1e3 * p.mass), y: parts.map(p => partName(p.name)), marker: { color: t.a }, text: parts.map(p => `${f(1e3 * p.mass, 2)} g`), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink }, hovertemplate: '%{y}: %{x:.2f} g<extra></extra>' };
      const height = 60 + 26 * parts.length;
      Plotly.react(plotDiv(div), [bar], base(t, {
        height, margin: { l: nar ? 150 : 250, r: 60, t: 10, b: 46 }, bargap: 0.3,
        xaxis: axis(t, 'Mass [g]', { range: [0, 1.15e3 * maxOf(parts.map(p => p.mass))] }),
        yaxis: axis(t, null, { automargin: true, ticks: '', showline: false, tickfont: { size: nar ? 11 : 13 } }),
      }), CONFIG);
    });
    block(el, '<h2>Where the mass sits</h2>', div => {
      const area = parts.map(p => 6 + 40 * Math.sqrt(p.mass / maxOf(parts.map(q => q.mass))));
      const traces = [{ type: 'scatter', mode: 'markers', x: parts.map(p => p.x), y: parts.map(p => p.z), marker: { size: area, color: rgba(t.a, 0.35), line: { color: t.a, width: 1 } }, text: parts.map(p => `${partName(p.name)}: ${f(1e3 * p.mass, 2)} g`), hovertemplate: '%{text}<br>x %{x:.3f} m, z %{y:.3f} m<extra></extra>' },
        mark(m.cg[0], m.cg[2], t.b, 'CG', { marker: { symbol: 'circle-cross-open', size: 14, color: t.b, line: { width: 2, color: t.b } } })];
      const big = [...parts].sort((a, b) => b.mass - a.mass).slice(0, 5);
      const ann = big.map(p => label(p.x, p.z, esc(partName(p.name)), t.ink2, { yanchor: 'bottom', yshift: 10, xanchor: 'center', xshift: 0, font: { size: 11, color: t.ink2 } }));
      ann.push(label(m.cg[0], m.cg[2], 'CG', t.b, { yanchor: 'top', yshift: -10, xanchor: 'center', xshift: 0 }));
      chart(plotDiv(div), { xtitle: 'x [m]', panels: [{ title: 'z [m]', traces, ann, y: { range: range(parts.map(p => p.z).concat([m.cg[2]]), 0.5) } }], panelPx: 260 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Side view of each part's CG, the area of its marker in proportion to its mass; the five heaviest are named.</p>`);
    });
    const rows = [...m.parts].sort((a, b) => b.mass - a.mass).map(p => row([esc(partName(p.name)), f(1e3 * p.mass, 2), pct(p.mass / m.total), f(1e3 * p.x, 1), f(1e3 * p.y, 1), f(1e3 * p.z, 1)]));
    rows.push(row(['<b>Total, at the CG</b>', `<b>${f(1e3 * m.total, 2)}</b>`, '100.0', `<b>${f(1e3 * m.cg[0], 1)}</b>`, f(1e3 * m.cg[1], 1), f(1e3 * m.cg[2], 1)]));
    block(el, `<h2>Masses and positions</h2>${table(['Part', { text: 'Mass [g]', cls: 'num' }, { text: 'Share [%]', cls: 'num' }, { text: 'x [mm]', cls: 'num' }, { text: 'y [mm]', cls: 'num' }, { text: 'z [mm]', cls: 'num' }], rows)}`);
  };

  // 6. Aerodynamics
  TABS.aero = (el, d) => {
    const t = theme();
    block(el, '<h2>Speed polar</h2>', div => {
      const pol = d.polar;
      if (!pol) { div.insertAdjacentHTML('beforeend', na(d, 'polar', 'The speed polar')); return; }
      const pts = [['stall', pol.stall, t.ctx], ['min sink', pol.min_sink, t.a], ['best glide', pol.best_glide, t.b]].filter(p => p[1] && ok(p[1].speed));
      const value = (pt, key) => (key === 'sink_rate' && pt.sink_rate == null && ok(pt.speed) && ok(pt.gamma) ? -pt.speed * Math.sin(pt.gamma * Math.PI / 180) : pt[key]);
      const mk = (title, key, extra) => {
        const traces = [line(pol.speed, pol[key], t.a, { name: title, mode: 'lines+markers', marker: { size: 4, color: t.a }, hovertemplate: `%{y:.3f} at %{x:.2f} m/s<extra></extra>` })];
        const shapes = pts.map(([, p, c]) => vline(p.speed, c === t.a ? t.ctx : c, 'dot'));
        for (const [name, p, c] of pts) {
          const y = value(p, key);
          if (ok(y)) traces.push(mark(p.speed, y, c, name));
        }
        return Object.assign({ title, traces, shapes }, extra || {});
      };
      const panels = [
        mk('Sink rate [m/s]', 'sink_rate', { ann: pts.map(([name, p, c], k) => label(p.speed, 1, `${name} ${f(p.speed, 2)} m/s`, c === t.ctx ? t.ink2 : c, { yref: 'domain', yanchor: 'top', yshift: -16 * k, xshift: 4 })), y: { range: [0, Math.min(1.02 * maxOf(pol.sink_rate), Math.max(1, 5 * (get(pol, 'min_sink', 'sink_rate') || 0.2)))] } }),
        mk('Glide ratio L/D [–]', 'LD', { shapes: [hline(6, t.ctx)], ann: [label(1, 6, 'L/D = 6', t.ink2, { xref: 'domain', xanchor: 'right', yanchor: 'bottom' })] }),
        mk('Lift coefficient C<sub>L</sub> [–]', 'CL'),
        mk('Elevator, trailing edge down [deg]', 'elevator'),
      ];
      for (const p of panels.slice(1)) p.shapes = (p.shapes || []).concat(pts.map(([, q, c]) => vline(q.speed, c === t.a ? t.ctx : c, 'dot')));
      const pv = get(d, 'performance', 'polar_speeds'), ps = get(d, 'performance', 'polar_sink_rates');
      if (Array.isArray(pv) && Array.isArray(ps)) panels[0].traces.push({ type: 'scatter', mode: 'markers', x: pv, y: ps, name: 'optimizer', marker: { symbol: 'circle-open', size: 8, color: t.ink2, line: { width: 1.2 } }, hovertemplate: 'optimizer: %{y:.3f} m/s at %{x:.2f} m/s<extra></extra>' });
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panels, panelPx: narrow() ? 160 : 190 });
      const r = robustness(pol);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Trimmed straight glides (AeroBuildup, the elevator trims)${Array.isArray(pv) ? '; open circles: the optimizer\'s own trimmed points' : ''}. Within 5% of the minimum sink rate from ${rangeText(r && r.b5)} m/s (elevator travel ${f(r && r.b5.elevator, 2)}°), within 10% from ${rangeText(r && r.b10)} m/s; L/D ≥ 6 from ${rangeText(r && r.ld6, 1)} m/s.</p>`);
    });

    block(el, '<h2>Trimmed lift curve</h2>', div => {
      const lc = d.lift_curve, pol = d.polar;
      if (!lc) { div.insertAdjacentHTML('beforeend', na(d, 'lift_curve', 'The trimmed lift curve')); return; }
      const { bands, alphaMax, CLmax } = liftDips(lc, get(pol, 'stall', 'alpha'));
      const marks = [['stall', get(pol, 'stall'), t.ink2], ['min sink', get(pol, 'min_sink'), t.a]].filter(m => m[1]);
      const p1 = {
        title: 'Trimmed lift coefficient C<sub>L</sub> [–]',
        traces: [line(lc.alpha, lc.CL, t.a, { name: 'C_L', mode: 'lines+markers', marker: { size: 3, color: t.a }, hovertemplate: 'C_L %{y:.3f} at %{x:.2f}°<extra></extra>' }),
          ...marks.filter(m => ok(m[1].alpha) && ok(m[1].CL)).map(([n, q, c]) => mark(q.alpha, q.CL, c, n))],
        shapes: dipShapes(bands, t),
        ann: [...dipLabels(bands, t), ...marks.filter(m => ok(m[1].alpha) && ok(m[1].CL)).map(([n, q, c]) => label(q.alpha, q.CL, n, c, { yanchor: 'bottom', yshift: 8, xanchor: 'center', xshift: 0 }))],
        free: true, xtitle: 'Angle of attack [deg]',
      };
      const sBands = bands.map(b => bandSpeeds(lc, b)).filter(Boolean);
      const p2 = {
        title: 'Elevator to trim, trailing edge down [deg]',
        traces: [line(lc.speed, lc.elevator, t.a, { name: 'elevator', mode: 'lines+markers', marker: { size: 3, color: t.a }, hovertemplate: '%{y:.2f}° at %{x:.2f} m/s<extra></extra>' }),
          ...marks.filter(m => ok(m[1].speed) && ok(m[1].elevator)).map(([n, q, c]) => mark(q.speed, q.elevator, c, n))],
        shapes: dipShapes(sBands, t),
        ann: [...dipLabels(sBands, t), ...marks.filter(m => ok(m[1].speed) && ok(m[1].elevator)).map(([n, q, c]) => label(q.speed, q.elevator, n, c, { yanchor: 'bottom', yshift: 8, xanchor: 'center', xshift: 0 }))],
        free: true, xtitle: 'Airspeed [m/s]', x: { range: lcSpeedRange([lc], get(pol, 'min_sink', 'speed')) },
      };
      const stallA = get(pol, 'stall', 'alpha');
      travelAxis(p2, range(lc.elevator.map((v, k) => (lc.speed[k] <= p2.x.range[1] && (!ok(stallA) || lc.alpha[k] <= stallA) ? v : null)), 0.05), t);
      chart(plotDiv(div), { panels: [p1, p2], gap: 84, panelPx: narrow() ? 190 : 230 });
      const dipText = bands.length
        ? `<span class="b">C<sub>L</sub> falls as α rises</span> over ${bands.map(b => `${f(b[0], 2)}–${f(b[1], 2)}°`).join(', ')}, below the curve's highest C<sub>L</sub> (${f(CLmax, 3)} at ${f(alphaMax, 2)}°): there the elevator–speed relation has a flat spot or turns back.`
        : `No dip: C<sub>L</sub> rises with α up to its highest value, ${f(CLmax, 3)} at ${f(alphaMax, 2)}°.`;
      const stallText = ok(stallA) && ok(alphaMax) && stallA < alphaMax - 0.3 ? ` The speed polar's stall (the first maximum, ${f(stallA, 2)}°) is below that highest C<sub>L</sub>.` : '';
      div.insertAdjacentHTML('beforeend', `<p class="meta">Trimmed straight glides on the undeformed wing (AeroBuildup), from −2° to 20°; gaps where the trim fails. The stall and min-sink marks come from the speed polar, on the flexible wing, so they can sit off the curve. ${dipText}${stallText}</p>`);
    });

    block(el, '<h2>Circling polar</h2>', div => {
      const c = d.circling;
      if (!c) { div.insertAdjacentHTML('beforeend', na(d, 'circling', 'The circling polar')); return; }
      const bank = c.midday.bank_angle;
      const best = [['midday', c.midday.best, 'solid'], ['early morning', c.early_morning.best, 'dash']];
      const panels = [
        { title: 'Sink rate [m/s]', traces: [line(bank, c.midday.sink_rate, t.a, { mode: 'lines+markers', marker: { size: 5 } })], y: { range: range(c.midday.sink_rate, 0.08, true) } },
        { title: 'Turn radius [m]', traces: [line(bank, c.midday.radius, t.a, { mode: 'lines+markers', marker: { size: 5 } })], y: { type: 'log' } },
        {
          title: 'Climb rate in the thermal [m/s]',
          traces: best.flatMap(([name, b, dash]) => [line(bank, c[name === 'midday' ? 'midday' : 'early_morning'].climb_rate, t.a, { name, line: { color: t.a, width: 2, dash } }), b ? mark(b.bank_angle, b.climb_rate, t.a, `best, ${name}`) : null]).filter(Boolean),
          labels: best.map(([name]) => ({ xs: bank, ys: c[name === 'midday' ? 'midday' : 'early_morning'].climb_rate, text: name, color: t.a })),
          ann: best.filter(([, b]) => b && ok(b.climb_rate)).map(([name, b]) => label(b.bank_angle, b.climb_rate, `${f(b.climb_rate, 2)} m/s at ${f(b.bank_angle, 0)}°`, t.ink, { yanchor: 'bottom', yshift: 6, xanchor: 'center', xshift: 0 })),
          shapes: [hline(0, t.ctx, 'solid')],
        },
      ];
      // Room above the best points for their labels, below the panel's title
      const cr = range([c.midday.climb_rate, c.early_morning.climb_rate], 0.08);
      if (cr) panels[2].y = { range: [cr[0], cr[1] + 0.3 * (cr[1] - cr[0])] };
      chart(plotDiv(div), { xtitle: 'Bank angle [deg]', panels, panelPx: narrow() ? 160 : 190 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Banked glides, each at its own speed of least sink below the stall, trimmed by elevator and rudder, circling about the center of an Allen thermal 30 m up: midday w* = ${f(c.midday.thermal && c.midday.thermal.w_star, 1)} m/s (peak updraft ${f(c.midday.thermal && c.midday.thermal.w_peak, 2)} m/s), early morning w* = ${f(c.early_morning.thermal && c.early_morning.thermal.w_star, 1)} m/s (peak ${f(c.early_morning.thermal && c.early_morning.thermal.w_peak, 2)} m/s). The radius axis is logarithmic. ${circlingEndText(c, 'The')} No limit is set on the sideslip here; the optimizer's own 25° turn flies at the speed that holds it within ${TURN_SIDESLIP_MAX}°, there ${f(Math.abs(get(d, 'performance', 'turn_sideslip')), 1)}°.</p>`);
    });

    block(el, '<h2>Airfoil polars</h2>', div => {
      const af = d.airfoil;
      if (!af) { div.insertAdjacentHTML('beforeend', na(d, 'airfoil', 'The airfoil polars')); return; }
      const grid = document.createElement('div');
      grid.className = 'grid2';
      div.appendChild(grid);
      const dashes = { 9: 'solid', 7: 'dash', 5: 'dot' };
      const ncs = Object.keys(af.wing).sort((a, b) => b - a);
      const alpha = af.alpha;
      const one = (title, xtitle, xs, ys, names, labelsAtEnd, dash = []) => {
        const box = document.createElement('div');
        grid.appendChild(box);
        const traces = xs.map((x, k) => line(x, ys[k], t.a, { name: names[k], line: { color: t.a, width: k === 0 ? 2.4 : 1.6, dash: dash[k] || 'solid' } }));
        const labels = labelsAtEnd ? ys.map((y, k) => ({ xs: xs[k], ys: y, text: names[k], color: t.a })) : [];
        chart(plotDiv(box), { xtitle, panels: [{ title, traces, labels }], panelPx: 260, mr: labelsAtEnd ? (narrow() ? 70 : 84) : 16 });
        return box;
      };
      const cl = ncs.map(n => af.wing[n].CL), cd = ncs.map(n => af.wing[n].CD);
      const names = ncs.map(n => `n<sub>crit</sub> ${n}`);
      const dl = ncs.map(n => dashes[n]);
      one(`Wing section C<sub>l</sub> [–], Re ${f(af.Re / 1e3, 1)}k`, 'Angle of attack [deg]', ncs.map(() => alpha), cl, names, true, dl);
      const endurance = ncs.map((n, k) => cl[k].map((c, j) => (ok(c) && ok(cd[k][j]) && c > 0 ? Math.pow(c, 1.5) / cd[k][j] : null)));
      one('Wing section C<sub>l</sub><sup>1.5</sup>/C<sub>d</sub> [–]', 'Section lift coefficient C<sub>l</sub> [–]', cl, endurance, names, true, dl);
      const vt = af.vtail;
      one(`V-tail section C<sub>l</sub> [–], Re ${f(vt.Re / 1e3, 1)}k`, 'Angle of attack [deg]', [alpha], [vt.CL], ['tail'], false);
      one('V-tail section C<sub>d</sub> [–]', 'Section lift coefficient C<sub>l</sub> [–]', [vt.CL], [vt.CD], ['tail'], false);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Section polars from NeuralFoil (model "medium", as AeroBuildup uses it), each at one Reynolds number: the wing's at Re = ${f(af.Re / 1e3, 1)}k, that of its mean aerodynamic chord at the optimizer's minimum-sink speed (${f(get(d, 'performance', 'speed'), 2)} m/s); the V-tail's at Re = ${f(vt.Re / 1e3, 1)}k, the wing's scaled by the ratio of their mean chords. AeroBuildup assumes n<sub>crit</sub> = 9; 5 and 7 stand for a more turbulent sky.</p>`);
    });

    block(el, '<h2>Spanwise loads</h2>', div => {
      const s = d.spanwise;
      if (!s) { div.insertAdjacentHTML('beforeend', na(d, 'spanwise', 'The spanwise loads')); return; }
      const cases = [['min_sink', 'min sink', 'solid'], ['slow', `slow (${speedRatios(d)[0]}× speed)`, 'dash']].filter(c => s[c[0]]);
      const half = (get(d, 'performance', 'span') || 1) / 2;
      const se = get(d, 'geometry', 'spar_end');
      const spar = ok(se) ? [vline(se * half, t.ctx, 'dash')] : [];
      const panels = [
        {
          title: 'Section C<sub>l</sub> and NeuralFoil C<sub>l,max</sub> (thin) [–]',
          traces: cases.flatMap(([k, n, dash]) => [line(s[k].distance_from_root, s[k].CL, t.a, { name: `${n}: C_l`, line: { color: t.a, width: 2.2, dash } }), line(s[k].distance_from_root, s[k].CL_max, t.a, { name: `${n}: C_l,max`, line: { color: t.a, width: 1, dash }, opacity: 0.6 })]),
          labels: cases.map(([k, n]) => ({ xs: s[k].distance_from_root, ys: s[k].CL, text: n, color: t.a })), shapes: spar,
        },
        {
          title: 'Stall margin C<sub>l,max</sub> − C<sub>l</sub> [–]',
          traces: cases.map(([k, n, dash]) => line(s[k].distance_from_root, s[k].stall_margin, t.a, { name: n, line: { color: t.a, width: 2.2, dash } })),
          labels: cases.map(([k, n]) => ({ xs: s[k].distance_from_root, ys: s[k].stall_margin, text: n, color: t.a })), shapes: spar.concat([hline(0, t.ctx, 'solid')]),
          ann: ok(se) ? [label(se * half, 0, 'spar ends', t.ink2, { yref: 'domain', yanchor: 'bottom', xanchor: 'right', xshift: -4 })] : [],
        },
      ];
      if (cases.every(([k]) => s[k].lift_per_span)) panels.push({
        title: 'Lift per span [N/m]',
        traces: cases.map(([k, n, dash]) => line(s[k].distance_from_root, s[k].lift_per_span, t.a, { name: n, line: { color: t.a, width: 2.2, dash } })),
        labels: cases.map(([k, n]) => ({ xs: s[k].distance_from_root, ys: s[k].lift_per_span, text: n, color: t.a })), shapes: spar,
      });
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels, panelPx: narrow() ? 170 : 200, x: { range: [0, half] } });
      div.insertAdjacentHTML('beforeend', '<p class="meta">LiftingLine ("medium") on the trimmed airplane; the stall margin is smoothed over half a chord.</p>');
    });
  };

  // 7. Stability and control
  TABS.stability = (el, d) => {
    const t = theme();
    const p = d.performance || {}, st = d.stability, k = keys(d);
    block(el, `<h2>Static stability</h2><div class="cards">
      ${card('Static margin', pct(k.sm), '% MAC', `this page's analysis (AeroBuildup at min sink). The optimizer's: ${pct(p.static_margin)}% (its bound: at least ${pct(STATIC_MARGIN_MIN, 0)}%), and ${pct(p.static_margin_dive)}% at the dive speed`)}
      ${card('Neutral point', f(1e3 * k.xnp, 1), 'mm', `CG at ${f(1e3 * k.xcg, 1)} mm, from the wing's root leading edge`)}
      ${card('Tail volumes', `${f(p.horizontal_tail_volume, 3)}, ${f(p.vertical_tail_volume, 4)}`, '', 'horizontal, vertical')}
      ${card('Spiral parameter', f(p.spiral_parameter, 2), '', `C<sub>nβ</sub> ${f(p.Cnb, 3)}, C<sub>lβ</sub> ${f(p.Clb, 3)} [1/rad]; roll control V<sub>v</sub>B ${f(p.roll_control, 3)}`)}
    </div>`);
    block(el, '<h2>Neutral point by method</h2>', div => {
      const np = st && st.neutral_points;
      if (!np) { div.insertAdjacentHTML('beforeend', na(d, 'stability', 'The neutral points')); return; }
      const methods = Object.keys(np).filter(k => np[k] && typeof np[k] === 'object' && 'x_np' in np[k]);
      const names = { AeroBuildup: 'AeroBuildup', LiftingLine: 'Lifting line', VortexLatticeMethod: 'Vortex lattice' };
      const traces = [], ann = [];
      methods.forEach((m, k) => {
        traces.push(mark(np[m].x_np, k, k === 0 ? t.a : t.ctx, names[m] || m, { marker: { size: 11, color: k === 0 ? t.a : t.ctx, symbol: 'diamond' } }));
        ann.push(label(np[m].x_np, k, `${names[m] || m}: ${pct(np[m].static_margin)}%`, k === 0 ? t.a : t.ink2, { xshift: 9 }));
      });
      const shapes = [vline(np.x_cg, t.b, 'solid')];
      ann.push(label(np.x_cg, 1, 'CG', t.b, { yref: 'domain', yanchor: 'top', xshift: 4 }));
      const xs = methods.map(m => np[m].x_np).concat([np.x_cg]);
      const lo = Math.min(...xs), hi = Math.max(...xs), span = Math.max(hi - lo, 0.2 * np.mac);
      chart(plotDiv(div), { xtitle: 'Neutral point and CG, x from the wing root\'s leading edge [m]', panels: [{ title: '', traces, ann, shapes, y: { range: [-0.7, methods.length - 0.3], showticklabels: false, ticks: '', showgrid: false, zeroline: false } }], height: 90 + 34 * methods.length, mt: 10, x: { range: [lo - 0.15 * span, hi + 0.6 * span] } });
      const rows = methods.map(m => row([names[m] || m, f(np[m].x_np, 4), pct(np[m].static_margin), f(np[m].CLa, 2), f(np[m].Cma, 3), f(get(np[m], 'wing', 'CLa'), 2), f(get(np[m], 'tail', 'CLa'), 3), f(np[m].tail_efficiency, 2)]));
      div.insertAdjacentHTML('beforeend', table(['Method', { text: 'x<sub>np</sub> [m]', cls: 'num' }, { text: 'Static margin [%]', cls: 'num' }, { text: 'C<sub>Lα</sub> [1/rad]', cls: 'num' }, { text: 'C<sub>mα</sub> [1/rad]', cls: 'num' }, { text: 'Wing C<sub>Lα</sub>', cls: 'num' }, { text: 'Tail C<sub>Lα</sub>', cls: 'num' }, { text: 'Tail efficiency', cls: 'num' }], rows) +
        `<p class="meta">Secants over ±1° at the minimum-sink trim, moments about the CG (x<sub>cg</sub> ${f(np.x_cg, 4)} m, MAC ${f(np.mac, 4)} m). Tail efficiency: the tail's lift slope in the airplane over its slope alone. The vortex lattice has no fuselage.</p>`);
    });
    block(el, '<h2>CG range</h2>', div => {
      const cg = st && st.cg_range;
      if (!cg) { div.insertAdjacentHTML('beforeend', na(d, 'stability', 'The CG range')); return; }
      const x = cg.x_cg;
      const design = [vline(cg.x_cg_design, t.b, 'solid')];
      const panels = [
        { title: 'Static margin [% MAC]', traces: [line(x, cg.static_margin.map(v => (ok(v) ? 100 * v : null)), t.a, { mode: 'lines+markers', marker: { size: 5 } })], shapes: design.concat([hline(100 * STATIC_MARGIN_MIN, t.ctx), hline(0, t.ctx, 'solid')]), ann: [label(0, 100 * STATIC_MARGIN_MIN, `${pct(STATIC_MARGIN_MIN, 0)}% (the optimizer's minimum)`, t.ink2, { xref: 'domain', yanchor: 'bottom' }), label(cg.x_cg_design, 1, 'design CG', t.b, { yref: 'domain', yanchor: 'top' })] },
        { title: 'Elevator to trim [deg]', traces: [line(x, cg.elevator, t.a, { mode: 'lines+markers', marker: { size: 5 } })], shapes: design },
        { title: `Sink rate at ${f(cg.speed, 2)} m/s [m/s]`, traces: [line(x, cg.sink_rate, t.a, { mode: 'lines+markers', marker: { size: 5 } })], shapes: design },
      ];
      chart(plotDiv(div), { xtitle: 'CG position x<sub>cg</sub> [m]', panels, panelPx: narrow() ? 150 : 170 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">The CG moved as by ballast of no mass, from 15% of the MAC ahead of the design's CG to 10% behind it, gliding at the design's minimum-sink speed (AeroBuildup).</p>`);
    });
    block(el, '<h2>Dynamic modes</h2>', div => {
      div.insertAdjacentHTML('beforeend', modesTable(d) + modesNote(d));
      const modes = st && st.modes;
      if (!modes) return;
      const names = { phugoid: 'phugoid', short_period: 'short period', roll_subsidence: 'roll', dutch_roll: 'Dutch roll', spiral: 'spiral' };
      const re = modes.map(m => get(m, 'eigenvalue', 'real'));
      const sorted = re.map(Math.abs).sort((a, b) => b - a);
      const clip = sorted.length > 1 && sorted[0] > 6 * sorted[1] ? -2.2 * sorted[1] : null;
      const traces = [], ann = [];
      modes.forEach(m => {
        const r = m.eigenvalue.real, i = m.eigenvalue.imag;
        const off = clip != null && r < clip;
        const xr = off ? clip : r;
        const ys = Math.abs(i) > 1e-9 ? [Math.abs(i), -Math.abs(i)] : [0];
        traces.push({ type: 'scatter', mode: 'markers', x: ys.map(() => xr), y: ys, name: names[m.mode] || m.mode, marker: { symbol: off ? 'triangle-left' : 'x', size: 11, color: r > 0 ? t.b : t.a, line: { width: 2, color: r > 0 ? t.b : t.a } }, hovertemplate: `${names[m.mode] || m.mode}: ${sig(r, 3)} ± ${sig(Math.abs(i), 3)}i<extra></extra>` });
        ann.push(label(xr, ys[0], off ? `${names[m.mode] || m.mode}, Re λ = ${sig(r, 3)} (off scale)` : names[m.mode] || m.mode, r > 0 ? t.b : t.ink, { yanchor: 'bottom', yshift: 6, xanchor: off ? 'left' : 'center', xshift: off ? 6 : 0 }));
      });
      const xs = traces.flatMap(tr => tr.x), ys = traces.flatMap(tr => tr.y);
      chart(plotDiv(div), { xtitle: 'Real part of λ [1/s]', panels: [{ title: 'Imaginary part of λ [rad/s]', traces, ann, shapes: [vline(0, t.ctx, 'solid'), hline(0, t.ctx, 'solid')], y: { range: range(ys.concat([0]), 0.25) } }], panelPx: 300, x: { range: range(xs.concat([0]), 0.12) } });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Eigenvalues of the rigid-body modes on the complex plane; left of the axis decays. ${clip != null ? 'The fastest mode is drawn at the left edge, off the scale.' : ''}</p>`);
    });
  };

  // 8. Power and climb
  TABS.power = (el, d) => {
    const t = theme();
    const pw = d.power;
    if (!pw) { el.insertAdjacentHTML('beforeend', na(d, 'power', 'The climb analysis')); return; }
    const c = pw.climb;
    const V = c.airspeed, thr = c.throttle;
    const pick = cond => ({ i: thr.findIndex(x => Math.abs(x - cond.throttle) < 1e-9), j: V.findIndex(x => Math.abs(x - cond.airspeed) < 1e-9) });
    const marks = [['fastest', pw.fastest, t.b], ['cheapest', pw.cheapest, t.a]];
    block(el, `<h2>Climb</h2><div class="cards">
      ${card('Fastest climb', f(pw.fastest.climb_rate, 2), 'm/s', `this page's analysis: full throttle at ${f(pw.fastest.airspeed, 2)} m/s, ${f(pw.fastest.battery_current, 2)} A. ${climbOptLabel(d.performance || {}).replace(/^t/, 'T')}: ${f(get(d, 'performance', 'climb_rate'), 2)} m/s`)}
      ${card('Cheapest climb', f(pw.cheapest.climb_rate, 2), 'm/s', `${f(100 * pw.cheapest.throttle, 0)}% throttle at ${f(pw.cheapest.airspeed, 2)} m/s: ${f(pw.cheapest.energy_per_height, 1)} J/m, against ${f(pw.fastest.energy_per_height, 1)} J/m for the fastest`)}
    </div>`, div => {
      const shade = k => rgba(t.a, 1 - 0.65 * k / Math.max(1, thr.length - 1));
      const mk = (title, grid) => {
        const traces = thr.map((th, k) => line(V, grid[k], shade(k), { name: `${f(100 * th, 0)}% throttle`, line: { color: shade(k), width: k === 0 ? 2.4 : 1.6 }, hovertemplate: `${f(100 * th, 0)}%: %{y:.3f} at %{x:.2f} m/s<extra></extra>` }));
        const labels = thr.map((th, k) => ({ xs: V, ys: grid[k], text: `${f(100 * th, 0)}%`, color: shade(k) }));
        return { title, traces, labels };
      };
      const pc = mk('Climb rate [m/s]', c.climb_rate), cur = mk('Battery current, avionics included [A]', c.battery_current);
      const eh = mk('Battery energy per height gained [J/m]', c.energy_per_height.map(r => r.map(v => (ok(v) && v > 0 && v < 1e4 ? v : null))));
      for (const [name, cond, col] of marks) {
        const { i, j } = pick(cond);
        pc.traces.push(mark(cond.airspeed, cond.climb_rate, col, name, { marker: { size: 11, color: col, symbol: 'diamond', line: { color: t.bg, width: 1 } } }));
        pc.ann = (pc.ann || []).concat([label(cond.airspeed, cond.climb_rate, name, col, { yanchor: 'bottom', yshift: 8, xanchor: 'center', xshift: 0 })]);
        cur.traces.push(mark(cond.airspeed, cond.battery_current, col, name, { marker: { size: 11, color: col, symbol: 'diamond' } }));
        if (i >= 0 && j >= 0) eh.traces.push(mark(cond.airspeed, cond.energy_per_height, col, name, { marker: { size: 11, color: col, symbol: 'diamond' } }));
      }
      pc.shapes = [hline(0, t.ctx, 'solid')];
      eh.y = { type: 'log', tickvals: [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000], range: [Math.log10(0.8 * minOf(eh.traces.map(tr => tr.y))), Math.log10(Math.min(1.2 * maxOf(eh.traces.map(tr => tr.y)), 30 * minOf(eh.traces.map(tr => tr.y))))] };
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panels: [pc, cur, eh], panelPx: narrow() ? 180 : 210, mr: narrow() ? 56 : 70 });
      div.insertAdjacentHTML('beforeend', '<p class="meta">Steady straight climbs at each throttle (ESC duty) and airspeed, trimmed by the elevator; gaps where it cannot trim. Fastest: the best climb rate at full throttle. Cheapest: the least battery energy per metre gained, which the missions fly. The energy axis is logarithmic.</p>');
    });
    block(el, '<h2>Missions: flight time on one charge</h2>', div => {
      const rows = [];
      const mf = pw.mission_fastest, mc = pw.mission_cheapest;
      (mc.heights || LAUNCH).forEach((h, k) => rows.push(row([`${f(h, 0)} m`, f(mc.flight_time[k] / 60, 1), f(mc.climbs[k], 1), pct(mc.climbing_fraction[k]), f(mf.flight_time[k] / 60, 1), f(mf.climbs[k], 1), pct(mf.climbing_fraction[k])])));
      div.insertAdjacentHTML('beforeend', table(['Climb to', { text: 'Cheapest: flight time [min]', cls: 'num' }, { text: 'climbs', cls: 'num' }, { text: 'climbing [%]', cls: 'num' }, { text: 'Fastest: flight time [min]', cls: 'num' }, { text: 'climbs', cls: 'num' }, { text: 'climbing [%]', cls: 'num' }], rows) +
        `<p class="meta">Climb on the motor, glide down in still air at the minimum sink rate (the optimizer's, ${f(get(d, 'performance', 'sink_rate'), 3)} m/s), and repeat until the usable charge is spent; the avionics draw their current in the glide too.</p>`);
    });
    block(el, '<h2>Power budget</h2>', div => {
      const W = (get(d, 'mass', 'total') ?? get(d, 'performance', 'mass')) * G;
      const at = (cond) => {
        const { i, j } = pick(cond);
        const P = k => (i >= 0 && j >= 0 && c.power[k] ? c.power[k][i][j] : null);
        const g2 = k => (i >= 0 && j >= 0 && c[k] ? c[k][i][j] : null);
        return { cond, P, g: g2 };
      };
      const cols = [at(pw.fastest), at(pw.cheapest)];
      const q = (name, unit, fn, n = 2) => row([name, ...cols.map(x => { try { return f(fn(x), n); } catch (e) { return '—'; } }), { text: unit, cls: 'unit' }]);
      const rows = [
        q('Throttle', '%', x => 100 * x.cond.throttle, 0),
        q('Airspeed', 'm/s', x => x.cond.airspeed),
        q('Climb rate', 'm/s', x => x.cond.climb_rate),
        q('Flight path angle', 'deg', x => x.cond.flight_path_angle, 1),
        q('Angle of attack', 'deg', x => x.g('alpha'), 2),
        q('Elevator', 'deg', x => x.g('elevator'), 2),
        q('Propeller speed', 'rpm', x => x.cond.rpm, 0),
        q('Advance ratio J', '–', x => x.P('J'), 3),
        q('Thrust', 'N', x => x.cond.thrust, 3),
        q('Drag', 'N', x => x.g('drag'), 3),
        `<tr class="group"><th colspan="4">Power, from the cell to the climb</th></tr>`,
        q('Battery power (open-circuit voltage × current)', 'W', x => x.P('battery_power')),
        q('Motor: current', 'A', x => x.P('motor_current')),
        q('Motor: voltage', 'V', x => x.P('motor_voltage')),
        q('Motor efficiency (shaft / electrical)', '%', x => 100 * x.P('motor_efficiency'), 1),
        q('Shaft power', 'W', x => x.P('shaft_power')),
        q('Propeller efficiency', '%', x => 100 * x.P('propeller_efficiency'), 1),
        q('Propulsive power T·V', 'W', x => x.P('propulsive_power')),
        q('… into drag D·V', 'W', x => x.g('drag') * x.cond.airspeed),
        q('… into height W·V<sub>c</sub>', 'W', x => W * x.cond.climb_rate),
        q('Total efficiency (propulsive / battery)', '%', x => 100 * x.cond.total_efficiency, 1),
        q('Battery current, avionics included', 'A', x => x.cond.battery_current),
        q('Energy per height gained', 'J/m', x => x.cond.energy_per_height, 1),
      ];
      div.insertAdjacentHTML('beforeend', table(['Quantity', { text: 'Fastest', cls: 'num' }, { text: 'Cheapest', cls: 'num' }, { text: 'Unit', cls: 'unit' }], rows, 'narrow') + '<p class="meta">The UIUC propeller data and Drela\'s motor model, at the nominal cell voltage. The propulsive power splits into drag and climb: T·V = D·V + W·V<sub>c</sub>.</p>');
    });
  };

  // 9. Structure
  TABS.structure = (el, d) => {
    const t = theme();
    const s = d.structure, p = d.performance || {};
    block(el, '<h2>Wing bending</h2>', div => {
      if (!s) { div.insertAdjacentHTML('beforeend', na(d, 'structure', 'The structural analysis')); return; }
      const cases = [['one_g', '1 g', 'solid'], ['ultimate', `ultimate, n = ${f(s.n_ultimate, 1)}`, 'dash']].filter(c => s[c[0]]);
      const last = y => { const v = (y || []).filter(ok); return v[v.length - 1]; };
      const first = y => (y || []).filter(ok)[0];
      const mk = (title, fn, o = {}) => {
        const series = cases.map(([k, n, dash]) => ({ k, n, dash, y: fn(s[k]) }));
        return Object.assign({
          title,
          traces: series.map(sr => line(s[sr.k].y, sr.y, t.a, { name: sr.n, line: { color: t.a, width: 2.2, dash: sr.dash }, hovertemplate: `${sr.n}: %{y:.3g} at %{x:.3f} m<extra></extra>` })),
          ann: series.map(sr => label(0, (o.atRoot ? first : last)(sr.y), sr.n, t.a, o.atRoot ? { xanchor: 'left', yanchor: 'bottom', xshift: 4 } : { xref: 'domain', x: 1, xanchor: 'right', yanchor: 'bottom' })).map(a => (o.atRoot ? Object.assign(a, { x: s[cases[0][0]].y[0] }) : a)),
          shapes: ok(s.one_g.spar_end) ? [vline(s.one_g.spar_end, t.ctx, 'dash')] : [],
        }, o.extra || {});
      };
      const ratio = (st, sr) => st.map((v, k) => (ok(v) && ok(sr[k]) && sr[k] > 0 ? v / sr[k] : null));
      const spar = c => c.spar_stress.map(v => (ok(v) ? v / SPAR_STRENGTH : null));
      const tube = !isNew(d); // The earlier constructions' tube spar; the 2026-12-27 ones' members are below
      const panels = [
        mk('Shear [N]', c => c.shear, { atRoot: true }),
        mk('Bending moment [N·m]', c => c.bending_moment, { atRoot: true }),
        ...(tube ? [
          mk('Spar stress / its strength [–]', spar, { atRoot: true, extra: { shapes: [hline(1, t.b, 'solid')] } }),
          mk(`Wing structure (${esc(s.one_g.structure || 'skin')}) stress / its strength [–]`, c => ratio(c.wing_stress, c.wing_strength), { atRoot: true, extra: { shapes: [hline(1, t.b, 'solid')] } }),
        ] : []),
        mk('Deflection [mm]', c => c.heave.map(v => (ok(v) ? 1e3 * v : null))),
      ];
      if (ok(s.one_g.spar_end)) panels[0].ann.push(label(s.one_g.spar_end, 1, 'spar ends', t.ink2, { yref: 'domain', yanchor: 'top' }));
      if (tube) for (const k of [2, 3]) panels[k].ann.push(label(1, 1, 'failure', t.b, { xref: 'domain', xanchor: 'right', yanchor: 'bottom' }));
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels, panelPx: narrow() ? 140 : 160 });
      const n = s.load_factor || {};
      div.insertAdjacentHTML('beforeend', `<p class="meta">The right half of the wing as a cantilever under the min-sink lift distribution (LiftingLine) times the load factor, less its own weight. Limit load factor ${f(n.n_limit, 2)} (stall at ${f(n.speed, 1)} m/s: ${f(n.n_stall, 2)}; 3 m/s gust: ${f(n.n_gust, 2)}), times 1.5 for the ultimate load.${tube ? ` Spar strength: ${f(SPAR_STRENGTH / 1e9, 2)} GPa, the flexural minimum of pultruded carbon.` : ''} Tip deflection at 1 g: ${f(1e3 * s.one_g.tip_deflection, 1)} mm.${s.one_g.sheet_buckling_load_factor != null ? ` The D-tube’s sheet buckles at ${f(s.one_g.sheet_buckling_load_factor, 2)} g where the spar runs (as a curved panel, after Bruhn C9): whole at 1 g, where it stiffens the wing, and buckled at the ultimate load, where the spar carries the bending alone.` : ''}</p>`);
    });
    if (isNew(d)) block(el, '<h2>The wing’s members</h2>', div => {
      if (!d.construction) { div.insertAdjacentHTML('beforeend', na(d, 'construction', 'The members’ margins')); return; }
      membersChart(div, d, t);
    });
    block(el, '<h2>Twist</h2>', div => {
      const stations = get(d, 'geometry', 'stations');
      if (!stations || !p.twist) { div.insertAdjacentHTML('beforeend', na(d, 'geometry', 'The twist distributions')); return; }
      const half = p.span / 2;
      const y = stations.map(e => e * half);
      const n = stations.length;
      const env = p.envelope_twists || [];
      const series = [
        ['min sink', p.twist, t.a, 'solid', 2.6],
        ...speedRatios(d).map((r, k) => [`${r}× speed`, env.slice(k * n, (k + 1) * n).flat(), t.ctx, ['dot', 'dash', 'longdash', 'longdashdot'][k % 4], 1.6]),
        ['turn, 25° bank', p.turn_twist, t.ctx, 'dashdot', 1.6],
        ['climb', p.climb_twist, t.b, 'solid', 1.6],
      ].filter(sr => sr[1] && sr[1].length === n);
      const traces = series.map(([name, tw, col, dash, w]) => line(y, tw, col, { name, line: { color: col, width: w, dash }, hovertemplate: `${name}: %{y:.3f}° at %{x:.3f} m<extra></extra>` }));
      const labels = series.map(([name, tw, col]) => ({ xs: y, ys: tw, text: name, color: col === t.ctx ? t.ink2 : col, bold: col === t.a }));
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panels: [{ title: 'Elastic twist, nose up [deg]', traces, labels, shapes: [hline(0, t.ctx, 'solid')] }], panelPx: 280 });
      div.insertAdjacentHTML('beforeend', `<p class="meta">The wing's twist under its aerodynamic moment and lift, as the optimizer solved it at each flight condition (the envelope's speeds are multiples of the min-sink speed, ${f(p.speed, 2)} m/s).</p>`);
    });
    block(el, '<h2>Margins</h2>', div => {
      if (!s) { div.insertAdjacentHTML('beforeend', na(d, 'structure', 'The margins')); return; }
      const req = s.required_speed;
      const ae = s.aeroelastic || {};
      const sp = (name, v) => row([name, f(v, 1), f(req, 1), ok(v) && ok(req) ? `<span class="${v >= req ? 'good' : 'bad'}">${f(v / req, 2)}</span>` : '—']);
      const rows = [
        sp('Flutter speed', ae.flutter_speed),
        sp('Divergence speed', ae.divergence_speed),
        sp('Tail panel reversal speed', p.tail_reversal_speed),
        sp('Tail roll divergence speed', p.tail_roll_divergence_speed),
      ];
      let html = table(['Speed', { text: 'Speed [m/s]', cls: 'num' }, { text: 'Required, 1.2 V<sub>D</sub> [m/s]', cls: 'num' }, { text: 'Ratio [–]', cls: 'num' }], rows, 'narrow');
      html += `<p class="meta">V<sub>D</sub>, the dive speed: ${f(p.dive_speed, 2)} m/s. Flutter and divergence from AeroSandbox's AeroelasticAnalysis (vortex lattice, a beam on the spar axis); its inviscid tip twist at min sink, ${f(ae.tip_twist_inviscid, 2)}°, is about twice the viscous one.</p>`;
      const b = s.boom;
      if (b) {
        const fi = b.failure_indices || {};
        const fiRows = Object.entries(fi).map(([k, v]) => row([esc(k.replace(/_/g, ' ')), `<span class="${v < 1 ? 'good' : 'bad'}">${f(v, 3)}</span>`]));
        html += `<h3 style="margin-top:20px">Tail boom, under full ruddervator throw at ${f(b.speed, 2)} m/s</h3><p class="meta">Forces, moments, stresses and failure indices times 1.5; deflections and the twist at the load itself, as the optimizer holds the twist to 5° (a stiffness limit takes no factor of safety).</p>` + table(['Failure index (fails at 1)', { text: 'Value [–]', cls: 'num' }], fiRows, 'narrow') +
          table(['Load case', { text: 'Value', cls: 'num' }, { text: 'Unit', cls: 'unit' }], [
            row(['Elevator: tail lift', f(b.lift, 3), { text: 'N', cls: 'unit' }]),
            row(['… tail heave', f(1e3 * b.heave, 1), { text: 'mm', cls: 'unit' }]),
            row(['Rudder: side force', f(b.side_force, 3), { text: 'N', cls: 'unit' }]),
            row(['… sideways deflection', f(1e3 * b.sideways, 1), { text: 'mm', cls: 'unit' }]),
            row(['… torque', f(1e3 * b.torque, 2), { text: 'N·mm', cls: 'unit' }]),
            row(['… tail twist', f(b.twist, 2), { text: 'deg', cls: 'unit' }]),
            row(['Bending moment at the clamp', f(1e3 * b.bending_moment, 1), { text: 'N·mm', cls: 'unit' }]),
            row(['Axial stress at the clamp', f(b.stress / 1e6, 1), { text: 'MPa', cls: 'unit' }]),
          ], 'narrow');
      } else html += na(d, 'structure', 'The boom analysis');
      div.insertAdjacentHTML('beforeend', html);
    });
  };

  // 10. Trades: what the requirements and bounds cost, against the 2026 design
  TABS.trades = el => {
    const tr = F.trades;
    const t = theme();
    // Each construction re-optimized for each floor on the height per charge: designs option_<construction>_ascent_<floor>
    const ascentRuns = (F.order || [])
      .map(n => [n, n.match(/^option_(.+)_ascent_(\d+)$/)])
      .filter(([n, m]) => m && F.designs[n] && F.designs[n].performance);
    if (ascentRuns.length) {
      const groups = {};
      for (const [n, m] of ascentRuns) (groups[m[1]] = groups[m[1]] || { n, pts: [] }).pts.push([+m[2], F.designs[n].performance]);
      for (const g of Object.values(groups)) g.pts.sort((a, b) => a[0] - b[0]);
      // A floor binds where the design climbs no more than it asks (within 1 m): the multiplier is no test, as it
      // can be a little above zero where the design climbs 100 m more (EPS core at 300 m: 1.4e-6)
      const binds = q => ok(q[1].total_ascent) && q[1].total_ascent - q[0] < 1;
      const hs = xs => xs.map(q => f(q[0], 0)).join(', ') + ' m';
      // For each construction: at which floors the height per charge binds, and what sizes the battery where it does not
      let sizedByClimb = false;
      const bindText = Object.entries(groups).map(([c, g]) => {
        const on = g.pts.filter(binds), off = g.pts.filter(q => !binds(q));
        const climbs = xs => [...new Set(xs.map(q => f(q[1].total_ascent, 0)))].join(', ');
        let text = `<b>${esc(constructionName(c, g.n))}:</b> `;
        if (!off.length) text += `the floor binds at each of ${hs(on)}.`;
        else {
          text += on.length ? `the floor binds at ${hs(on)}; not at ${hs(off)}, where the optimum climbs ${climbs(off)} m anyway.` : `the floor binds at none of ${hs(off)}: the optimum climbs ${climbs(off)} m anyway.`;
          if (off.some(q => ok(q[1].climb_rate) && q[1].climb_rate - CLIMB_RATE_MIN < 0.005)) { text += ' The climb-rate floor sizes its battery there.'; sizedByClimb = true; }
        }
        return `<li>${text}</li>`;
      });
      const climbNote = !sizedByClimb ? '' : (`<p>Where the floor on the height does not bind, the floor on the climb rate, ${CLIMB_RATE_MIN} m/s at full throttle, sizes the battery: a bigger cell sags less under load, so it holds the climb rate, and the height per charge comes with it.</p>`);
      block(el, `<h2>Height per charge against sink</h2><p>Each way to build the wing, optimized again for each floor on the height that one charge climbs in still air (climbs at full throttle, each followed by a glide at minimum sink, the avionics on throughout), with the battery sized by the optimizer. Where a point sits above the dashed line, its design climbs more than its floor asks, and the floor does not bind:</p><ul>${bindText.join('')}</ul>${climbNote}<p class="meta">The optimizer's numbers throughout. Pick a point's design in the selector above to see it in full.</p>`, div => {
        const sel = ((F.designs[current] || {}).params || {}).wing_construction;
        const panel = (title, fn) => {
          const traces = [], labels = [];
          for (const [c, g] of Object.entries(groups)) {
            const color = c === sel ? t.a : t.ctx, text = constructionName(c, g.n);
            const xs = g.pts.map(q => q[0]), ys = g.pts.map(q => fn(q[1]));
            traces.push(line(xs, ys, color, { mode: 'lines+markers', marker: { size: 7, color }, name: text, hovertemplate: `${text}: %{y:.4g}<extra></extra>` }));
            labels.push({ xs, ys, text, color, bold: c === sel });
          }
          return { title, traces, labels };
        };
        const floors = Object.values(groups).flatMap(g => g.pts.map(q => q[0]));
        const top = panel('Height climbed per charge [m]', p => p.total_ascent);
        if (floors.length) {
          const lo = Math.min(...floors), hi = Math.max(...floors);
          top.traces.unshift(line([lo, hi], [lo, hi], t.ctx, { line: { color: t.ctx, width: 1.2, dash: 'dash' }, hoverinfo: 'skip', name: 'the floor' }));
          top.ann = [label(lo, lo, 'climbed = floor', t.ink2, { yanchor: 'top', yshift: -4, xshift: 4 })];
        }
        const panels = [
          panel('Minimum sink rate [m/s]', p => p.sink_rate),
          panel('Battery capacity [mAh]', p => p.battery_capacity / 3.6),
          panel('All-up mass [g]', p => 1e3 * p.mass),
          panel('Span [m]', p => p.span),
        ];
        if (Object.values(groups).some(g => g.pts.some(q => ok(q[1].total_ascent)))) panels.unshift(top);
        chart(plotDiv(div), { xtitle: 'Height climbed per charge, required (the floor) [m]', panels });
      });
    }
    if (!tr) { el.insertAdjacentHTML('beforeend', '<div class="na">The trades are not available: designs/trades.json was not found.</div>'); return; }
    const what = { '2026': 'The 2026 design: climb ≥ 1.5 m/s, span free, V-tail aspect ratio ≤ 2× the 2023 tail\'s', climb_1: 'Climb rate ≥ 1.0 m/s', climb_2: 'Climb rate ≥ 2.0 m/s', span_1m: 'Span held at 1 m', vtail_aspect_ratio_4x: 'V-tail aspect ratio ≤ 4× the 2023 tail\'s' };
    const names = Object.keys(tr);
    const ref = tr['2026'] || tr[names[0]];
    const short2 = n => (tr[n] && tr[n].label) || ({ '2026': '2026 design', climb_1: 'climb ≥ 1.0 m/s', climb_2: 'climb ≥ 2.0 m/s', span_1m: 'span = 1 m', vtail_aspect_ratio_4x: 'V-tail AR ≤ 4×' })[n] || n;
    // The bars: the trades on the reference's own wing (a band trade on another wing has its own reference, in the table)
    const wingOf = k => tr[k] && tr[k].params && tr[k].params.wing_construction;
    const sameWing = names.filter(k => !ref.params || !wingOf(k) || wingOf(k) === ref.params.wing_construction);
    const otherWing = names.filter(k => !sameWing.includes(k));
    block(el, `<h2>Trades: the 2026 design re-optimized under other requirements</h2><p>Each bar below the first is the 2026 design optimized again with one requirement or bound changed. The bars start at zero; the dotted line marks the 2026 design, and the labels give the change from it.${otherWing.length ? ` ${otherWing.map(k => esc(short2(k))).join(' and ')}: in the table only, against the point design of that wing.` : ''}</p>`, div => {
      const grid = document.createElement('div');
      grid.className = 'grid2';
      div.appendChild(grid);
      const order = [...sameWing].reverse();
      const one = (title, fn, unit, n) => {
        const box = document.createElement('div');
        grid.appendChild(box);
        const vals = order.map(k => fn(tr[k]));
        const r = fn(ref);
        const bar = { type: 'bar', orientation: 'h', x: vals, y: order.map(short2), marker: { color: order.map(k => (k === '2026' ? compareStyle('design_2026', t).color : rgba(t.ctx, 0.75))) }, text: order.map((k, i) => (k === '2026' ? `${f(vals[i], n)} ${unit}` : `${f(vals[i], n)} (${vals[i] >= r ? '+' : '−'}${f(Math.abs(100 * (vals[i] / r - 1)), 1)}%)`)), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink, size: 12 }, hovertemplate: `%{y}: %{x:.4g} ${unit}<extra></extra>` };
        const plot = plotDiv(box);
        Plotly.react(plot, [bar], base(t, {
          height: 60 + 40 * order.length, margin: { l: narrow() ? 110 : 130, r: 20, t: 12, b: 44 }, bargap: 0.35,
          xaxis: axis(t, `${title} [${unit}]`, { range: [0, (narrow() ? 1.65 : 1.4) * maxOf(vals)] }),
          yaxis: axis(t, null, { automargin: true, ticks: '', showline: false }),
          shapes: [{ type: 'line', x0: r, x1: r, y0: 0, y1: 1, yref: 'paper', line: { color: t.ctx, dash: 'dot', width: 1 } }],
        }), CONFIG);
      };
      one('Minimum sink rate', p => p.sink_rate, 'm/s', 3);
      one('Span', p => p.span, 'm', 2);
      one('Mass', p => 1e3 * p.mass, 'g', 1);
    });
    const qs = (name, unit, fn) => `<tr><th>${name}</th><td class="unit">${unit}</td>${names.map(k => `<td class="num">${(() => { try { return fn(tr[k]); } catch (e) { return '—'; } })()}</td>`).join('')}</tr>`;
    const q = (name, unit, fn, n = 2) => qs(name, unit, p => f(fn(p), n));
    const ascents = names.map(k => tr[k].total_ascent).filter(ok);
    const rows = [
      q('Minimum sink rate', 'm/s', p => p.sink_rate, 4),
      q('… change from 2026', '%', p => 100 * (p.sink_rate / ref.sink_rate - 1), 1),
      qs('… of each run (the best shown)', 'm/s', p => (p.starts && p.starts.length > 1 ? p.starts.map(v => f(v, 4)).join(' / ') : '—')),
      qs('Mean sink over 0.9–1.4 times the design speed (band trades)', 'm/s', p => (ok(p.band_reference) ? f(p.objective_sink_rate, 4) : '—')),
      qs('… of the point design of that wing', 'm/s', p => (ok(p.band_reference) ? `${f(p.band_reference, 4)} (${f(100 * (p.objective_sink_rate / p.band_reference - 1), 1)}%)` : '—')),
      q('… at airspeed', 'm/s', p => p.speed),
      q('Span', 'm', p => p.span),
      q('Mass', 'g', p => 1e3 * p.mass, 1),
      q('Wing area', 'm²', p => p.wing_area, 3),
      q('Aspect ratio', '–', p => p.wing_aspect_ratio, 1),
      q('L/D at min sink', '–', p => p.LD, 1),
      q('Climb rate, full throttle', 'm/s', p => p.climb_rate),
      ...(names.some(k => ok(tr[k].total_ascent)) ? [q('Height climbed per charge', 'm', p => p.total_ascent, 0)] : []),
      q('Battery capacity', 'mAh', p => p.battery_capacity / 3.6, 0),
      ...(names.some(k => tr[k].params) ? [
        qs('V-tail core', '', p => esc((p.params || {}).vtail_core || '—')),
        qs('V-tail skin', '', p => ((p.params || {}).vtail_skin ? esc(p.params.vtail_skin) : (p.params ? 'none' : '—'))),
        q('V-tail dihedral', 'deg', p => p.params.vtail_dihedral, 1),
      ] : []),
      q('Horizontal tail volume', '–', p => p.horizontal_tail_volume, 3),
      q('Vertical tail volume', '–', p => p.vertical_tail_volume, 4),
      q('Boom twist at full rudder', 'deg', p => p.boom_twist, 2),
      q('Static margin', '% MAC', p => 100 * p.static_margin, 1),
      q('Turn sink rate, 25° bank (the optimizer\'s turn model)', 'm/s', p => p.turn_sink_rate, 3),
      q('Converged', '', p => p.converged, 0),
    ];
    block(el, `<h2>The trades in numbers</h2>${ascents.length > 1 && Math.max(...ascents) - Math.min(...ascents) > 1 ? `<p>They do not climb the same height per charge: from ${f(Math.min(...ascents), 0)} to ${f(Math.max(...ascents), 0)} m (the row \u201cHeight climbed per charge\u201d), so a trade's change in sink rate comes with a change in climb.</p>` : ''}<p>Each trade is the best of up to three runs of the optimizer: in full from round 10's best built-up design and from this reference, and by the exact Hessian alone from this reference. The row “… of each run” gives each: where they differ by as much as a trade's change, that change is within the optimizer's scatter.</p><div class="scroll"><table class="wide"><thead><tr><th>Quantity</th><th class="unit">Unit</th>${names.map(k => `<th class="num" title="${esc((tr[k] && tr[k].what) || what[k] || k)}">${esc(short2(k))}</th>`).join('')}</tr></thead><tbody>${rows.join('')}</tbody></table></div>
      <ul class="meta">${names.map(k => `<li><b>${esc(short2(k))}</b>: ${esc((tr[k] && tr[k].what) || what[k] || k)}</li>`).join('')}</ul>`);
  };

  ///// Selection, rendering and the hash

  const select$ = document.getElementById('design') || document.createElement('select'); // A page of one design has none
  for (const n of F.order) {
    const o = document.createElement('option');
    o.value = n;
    o.textContent = long(n);
    select$.appendChild(o);
  }
  select$.onchange = () => select(select$.value);
  const size = document.getElementById('size'), ref = F.designs.design_2026;
  if (size && ref) { const k = keys(ref); size.textContent = `${f(k.span, 1)} m, ${f(1e3 * k.mass, 0)} g`; }
  const built = document.getElementById('built');
  if (built) built.textContent = `${F.order.length} designs (${unique().length} distinct) · built ${F.built || '—'}`;

  function stateKey(id) {
    const dark = matchMedia('(prefers-color-scheme: dark)').matches;
    const per = id === 'trades' ? '' : current;
    return `${per}|${dark}|${narrow()}`;
  }
  function render(id) {
    const el = document.getElementById(id);
    if (!el || !TABS[id]) return;
    el.querySelectorAll('.js-plotly-plot').forEach(p => Plotly.purge(p));
    el.innerHTML = '';
    const d = D();
    if (!d && id !== 'trades') { el.innerHTML = '<div class="na">No design data: run <code>make_explorer.py analyze</code>, then <code>build</code>.</div>'; return; }
    try { TABS[id](el, d); } catch (e) {
      console.warn(e);
      el.insertAdjacentHTML('beforeend', `<div class="na">This tab could not be drawn: ${esc(e.message)}</div>`);
    }
    rendered[id] = stateKey(id);
  }
  function shown(id) {
    shownTab = id;
    if (rendered[id] !== stateKey(id)) render(id);
  }
  function select(name, write = true) {
    if (!F.order.includes(name) || name === current) { select$.value = current; return; }
    current = name;
    select$.value = name;
    if (write && typeof writeHash === 'function') writeHash({ design: name });
    if (shownTab) shown(shownTab);
  }
  select$.value = current;
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => shownTab && shown(shownTab));
  let resizeTimer;
  addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => shownTab && shown(shownTab), 250); });
  // TABS and the helpers: for a page that adds tabs of its own (explorer/package.js)
  window.Explorer = {
    shown, select, TABS,
    kit: { F, $, esc, ok, f, sig, pct, get, minOf, maxOf, narrow, theme, rgba, na, block, table, row, card, axis, base, label, vline, hline, range, chart, plotDiv, line, mark, CONFIG, keys, robustness, partName, enlarge, worst, memberName, memberText, membersChart, series, GEOMETRIC, TASKS, speedRatios, constructionText, KIND_NAME, KIND_TEXT },
  };
})();
