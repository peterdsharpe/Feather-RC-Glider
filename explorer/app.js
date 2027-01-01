// The charts, tables and tabs of a design's page (make_package.py), from window.FEATHER; explorer/package.js puts them together.
// Plain JavaScript and the inlined Plotly; nothing is loaded from the network.
'use strict';
(function () {
  const F = window.FEATHER;
  const G = 9.81; // [m/s^2], as feather.hardware.g
  const SPAR_STRENGTH = 1.37e9; // [Pa] flexural strength of the spar's carbon, feather.hardware.spar_flexural_strength
  const LAUNCH = [30, 60, 100]; // [m], feather.analysis.mission.launch_heights
  const staticMarginMin = d => get(d, 'package', 'limits', 'static_margin_min') ?? 0.08; // What the design's optimization held, or feather.design.Settings's
  const CLIMB_RATE_MIN = 1.5; // [m/s], feather.design.Settings.climb_rate_min
  const TURN_SIDESLIP_MAX = 10; // [deg], feather.design.Settings.turn_sideslip_max
  const RUDDERVATOR_TRAVEL = 25; // [deg] each way, feather.hardware.ruddervator_travel
  const RHO = 1.225; // [kg/m^3], asb.Atmosphere() at sea level, as the analyses fly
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
  // On paper (explorer/review/print.js) a chart shares its page with the words round it [px]
  const PAGE = () => (document.documentElement.classList.contains('print') ? 680 : Infinity);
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
        if (!(ok(it.ys[k]) && ok(it.xs[k]) && inside(it.ys[k], yRange) && inside(it.xs[k], xRange))) continue;
        // A line that goes on past the plot's right edge has its label there, clear of the lines
        const x = it.xs[k + 1], y = it.ys[k + 1], edge = Math.max(...xRange);
        if (!(ok(x) && ok(y) && x > edge)) return { it, x: it.xs[k], y: it.ys[k] };
        const at = it.ys[k] + (y - it.ys[k]) * (edge - it.xs[k]) / (x - it.xs[k]);
        return { it, x: edge, y: Math.min(Math.max(at, Math.min(...yRange)), Math.max(...yRange)) };
      }
      return null;
    }).filter(Boolean);
    // The focus first, so that it keeps its place; then from the top down, so that labels stand in the order of their lines
    pts.sort((p, q) => (q.it.bold ? 1 : 0) - (p.it.bold ? 1 : 0) || q.y - p.y);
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
    const height = Math.min(spec.height || Math.round(mt + mb + panelPx * total + gap * (n - 1)), PAGE());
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
    const out = ['Rigid-body modes at the minimum-sink trim (AeroBuildup\'s derivatives, the mass of the air that moves along); a pair of complex roots shows as λ = Re ± Im·i. Time to half (or, in parentheses, to double): ln 2 / |Re λ|.'];
    const over = modes.filter(m => ['phugoid', 'short_period', 'dutch_roll'].includes(m.mode) && !(Math.abs(get(m, 'eigenvalue', 'imag')) > 1e-9));
    if (over.length) out.push(`${over.map(m => ({ phugoid: 'The phugoid', short_period: 'The short period', dutch_roll: 'The Dutch roll' })[m.mode]).join(' and ')} ${over.length > 1 ? 'are' : 'is'} overdamped: two real roots, of which the table shows the slower.`);
    const ph = modes.find(m => m.mode === 'phugoid');
    const im = ph && Math.abs(get(ph, 'eigenvalue', 'imag'));
    const m = get(d, 'mass', 'total') ?? get(d, 'performance', 'mass'), S = get(d, 'geometry', 'wing_area'), c = get(d, 'geometry', 'wing_mac');
    const V = get(d, 'polar', 'min_sink', 'speed') ?? get(d, 'performance', 'speed');
    if (im > 1e-9 && ok(m) && ok(S) && ok(c) && ok(V)) {
      const T = 2 * Math.PI / im, TL = Math.PI * Math.SQRT2 * V / G, mu = 2 * m / (RHO * S * c);
      out.push(`<b>The phugoid is slow:</b> its period, ${f(T, 2)} s, is ${f(T / TL, 1)} times Lanchester's π√2·V/g = ${f(TL, 2)} s at V = ${f(V, 2)} m/s. Lanchester's period holds for a heavy airplane; this one is light for its wing: its relative density μ = 2m/(ρ S c̄) is ${f(mu, 1)}, where full-size airplanes run 20–100. At so low a μ the pitch damping couples into the phugoid and lengthens it.`);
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

  // 2b. Constructions: the wings of 2026-12-27 (feather.constructions), each optimized with its own structure, mass,
  // section aerodynamics, aft flex and hands-on hours; and for the selected one, what sizes it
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
    rib_joint_bend: ['rib joint, strip off its bend', 'Rib joints: the carbon strip that joins a rib’s tail to the spar pulls off the balsa where it turns behind the spar, at the aft section’s ultimate load, with the factor of 1.5 asked of a judged strength'],
    rib_tail_shear: ['rib tail shear', 'Rib tails: shear in the balsa between the two caps, at the aft section’s ultimate load'],
    rib_cap_wrinkling: ['rib cap wrinkling', 'Rib caps: the compressed one rippling on the balsa’s edge, under the aft section’s ultimate load and the film’s pull'],
    rib_tail_sideways: ['rib tails sideways', 'Rib tails: folding sideways at the aft section’s ultimate load, the compressed top edge held by the taut film'],
    covering_taut_1g: ['top film taut, 1 g', 'Top film: its shrink pre-strain exceeds the bending strain at 1 g'],
    te_strip_strength: ['TE strip', 'Trailing-edge strip: strength between ribs under the films’ pull'],
    te_strip_tipping: ['TE strip tipping', 'Trailing-edge strip: tipping over and warping between ribs under the film’s pull, with a factor of 1.5'],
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

  // Geometry: three views, airfoils and the spar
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
        div.insertAdjacentHTML('beforeend', `<p class="meta">Between the root and the tip, each station’s airfoil is the two blended linearly in eta, the fraction of the half-span.${['A', 'H'].includes(d.params.wing_construction) ? ` Behind the spar, at ${f(100 * d.params.spar_x_over_c, 0)}% of the chord, the bottom is open: no skin and no air follows the lower line there. It only stands for the ribs’ lower edge, which is straighter (Drawings, Ribs).` : ''}</p>`);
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

  // 3D: every part (explorer/viewer.js)
  TABS.view3d = (el, d) => {
    if (!get(d.mesh, 'parts')) { el.insertAdjacentHTML('beforeend', na(d, 'mesh', 'The 3D model')); return; }
    const groupNames = { wing: 'Wing', tail: 'V-tail', fuselage: 'Pod and boom', avionics: 'Brick and battery', propulsion: 'Motor and propeller', spar: 'Spar' };
    const div = block(el, '<h2>3D model</h2>'), box = document.createElement('div');
    div.appendChild(box);
    try { new FeatherViewer(box, d.mesh, { dark: matchMedia('(prefers-color-scheme: dark)').matches, groupNames, partName }); } catch (e) {
      console.warn(e);
      box.innerHTML = '<div class="na">The 3D view needs WebGL 2, which this browser does not offer or has turned off.</div>';
    }
  };

  // Mass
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

  // Aerodynamics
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

  // Stability and control
  TABS.stability = (el, d) => {
    const t = theme();
    const p = d.performance || {}, st = d.stability, k = keys(d);
    block(el, `<h2>Static stability</h2><div class="cards">
      ${card('Static margin', pct(k.sm), '% MAC', `this page's analysis (AeroBuildup at min sink). The optimizer's: ${pct(p.static_margin)}% (its bound: at least ${pct(staticMarginMin(d), 0)}%), and ${pct(p.static_margin_dive)}% at the dive speed`)}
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
      div.insertAdjacentHTML('beforeend', table(['Method', { text: 'x<sub>np</sub> [m]', cls: 'num' }, { text: 'Static margin [%]', cls: 'num' }, { text: 'C<sub>Lα</sub> [1/rad]', cls: 'num' }, { text: 'C<sub>mα</sub> [1/rad]', cls: 'num' }, { text: 'Wing C<sub>Lα</sub>', cls: 'num' }, { text: 'Tail C<sub>Lα</sub>', cls: 'num' }, { text: 'Tail’s lift slope, in the airplane over alone', cls: 'num' }], rows) +
        `<p class="meta">Secants over ±1° at the minimum-sink trim, moments about the CG (x<sub>cg</sub> ${f(np.x_cg, 4)} m, MAC ${f(np.mac, 4)} m). The last column is not the downwash: without the wing the tail flies at another angle, where its thin section has another lift slope. The vortex lattice has no fuselage.</p>`);
    });
    block(el, '<h2>CG range</h2>', div => {
      const cg = st && st.cg_range;
      if (!cg) { div.insertAdjacentHTML('beforeend', na(d, 'stability', 'The CG range')); return; }
      const x = cg.x_cg;
      const design = [vline(cg.x_cg_design, t.b, 'solid')];
      const panels = [
        { title: 'Static margin [% MAC]', traces: [line(x, cg.static_margin.map(v => (ok(v) ? 100 * v : null)), t.a, { mode: 'lines+markers', marker: { size: 5 } })], shapes: design.concat([hline(100 * staticMarginMin(d), t.ctx), hline(0, t.ctx, 'solid')]), ann: [label(0, 100 * staticMarginMin(d), `${pct(staticMarginMin(d), 0)}% (the optimizer's minimum)`, t.ink2, { xref: 'domain', yanchor: 'bottom' }), label(cg.x_cg_design, 1, 'design CG', t.b, { yref: 'domain', yanchor: 'top' })] },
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

  // Power and climb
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
  };

  // Every number of the two climbs, from the cell to the height gained
  TABS.powerBudget = (el, d) => {
    const pw = d.power, c = pw.climb;
    const pick = cond => ({ i: c.throttle.findIndex(x => Math.abs(x - cond.throttle) < 1e-9), j: c.airspeed.findIndex(x => Math.abs(x - cond.airspeed) < 1e-9) });
    block(el, '', div => {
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

  // Structure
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
      div.insertAdjacentHTML('beforeend', `<p class="meta">The right half of the wing as a cantilever under the min-sink lift distribution (LiftingLine) times the load factor, less its own weight. Limit load factor ${f(n.n_limit, 2)} (stall at ${f(n.speed, 1)} m/s: ${f(n.n_stall, 2)}; a 3 m/s gust: ${n.n_gust >= n.n_stall ? 'as much, for it stalls the wing' : f(n.n_gust, 2)}), times 1.5 for the ultimate load.${tube ? ` Spar strength: ${f(SPAR_STRENGTH / 1e9, 2)} GPa, the flexural minimum of pultruded carbon.` : ''} Tip deflection at 1 g: ${f(1e3 * s.one_g.tip_deflection, 1)} mm.${s.one_g.sheet_buckling_load_factor != null ? ` The D-tube’s sheet buckles at ${f(s.one_g.sheet_buckling_load_factor, 2)} g where the spar runs (as a curved panel, after Bruhn C9): whole at 1 g, where it stiffens the wing, and buckled at the ultimate load, where the spar carries the bending alone.` : ''}</p>`);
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

  ///// Rendering

  function state() {
    const dark = matchMedia('(prefers-color-scheme: dark)').matches;
    return `${dark}|${narrow()}`;
  }
  function render(id) {
    const el = document.getElementById(id);
    if (!el || !TABS[id]) return;
    el.querySelectorAll('.js-plotly-plot').forEach(p => Plotly.purge(p));
    el.querySelectorAll('.viewer').forEach(p => p.viewer && p.viewer.dispose());
    el.innerHTML = '';
    try { TABS[id](el, F.designs[F.order[0]]); } catch (e) {
      console.warn(e);
      el.insertAdjacentHTML('beforeend', `<div class="na">This tab could not be drawn: ${esc(e.message)}</div>`);
    }
    rendered[id] = state();
  }
  function shown(id) {
    shownTab = id;
    if (document.querySelector('.viewer.full')) return; // Drawn anew, it would close: a phone turned on its side. It asks again as it closes
    const own = document.querySelector(`#${id} .viewer`);
    if (own && own.viewer && own.viewer.stays) return; // A flight under way (sim/page)
    if (rendered[id] !== state()) render(id);
  }
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => shownTab && shown(shownTab));
  let resizeTimer;
  addEventListener('resize', () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => shownTab && shown(shownTab), 250); });
  // TABS and the helpers: for a page that adds tabs of its own (explorer/package.js)
  window.Explorer = {
    shown, TABS,
    kit: { F, $, esc, ok, f, sig, pct, get, minOf, maxOf, narrow, theme, rgba, na, block, table, row, card, axis, base, label, vline, hline, range, chart, plotDiv, line, mark, CONFIG, keys, robustness, partName, worst, memberName, memberText, membersChart, series, GEOMETRIC, TASKS, speedRatios, constructionText, KIND_NAME, KIND_TEXT },
  };
})();
