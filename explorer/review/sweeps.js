// What each design choice is worth: the choice held at other values, everything else optimized again (feather/review/sweeps.py).
// For the other topics: Review.sweep(el, name) draws one of them, and Review.sensitivities(el) what a small change of the finished design does.
(function () {
  'use strict';
  const { add, kit, d, p, pk, L, R, table, num, words, more, list, upper, minus, atLink } = window.Review;
  const { ok, f, esc, theme, rgba, narrow, block, row, axis, base, label, plotDiv, minOf, maxOf, CONFIG } = kit;
  const D = R.sweeps;
  if (!D) return;
  // The objective in its own unit, and the sinks in mm/s where it is a sink; else (points) in percent of themselves
  const best = D.optimum, mm = x => 1e3 * x, O = D.objective, ob = x => O.scale * x, asSink = O.unit === 'mm/s', SINK = asSink ? 'mm/s' : '%', UNIT = asSink ? 'mm/s' : `${O.unit}; sinks: %`;
  const points = x => `${signed(x)} ${O.unit}`;
  const signed = (x, n = 1) => `${x < -0.5 * 10 ** -n ? '−' : x >= 0.5 * 10 ** -n ? '+' : ''}${f(Math.abs(x), n)}`;

  // Each choice: its axis, its values in the axis's unit, and what is held or asked. `own`: the objective itself is another one along it, so only the sinks are drawn.
  // `smooth`: the mean of the glides is over other air, so the least sink in ordinary air stands for it
  const SWEEPS = {
    span: { title: 'Span, along the wing [m]', digits: 2, say: 'held' },
    wing_area: { title: 'Wing area [dm²]', by: 100, digits: 1, say: 'held' },
    thickness: { title: 'Airfoil thickness at the root [% of chord]', by: 100, digits: 1, say: 'held' },
    sweep: { title: 'Sweep of the wing’s straight line [deg]', digits: 1, say: 'held' },
    wing_dihedral: { title: 'Dihedral of the wing [deg]', digits: 1, say: 'held', prices: true },
    spar_x_over_c: { title: 'Spar behind the leading edge [% of chord]', by: 100, digits: 1, say: 'held' },
    rib_bays: { title: 'Rib bays in each half', digits: 0, say: 'held, the riblets as far apart as now, or as near to that as whole numbers of them allow' },
    dbox_sheet: { title: 'Balsa sheet of the D-box [mm]', by: 1e3, digits: 2, say: 'held' },
    film: { title: 'Film on the wing’s top [µm]', by: 1e6, digits: 1, say: 'held' },
    vtail_dihedral: { title: 'V-tail’s panels above the horizontal [deg]', digits: 1, say: 'held', prices: true },
    tail_area: { title: 'V-tail’s area, both panels [cm²]', by: 1e4, digits: 0, say: 'held' },
    tail_volume: { title: 'Horizontal tail volume, at least', digits: 2, say: 'asked' },
    boom_length: { title: 'Boom’s length, at most [mm]', by: 1e3, digits: 0, say: 'asked; a longer tube is the same taper stretched' },
    vtail_aspect_ratio: { title: 'V-tail’s aspect ratio, at most', by: L.vtail_aspect_ratio_2023, digits: 1, say: 'asked' },
    vtail_core: { title: 'V-tail’s foam core [mm]', by: 1e3, digits: 1, say: 'held' },
    tail_weight: { title: 'Weight of the V-tail’s panels, as strong and as stiff [% of today’s]', by: 100, digits: 0, say: 'held: what a built-up tail would be worth' },
    hinge: { title: 'Ruddervators’ hinge [% of the tail’s chord]', by: 100, digits: 0, say: 'held' },
    battery_capacity: { title: 'Cell [mAh]', digits: 0, say: 'held, with the climb and the height per charge asked as they are' },
    battery_eased: { title: 'Cell [mAh], no height per charge asked', digits: 0, say: 'held, with a climb of 0.5 m/s asked and no height per charge' },
    drive: { title: 'Efficiency of motor and controller, over today’s', digits: 1, say: 'held, the current less in proportion. The cell is free here, also at 1.0, from which it counts' },
    height_per_charge: { title: 'Height climbed per charge, at least [m]', digits: 0, say: 'asked. The cell is free here, also at today’s value, from which it counts' },
    static_margin_min: { title: 'Static margin, at least [%]', by: 100, digits: 0, say: 'asked' },
    speed_margin_min: { title: 'Speed stability, at least [%]', by: 100, digits: 0, say: 'asked: the static margin along the trimmed glides' },
    roll_control_min: { title: 'Roll control V<sub>v</sub>B, at least', digits: 3, say: 'asked', prices: true },
    turn_bank_angle: { title: 'Bank of the design turn [deg]', digits: 0, say: 'held', own: true },
    turn_sideslip: { title: 'Sideslip in the turn, at most [deg]', digits: 1, say: 'asked' },
    LD_min: { title: 'Glide ratio at every speed, at least', digits: 1, say: 'asked, up to twice the speed of least sink' },
    divergence: { title: 'Speed at which the wing twists off, at least [dive speeds]', digits: 2, say: 'asked' },
    turn_weight: { title: 'The turn’s share of the objective [%]', by: 100, digits: 0, say: 'chosen', own: true },
    n_crit: { title: 'n<sub>crit</sub> of the very smooth air', digits: 0, say: 'chosen; 9 is the ordinary air alone', own: true, smooth: true },
  };
  // The limits in few words; the wing's members are named by app.js
  const SHORT = {
    roll_control: 'roll control', static_margin: 'static margin', speed_margin: 'speed stability', boom_twist: 'boom twist', boom_length: 'boom length', vtail_aspect_ratio_max: 'the tail’s aspect ratio', LD: 'glide ratio at speed', confidence: 'NeuralFoil’s confidence',
    design_confidence: 'NeuralFoil’s confidence at least sink', pod_clearance: 'the pod ending ahead of the wing', boom_clearance: 'the root’s trailing edge over the boom', mount_screw: 'the wing over the mount’s front screw', turn_deflection: 'throw in the turn', turn_sideslip: 'sideslip in the turn', rudder_pitch: 'pitch from the rudder', stall_progression: 'stall progression',
    stall_progression_turn: 'stall progression in the turn', stall_margin: 'distance to the stall', stall_margin_turn: 'distance to the stall in the turn', spiral: 'spiral', dutch_roll: 'Dutch roll', leading_edge_radius: 'nose radius', climb_rate: 'climb rate', total_ascent: 'height per charge', battery_current: 'the cell’s current',
    wing_chords_concave: 'concave chord', airfoil_top_convex: 'no hollow on top', airfoil_nose_bottom_convex: 'no hollow under the nose', airfoil_surfaces_apart: 'airfoil surfaces apart', root_joint: 'depth of the root joint', wing_divergence: 'twisting-off of the wing', wing_divergence_bad_case: 'twisting-off of a soft wing', vtail_adapter_bearing: 'the tail’s sockets', vtail_adapter_cheeks: 'the tail’s sockets', vtail_sheet_strength: 'strength of the tail’s panels',
    vtail_taper: 'the tail’s taper', vtail_root: 'room at the tail’s root', vtail_tip_ruddervator: 'the ruddervator’s width at its tip', vtail_tip_fixed: 'the fixed part’s width at the tail’s tip', vtail_horn_room: 'room for the horn on the ruddervator', servo_load: 'the servos’ push', servo_stroke: 'the servos’ stroke', linkage_play: 'play in the linkage', horn_clearance: 'the horns clear of the tail', rudder_force: 'force of full rudder', vtail_tip_push: 'a push on the tail’s tip', tail_reversal: 'reversal of the ruddervators', tail_divergence: 'divergence of the tail', tail_roll: 'the tail rolling the boom', horizontal_tail_volume: 'tail volume', trim_deflection: 'throw to trim', static_margin_dive: 'stability in a dive', short_period: 'short period',
    wing_rib_tail_depth: 'depth of the ribs’ tails', wing_caps_fit: 'room for the web at the tip', wing_web_shear_strength: 'shear in the web', wing_web_shear_buckling: 'buckling of the web', wing_dbox_shear_buckling: 'buckling of the D-box', wing_dbox_buckling_1g: 'buckling of the D-box in level flight', wing_rib_joint_bend: 'the ribs’ joints',
    wing_te_strip_buckling: 'buckling of the trailing edge', wing_rib_cap_wrinkling: 'wrinkling of the rib caps', wing_covering_taut_1g: 'a taut film', wing_cap_compressive_strength: 'strength of the spar’s caps', wing_cap_buckling_on_web: 'buckling of the spar’s caps', aft_flex_in_range: 'flex of the aft section', vtail_ruddervators_clear: 'clearance of the ruddervators',
  };
  const short = k => SHORT[k] || k.replace(/^wing_/, '').replace(/_/g, ' ');

  const rowsOf = name => D.sweeps[name] || [];
  const at = (q, name) => (SWEEPS[name].by || 1) * q.value;
  const straightOf = (q, s) => (s.smooth ? q.least_sink : q.straight);
  // The change from the optimum, of the objective (`O.unit`) and of a sink (`SINK`)
  const changes = name => {
    const s = SWEEPS[name], rows = rowsOf(name), zero = rows.find(q => q.optimum), met = rows.filter(q => q.met && !q.short);
    const sunk = (get, q) => (asSink ? mm(get(q) - get(zero)) : 100 * (get(q) / get(zero) - 1));
    return { s, rows, met, zero, sunk, cost: q => ob(q.objective - zero.objective) };
  };
  // Which limits got dearer from the optimum to the last point of a side that meets every limit: [name, gain of a tenth there]
  const dearer = (q, zero) => {
    const then = Object.fromEntries(zero.limits.map(([k, , g]) => [k, g || 0]));
    return q.limits.filter(([k, , g]) => g && ob(g) > 0.3 && g > 1.25 * (then[k] || 0)).map(([k, , g]) => [k, g - (then[k] || 0)]).sort((a, b) => b[1] - a[1]).slice(0, 2).map(([k]) => short(k));
  };
  const note = name => {
    const { s, met, rows, zero, sunk, cost: costs } = changes(name), i = met.indexOf(zero), x = q => f(at(q, name), s.digits);
    const side = (q, where) => {
      if (!q) return '';
      const cost = s.own ? `glide ${signed(sunk(r => straightOf(r, s), q))}, turn ${signed(sunk(r => r.turn, q))} ${SINK}` : points(costs(q)), more_ = dearer(q, zero);
      return `<b>${where} ${x(q)}:</b> ${cost}${more_.length ? `; limits that cost more there: ${list(more_)}` : ''}. `;
    };
    const lost = rows.filter(q => !q.met), short_ = rows.filter(q => q.short);
    return side(i > 0 ? met[0] : null, 'At') + side(i < met.length - 1 ? met[met.length - 1] : null, 'At') + (lost.length ? `No design that meets every limit was found at ${list(lost.map(x))}. ` : '') + (short_.length ? `At ${list(short_.map(x))} the optimizer stopped short: a stricter limit gave a better airplane, which meets this one too.` : '');
  };

  function sweep(el, name, o = {}) {
    if (name === 'wing_sweep') name = 'sweep';
    if (!SWEEPS[name] || rowsOf(name).length < 2) return;
    const { s, rows, met, zero, sunk, cost } = changes(name), t = theme(), n = narrow(), X = q => at(q, name);
    const box = document.createElement('div');
    box.innerHTML = `<h3 style="margin-bottom:2px">${s.title}</h3>`;
    el.appendChild(box);
    const LINES = [ // [what, its change, itself in words, color, dash, width]
      ...(s.own ? [] : [['objective', cost, q => `${f(ob(q.objective), 1)} ${O.unit}`, t.ink, 'solid', 2.6]]),
      ...[[s.smooth ? 'least sink' : 'glide', q => straightOf(q, s), 'solid'], ['turn', q => q.turn, 'dot']].map(([what, get, dash]) => [what, q => sunk(get, q), q => `${f(mm(get(q)), 1)} mm/s`, t.a, dash, 1.8])];
    const all = met.flatMap(q => LINES.map(([, get]) => get(q)));
    const lo = Math.min(-0.5, minOf(all)), hi = Math.max(1, maxOf(all)), pad = 0.1 * (hi - lo), Y = [lo - pad, hi + (rows.length > met.length ? 2.6 : 1) * pad];
    const xs = rows.map(X), x0 = minOf(xs), x1 = maxOf(xs), dx = x1 - x0;
    const traces = LINES.map(([what, get, say, color, dash, width]) => ({
      type: 'scatter', mode: 'lines+markers', x: met.map(X), y: met.map(get), line: { color, width, dash }, marker: { color, size: met.map(q => (q === zero ? 9 : 5)) },
      customdata: met.map(q => `${f(X(q), s.digits)}: ${what} ${say(q)}<br>${f(1e3 * q.mass, 1)} g, span ${f(q.span, 2)} m, area ${f(100 * q.wing_area, 1)} dm²<br>${q.limits.filter(r => r[2]).slice(0, 4).map(r => `${short(r[0])}: ${f(ob(r[2]), 1)}`).join('<br>')}`),
      hovertemplate: '%{customdata}<extra></extra>',
    }));
    const lost = rows.filter(q => !met.includes(q)), why = q => (q.short ? 'the optimizer stopped short' : `no design meets every limit<br>the nearest misses one by ${q.violation > 0.1 ? f(q.violation, 1) : q.violation.toPrecision(1)}`), shade = lost.map(q => (q.short ? t.ink3 : t.b));
    if (lost.length) traces.push({ type: 'scatter', mode: 'markers', x: lost.map(X), y: lost.map(() => hi + 1.5 * pad), marker: { symbol: 'circle-open', size: 10, color: shade, line: { width: 2, color: shade } }, customdata: lost.map(q => `${f(X(q), s.digits)}: ${why(q)}`), hovertemplate: '%{customdata}<extra></extra>' });
    // The lines' names at the end where they stand farther apart, none over another
    const ends = [met[0], met[met.length - 1]], spread = q => Math.abs(LINES[LINES.length - 1][1](q) - LINES[0][1](q)), right = spread(ends[1]) >= spread(ends[0]);
    const end = right ? ends[1] : ends[0], height = o.height || (n ? 210 : 230), gap = (Y[1] - Y[0]) * 15 / (height - 70);
    const names = LINES.map(([what, get, , color]) => ({ what, color, y: get(end) })).sort((a, b) => a.y - b.y);
    for (let k = 1; k < names.length; k++) names[k].y = Math.max(names[k].y, names[k - 1].y + gap);
    const over = Math.max(0, names[names.length - 1].y - Y[1] + gap / 2);
    names.forEach(q => { q.y -= over; });
    const room = 0.3 * dx, built = D.built[name];
    Plotly.react(plotDiv(box), traces, base(t, {
      height, margin: { l: 50, r: 8, t: 8, b: 30 },
      xaxis: axis(t, null, { range: [x0 - (right ? 0.05 * dx : room), x1 + (right ? room : 0.05 * dx)]}),
      yaxis: axis(t, null, { range: Y, zeroline: true, title: { text: `Change [${UNIT}]`, standoff: 4, font: { color: t.ink2, size: 12 } } }),
      shapes: [{ type: 'line', x0: X(zero), x1: X(zero), y0: 0, y1: 1, yref: 'paper', line: { color: t.ctx, width: 1, dash: 'dot' } }, ...(ok(built) ? [{ type: 'line', x0: built * (s.by || 1), x1: built * (s.by || 1), y0: 0, y1: 1, yref: 'paper', line: { color: t.b, width: 1, dash: 'dash' } }] : [])],
      annotations: [...names.map(q => label(X(end), q.y, q.what, q.color, { xanchor: right ? 'left' : 'right', xshift: right ? 8 : -8 })),
        ...(ok(built) ? [label(built * (s.by || 1), 1, 'built', t.b, { yref: 'paper', yanchor: 'top', xanchor: built > zero.value ? 'left' : 'right', xshift: built > zero.value ? 3 : -3 })] : [])],
    }), CONFIG);
    box.insertAdjacentHTML('beforeend', `<p class="meta" style="margin-top:2px">${upper(s.say)}. ${note(name)}</p>`);
    if (s.prices || o.prices) prices(box, name);
  }

  // What each limit costs along a sweep: the gain of easing it by a tenth, by the optimizer's multipliers
  function prices(box, name) {
    const { s, met, zero } = changes(name), t = theme(), n = narrow(), x = met.map(q => at(q, name)), colors = [t.ink, t.a, t.b, t.ink2, rgba(t.a, 0.6)], dashes = ['solid', 'solid', 'solid', 'dash', 'dash'];
    const gain = (q, k) => ob((q.limits.find(r => r[0] === k) || [0, 0, 0])[2] || 0), names = [...new Set(met.flatMap(q => q.limits.map(r => r[0])))];
    const top = names.map(k => [k, maxOf(met.map(q => gain(q, k))) - minOf(met.map(q => gain(q, k)))]).sort((a, b) => b[1] - a[1]).slice(0, n ? 4 : 5).filter(q => q[1] > 0.5).map(q => q[0]);
    if (met.length < 3 || !top.length) return;
    box.insertAdjacentHTML('beforeend', `<p style="margin:6px 0 0"><b>What easing each limit by a tenth would gain [${O.unit}]</b></p>`);
    const lines = top.map((k, i) => ({ k, xs: x, ys: met.map(q => gain(q, k)), text: short(k), color: colors[i] }));
    kit.chart(plotDiv(box), { panels: [{ traces: lines.map((q, i) => ({ type: 'scatter', mode: 'lines+markers', x, y: q.ys, line: { color: q.color, width: 1.8, dash: dashes[i] }, marker: { size: 4, color: q.color }, hovertemplate: `${q.text}: %{y:.1f} ${O.unit}<extra></extra>` })), labels: lines, y: { rangemode: 'tozero' }, shapes: [kit.vline(at(zero, name), t.ctx)] }], panelPx: n ? 150 : 160, mr: n ? 165 : 185, mt: 8, mb: 30 });
  }

  const GROUPS = [
    ['The wing', ['span', 'wing_area', 'thickness', 'wing_dihedral', 'sweep', 'spar_x_over_c', 'rib_bays', 'dbox_sheet', 'film']],
    ['The tail and the boom', ['vtail_dihedral', 'tail_area', 'boom_length', 'vtail_aspect_ratio', 'tail_volume', 'vtail_core', 'tail_weight', 'hinge']],
    ['The cell and the motor', ['battery_capacity', 'battery_eased', 'height_per_charge', 'drive']],
    ['What is asked of its flight', ['static_margin_min', 'speed_margin_min', 'roll_control_min', 'LD_min', 'turn_sideslip', 'divergence']],
    ['The objective', ['turn_weight', 'turn_bank_angle', 'n_crit']],
  ];
  // How far apart the starts of one point end: of the points with more than one that meet every limit, the median and the largest distance from the best
  const scatter = () => {
    const apart = Object.values(D.sweeps).flat().filter(q => q.met && q.others).map(q => maxOf((q.others || []).filter(r => r[1] < 5e-3).map(r => ob(r[0] - q.objective)).concat(-1))).filter(x => x >= 0).sort((a, b) => a - b);
    return apart.length < 5 ? '' : `Each point has up to three starts, and the best is shown. They end ${f(apart[Math.floor(apart.length / 2)], 1)} ${O.unit} apart in the median and ${f(apart[Math.floor(0.9 * apart.length)], 1)} or less in nine of ten, so steps of that size mean nothing.`;
  };
  const under = () => {
    const q = D.least, s = q && SWEEPS[q.sweep];
    return q && ob(best.objective - q.objective) > 0.3 ? ` The optimum is not quite the least: the best design found that keeps all its limits is ${f(ob(best.objective - q.objective), 1)} ${O.unit} under it${s ? ` (${s.title.replace(/ \[.*/, '').replace(/^./, c => c.toLowerCase())} ${f((s.by || 1) * q.value, s.digits)})` : ''}. So a gain of that size on one side of a curve can be the optimizer’s and not the choice’s.` : '';
  };
  const GRID = 'display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,330px),1fr));gap:18px 30px';
const READ = `Each point is a whole airplane, optimized again with one choice held at another value. Zero is the optimum. Black: the objective [${O.unit}], ${list(O.terms)}. Blue: the glides (solid) and the turn (dotted)${asSink ? '' : ', in percent of the optimum’s sink'}. An open circle: no design that meets every limit was found (orange), or the optimizer stopped short of one that is known to do better (gray). ${scatter()}${under()}`;

  // The sink over span and wing area, both held
  function sizeMap(el) {
    const pts = D.grid.filter(q => q.met), t = theme(), n = narrow();
    if (pts.length < 4) return;
    const u = (a => a.filter((x, k) => a.indexOf(x) === k).sort((x, y) => x - y)), xs = u(D.grid.map(q => q.value[0])), ys = u(D.grid.map(q => q.value[1]));
    const cost = q => ob(q.objective - best.objective), find = (b, S) => pts.find(q => q.value[0] === b && q.value[1] === S);
    const z = ys.map(S => xs.map(b => { const q = find(b, S); return q ? cost(q) : null; })), lost = D.grid.filter(q => !q.met);
    const ratios = [5, 7, 9, 12, 15], b0 = xs[0], b1 = xs[xs.length - 1], S0 = 100 * ys[0], S1 = 100 * ys[ys.length - 1], pad = [0.06 * (b1 - b0), 0.08 * (S1 - S0)];
    const curve = AR => { const b = Array.from({ length: 60 }, (_, k) => b0 - pad[0] + k / 59 * (b1 - b0 + 2 * pad[0])); return { b, S: b.map(x => 100 * x * x / AR) }; };
    Plotly.react(plotDiv(el), [
      ...(pts.length < 0.7 * D.grid.length || D.grid.length < 15 ? [] : [{ type: 'contour', x: xs, y: ys.map(S => 100 * S), z, colorscale: [[0, rgba(t.a, 0.34)], [1, rgba(t.a, 0.02)]], contours: { start: 2, end: 60, size: n ? 8 : 4, coloring: 'fill', showlines: true }, line: { color: rgba(t.a, 0.5), width: 1, smoothing: 0.6 }, showscale: false, hoverinfo: 'skip', connectgaps: false }]),
      ...ratios.map(AR => ({ type: 'scatter', mode: 'lines', x: curve(AR).b, y: curve(AR).S, line: { color: t.ctx, width: 1, dash: 'dot' }, hoverinfo: 'skip' })),
      { type: 'scatter', mode: 'markers+text', x: pts.map(q => q.value[0]), y: pts.map(q => 100 * q.value[1]), text: pts.map(q => signed(cost(q), 0)), textposition: 'top center', textfont: { color: t.ink, size: n ? 11 : 13 }, marker: { size: 6, color: t.ink2 }, cliponaxis: false,
        customdata: pts.map(q => `span ${f(q.value[0], 2)} m, area ${f(100 * q.value[1], 1)} dm², aspect ratio ${f(q.wing_aspect_ratio, 1)}<br>glides ${f(mm(q.straight), 0)}, turn ${f(mm(q.turn), 0)} mm/s, ${f(1e3 * q.mass, 0)} g, C<sub>L</sub> ${f(q.CL, 2)}<br>dearest: ${q.limits.filter(r => r[2]).slice(0, 3).map(r => short(r[0])).join(', ')}`), hovertemplate: '%{customdata}<extra></extra>' },
      { type: 'scatter', mode: 'markers', x: lost.map(q => q.value[0]), y: lost.map(q => 100 * q.value[1]), marker: { symbol: 'circle-open', size: 10, color: t.b, line: { width: 2, color: t.b } }, customdata: lost.map(q => `span ${f(q.value[0], 2)} m, area ${f(100 * q.value[1], 1)} dm²: no design meets every limit`), hovertemplate: '%{customdata}<extra></extra>' },
      { type: 'scatter', mode: 'markers', x: [best.span], y: [100 * best.wing_area], marker: { symbol: 'diamond', size: 12, color: t.b, line: { color: t.bg, width: 1.5 } }, hovertemplate: 'the optimum<extra></extra>' },
    ], base(t, {
      height: n ? 380 : 460, margin: { l: 52, r: 14, t: 10, b: 48 }, xaxis: axis(t, 'Span, along the wing [m]', { range: [b0 - pad[0], b1 + pad[0]], showgrid: false, zeroline: false }), yaxis: axis(t, 'Wing area [dm²]', { range: [S0 - pad[1], S1 + 1.4 * pad[1]], showgrid: false, zeroline: false }),
      annotations: [label(best.span, 100 * best.wing_area, 'optimum', t.b, { yshift: -14, xanchor: 'left', xshift: 6 }),
        ...ratios.map(AR => { const b = Math.min(b1 + 0.6 * pad[0], Math.sqrt(AR * (S1 + 0.9 * pad[1]) / 100)); return b < b0 ? null : label(b, 100 * b * b / AR, `b²/S ${AR}`, t.ink3, { xanchor: 'right', xshift: -3, yshift: 0 }); }).filter(Boolean)],
    }), CONFIG);
  }

  ///// What a small change of the finished design does, nothing optimized again

  const PARTIALS = [ // [change, what, textbook's elasticity of the least sink, how its own unit reads: [words, its size in shares]]
    ['mass', 'Mass', 0.5], ['wing_area', 'Wing area, the same shape', -0.5], ['span', 'Span, the same area', -1.5], ['wing_drag', 'Profile drag of the wing', 0.25], ['induced_drag', 'Induced drag of the wing (1 / span efficiency)', 0.75], ['tail_drag', 'Profile drag of the tail', null], ['small_parts', 'Drag area of mounts, horns, propeller and motor', null]];
  const slope = (k, key) => { const c = D.changes[k]; return (c.more[key] - c.less[key]) / (2 * c.by); };
  function sensitivities(el) {
    const B = D.base, e = (k, key) => slope(k, key) / B[key], cell = (x, n = 2) => minus(x, n), shares = D.drag.shares, pct = x => `${f(100 * x, 0)}%`;
    const unit = { mass: ['g', 1e-3 / p.mass], wing_area: ['dm²', 0.01 / p.wing_area], span: ['10 cm', 0.1 / p.span], small_parts: ['cm² of drag area', 1e-4 / D.drag.small_area] };
    const load = 1 / Math.cos(L.turn_bank_angle * Math.PI / 180), wide = B.sink_rate * load ** (1 + e('mass', 'sink_rate')); // The turn's sink on a circle so wide that only its load factor tells
    block(el, `<p>The finished airplane with one number changed, trimmed again, at its new speed of least sink in ordinary air and in the ${f(L.turn_bank_angle, 0)}° turn. The first three columns are in percent of the sink, for one percent more of the number. The textbook’s airplane has a parabolic drag polar, the same at every Reynolds number, and no limit to its lift.</p>
      ${table(['One percent more of', num('Least sink [%]'), num('Sink in the turn [%]'), num('Least sink, textbook [%]'), num('Least sink, in its own unit [mm/s]'), num('Sink in the turn [mm/s]')],
        PARTIALS.filter(q => D.changes[q[0]]).map(([k, what, book]) => row([what, cell(e(k, 'sink_rate')), cell(e(k, 'turn_sink_rate')), book === null ? '' : cell(book), unit[k] ? `${signed(mm(slope(k, 'sink_rate')) * unit[k][1])} for each ${unit[k][0]}` : '', unit[k] ? `${signed(mm(slope(k, 'turn_sink_rate')) * unit[k][1])} for each ${unit[k][0]}` : ''])).concat(
          D.changes.cg ? [row(['Center of gravity, each mm aft', '', '', '', signed(mm(slope('cg', 'sink_rate')) / 1e3, 2), signed(mm(slope('cg', 'turn_sink_rate')) / 1e3, 2)])] : []))}
      <ul class="plain"><li><b>Drag.</b> At the speed of least sink, a part’s drag moves the sink by its share of the whole drag. There, the wing’s profile drag is ${pct(shares.wing_profile)} of it, its induced drag ${pct(shares.induced)}, the tail ${pct(shares.tail)}, the small parts ${pct(shares.small_parts)}, and the pod and boom ${pct(shares.pod)}. In the textbook the induced drag is 75%: that airplane flies slower, at more lift. Feather cannot. At its lift coefficient of ${f(B.CL, 2)} the airfoils are near the end of their lift at these Reynolds numbers.</li>
      <li><b>Mass.</b> A heavier airplane flies faster, at a higher Reynolds number, which takes back part of the loss: ${cell(e('mass', 'sink_rate'))} and not 0.5.</li>
      <li><b>Mass in the turn</b> costs next to nothing. The turn’s radius grows with the mass, and a wider circle costs less: on one so wide that only the load factor tells, the turn would sink about ${f(wide, 3)} m/s, and it sinks ${f(B.turn_sink_rate, 3)}. The rest is the price of the curve, ${f(p.turn_radius, 1)} m in radius.</li></ul>`);
    const rows = pk.what_if.map(([name, , sink]) => [name, mm(sink - (kit.get(d, 'polar', 'min_sink', 'sink_rate') ?? p.sink_rate))]).filter(q => Math.abs(q[1]) > 0.05).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    block(el, '<h3>Which doubts matter the most: change of the least sink [mm/s]</h3>', div => {
      const t = theme(), n = narrow(), wrap = q => { const out = ['']; q.split(' ').forEach(w => { if ((out[out.length - 1] + w).length > (n ? 20 : 44)) out.push(''); out[out.length - 1] += `${w} `; }); return out.map(x => x.trim()).filter(Boolean).join('<br>'); };
      const most = maxOf(rows.map(q => Math.abs(q[1])));
      Plotly.react(plotDiv(div), [{ type: 'bar', orientation: 'h', x: rows.map(q => q[1]), y: rows.map((_, k) => k), marker: { color: rows.map(q => (q[1] > 0 ? t.b : t.a)) }, text: rows.map(q => signed(q[1], 1)), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink }, hoverinfo: 'skip' }], base(t, {
        height: 50 + (n ? 52 : 30) * rows.length, margin: { l: n ? 138 : 320, r: 16, t: 4, b: 40 }, bargap: 0.35, xaxis: axis(t, n ? 'Change [mm/s]' : 'Change of the least sink in ordinary air [mm/s]', { range: [Math.min(0, minOf(rows.map(q => q[1]))) - (n ? 0.3 : 0.1) * most, (n ? 1.3 : 1.12) * most], zeroline: true }),
        yaxis: axis(t, null, { tickvals: rows.map((_, k) => k), ticktext: rows.map(q => wrap(q[0].replace(/ -(\d)/, ' −$1').replace(/'/g, '’'))), autorange: 'reversed', ticks: '', showline: false, showgrid: false, zeroline: false }),
      }), CONFIG);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each doubt as far as it is judged to go: ${window.Review.tabLink('assumptions', 'Assumptions')} says why. The finished airplane, trimmed again.</p>`);
    });
  }

  ///// The optimizer's slopes against the sweeps

  function slopes(el) {
    const rows = [['roll_control_min', 'roll_control', 0.01, 'for each 0.01'], ['static_margin_min', 'static_margin', 0.01, 'for each 1% of the chord'], ['boom_length', 'boom_length', 0.01, 'for each 10 mm'], ['LD_min', 'LD', 0.1, 'for each 0.1'], ['speed_margin_min', 'speed_margin', 0.01, 'for each 1%'], ['vtail_aspect_ratio', 'vtail_aspect_ratio_max', 1 / L.vtail_aspect_ratio_2023, 'for each 1 of the aspect ratio']].map(([name, k, step, text]) => {
      const met = changes(name).met, i = met.findIndex(q => q.optimum), limit = best.limits.find(q => q[0] === k);
      if (met.length < 3 || i < 0 || !limit) return null;
      const side = (a, b) => ob(Math.sign(k.includes('max') || k === 'boom_length' ? -1 : 1) * (b.objective - a.objective) / Math.abs(b.value - a.value)) * step;
      return row([upper(short(k)), f(ob(limit[1]) * step, 2), i ? minus(side(met[i - 1], met[i]), 2) : '', i < met.length - 1 ? minus(side(met[i], met[i + 1]), 2) : '', text]);
    }).filter(Boolean);
    if (rows.length) block(el, `<h3>The optimizer’s slopes against the sweeps</h3><p>At an optimum each limit has a Lagrange multiplier: what the objective would gain if the limit were a little easier. The sweeps check them: the step from the optimum to the next point below, and to the next above.</p>${table(['Limit', num(`Multiplier [${O.unit}]`), num(`Sweep, below [${O.unit}]`), num(`Sweep, above [${O.unit}]`), 'Unit'], rows)}`);
  }

  const all = el => {
    block(el, `<p>${READ}</p>`);
    if (D.grid.filter(q => q.met).length > 3) block(el, '<h3 id="span-and-area">The wing’s size: what other spans and areas cost [' + O.unit + ']</h3>', div => {
      sizeMap(div);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each dot is an airplane with that span b and area S, all else optimized again, and the change of the objective from the optimum. Dotted: equal aspect ratios b²/S, b along the wing.</p>`);
    });
    for (const [title, names] of GROUPS) {
      const there = names.filter(k => rowsOf(k).length > 1);
      if (!there.length) continue;
      block(el, `<h2>${title}</h2><div style="${GRID}"></div>`, div => there.forEach(k => { const cell = document.createElement('div'); cell.style.minWidth = 0; div.lastElementChild.appendChild(cell); sweep(cell, k); }));
    }
    slopes(el);
  };
  Object.assign(window.Review, { sweep, sizeMap, sensitivities, sweepNote: note, sweepRows: rowsOf });
  add('design', 'after-decisions', el => {
    more(el, 'What every choice is worth', all, 'choices-worth');
    more(el, 'What a small change of the finished airplane does to its sink', sensitivities, 'sensitivities');
  });
})();
