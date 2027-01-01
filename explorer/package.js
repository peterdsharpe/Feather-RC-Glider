// The page of one design's package (make_package.py): its tabs, on the charts and tabs of explorer/app.js.
// Every number comes from the design's data; what is written here holds for any design of its construction.
'use strict';
(function () {
  const { TABS, kit } = window.Explorer;
  const { F, $, esc, ok, f, sig, pct, get, minOf, maxOf, narrow, theme, rgba, na, block, table: plainTable, row, card, axis, base, label, vline, hline, range, chart, plotDiv, line, mark, CONFIG, keys, robustness, partName, worst, memberName, memberText, series, GEOMETRIC, TASKS, constructionText, KIND_NAME, KIND_TEXT } = kit;
  const d = F.designs[F.order[0]], P = d.params, p = d.performance, pk = d.package, L = pk.limits, mix = (pk.hands_off || {}).mix;
  const K = keys(d), R = pk.repairs;
  const air = [['polar', 'ordinary air', 'a', 'solid'], ['polar_smooth', 'very smooth air', 'b', 'dash']].filter(q => d[q[0]]);
  // What a chart's dotted lines are, in its title, and on a phone, whose charts have no room for it, which line is which air above them
  const dotted = text => (narrow() ? '' : `; dotted: ${text}`);
  const whichAir = () => (narrow() ? `<p class="meta">${air.map(([, n, c, dash]) => `<b class="${c}">${dash === 'dash' ? 'dashed' : 'solid'}: ${n}</b>`).join(', ')}; dotted: the optimizer’s limits</p>` : '');
  const openBottom = ['A', 'H'].includes(P.wing_construction);
  // On a phone a table's rows stack (package.html): each cell then carries its column's name
  const table = (head, rows) => {
    const box = document.createElement('template');
    box.innerHTML = plainTable(head, rows, 'stack');
    const names = [...box.content.querySelectorAll('thead th')].map(q => q.textContent);
    box.content.querySelectorAll('tbody tr').forEach(tr => [...tr.children].forEach((q, k) => { if (k && q.textContent) q.dataset.name = names[k]; }));
    return box.innerHTML;
  };
  const num = text => ({ text, cls: 'num' });
  const words = text => ({ text, cls: 'wrap' });
  const href = path => path.split('/').map(encodeURIComponent).join('/');
  const link = (path, text) => `<a href="${href(path)}">${esc(text || path)}</a>`;
  const tabLink = (id, text) => `<a href="#tab=${id}">${text}</a>`;
  const files = folder => pk.files[folder] || [];
  const size = b => (b > 1e6 ? `${f(b / 1e6, b > 1e7 ? 0 : 1)} MB` : `${f(b / 1e3, 0)} kB`);
  const upper = q => q.replace(/^./, c => c.toUpperCase());
  const minus = (x, n) => f(x, n).replace('-', '−');
  const nowrap = q => `<span style="white-space:nowrap">${q}</span>`;
  // Stock as said in words: "0.3 x 3 mm carbon strip" of "strip 0.3 x 3 mm"
  const stock = q => String(q || '').replace(/^(strip|rod) (.*)$/, '$2 carbon $1');
  const layers = Math.max(...(get(d, 'geometry', 'cap_layer_steps', 'layers') || P.cap_layers || [1]));
  const list = q => (q.length < 2 ? q.join('') : `${q.slice(0, -1).join(', ')} and ${q[q.length - 1]}`);
  const tipToTip = 2 * d.geometry.wing[d.geometry.wing.length - 1].le[1];
  const required = L.aeroelastic_margin * p.dive_speed;
  const ae = get(d, 'structure', 'aeroelastic') || {};
  const sinkOf = key => get(d, key, 'min_sink', 'sink_rate');
  const dc = k => (k === 'rib_joint_bend' && get(pk, 'rib_joint', 'used')) || worst(d.construction)[k]; // A wing member's highest demand over capacity along the span; the ribs' joint as drawn, as on its sheet
  // The speeds the airplane was designed for, a little faster for the charts. Below the slowest, within a few percent of
  // the stall, the lift curve bends and the derivatives mean little
  const slowest = Math.min(p.speed, ...(p.envelope_speeds || [])), fastest = 1.08 * maxOf(p.envelope_speeds || [2 * p.speed]);
  const inRange = V => V >= 0.995 * slowest && V <= fastest;
  const S = d.stability_over_speed || {};
  // The least static margin in each air: [air, margin, speed]
  const leastOf = (key, within = inRange) => air.filter(([k]) => S[k] && S[k][key]).map(([k, n]) => {
    let j = -1;
    S[k][key].forEach((v, i) => { if (ok(v) && within(S[k].speed[i]) && (j < 0 || v < S[k][key][j])) j = i; });
    return j < 0 ? null : [n, S[k][key][j], S[k].speed[j]];
  }).filter(Boolean).sort((a, b) => a[1] - b[1]);
  const leastMargins = leastOf('static_margin');
  const leastMargin = leastMargins.length ? Math.min(...leastMargins.map(q => q[1])) : null;
  // What limits a pull-up (make_package.pull_up): of the parts that carry it the weakest sets the limit load, and so the speed for full up elevator
  const pull = pk.pull_up || { members: [], limit_load: L.n_limit, speed: null }, maneuvering = pull.speed;
  const uses = q => `${q.name} ${q.broken ? 'is over its strength' : q.share > 1.005 ? 'has less margin than was asked' : 'is within its limit'} (${f(100 * q.share, 0)}% of what it may carry)`;
  const weak = pull.members.filter(q => q.share > 1.005), weakness = list(weak.map(uses));
  const sinkSpeed = get(d, 'polar', 'min_sink', 'speed') ?? p.speed;
  const times = V => `${f(V / sinkSpeed, 1)} times the speed of least sink`;
  // Reynolds numbers, in words: at the wing's root and tip in the glide of least sink, and at the inner tip in the turn
  const chords = d.geometry.wing.map(q => q.chord), thousand = x => `${f(x / 1e3, 0)},000`;
  const inner = get(d, 'stall', 'turn', 'strips', 'right', 'Re');
  const Re = { root: p.reynolds * chords[0] / p.wing_mac, tip: p.reynolds * chords[chords.length - 1] / p.wing_mac, turn: inner ? inner[inner.length - 1] : null };
  const REYNOLDS = `${thousand(Re.root)} at the wing’s root and ${thousand(Re.tip)} at its tips in the glide${ok(Re.turn) ? `, ${thousand(Re.turn)} at the inner tip in the turn` : ''}`;
  const cg = `${f(1e3 * K.xcg, 1)} ± ${f(L.cg_tolerance, 0)} mm`;
  const part = title => pk.sequence.findIndex(q => title.test(q[0])) + 1; // Of the build sequence, as the Build tab numbers them
  // A step of it, by what it says; `where` [part, step] if none does
  const step = (text, where) => {
    const n = pk.sequence.findIndex(q => q[1].some(s => text.test(s)));
    const [a, b] = n < 0 ? where : [n + 1, pk.sequence[n][1].findIndex(s => text.test(s)) + 1];
    return tabLink('build', `Build, part ${a}, step ${b}`);
  };
  const sheet = title => pk.sheets.findIndex(q => title.test(q[1])) + 1;
  const servoTest = step(/from each arm/i, [1, 5]), jointTest = step(/load the trial root joint/i, [1, 14]), trialCut = step(/trial cut/i, [1, 6]), boxTest = step(/how stiff the closed D-box/i, [1, 14]);
  const buildPart = title => tabLink('build', `Build, part ${part(title)}`);
  // The fastest speed at which the optimizer checked the design, and the fastest glide computed at all, with NeuralFoil's
  // confidence there: [speed, confidence]
  const checked = maxOf(p.envelope_speeds || [2 * p.speed]);
  const lastGlide = air.map(([k]) => d[k].speed.map((V, i) => [V, d[k].confidence[i]]).filter(q => ok(q[1])).pop()).filter(Boolean).reduce((a, q) => (q[0] > a[0] ? q : a), [0, 1]);
  const turnStall = get(d, 'stall', 'turn_stall');
  // At full throttle ('fastest') or in the climb that takes the least of the charge ('cheapest'): what the battery gives [W],
  // and what becomes heat in motor, ESC and leads
  const heat = (which = 'fastest') => {
    const w = d.power, c = w && w.climb;
    if (!c) return null;
    const i = c.throttle.indexOf(w[which].throttle), j = c.airspeed.indexOf(w[which].airspeed), P_ = k => c.power[k][i][j];
    const made = P_('motor_voltage') * P_('motor_current') - P_('shaft_power');
    return { all: P_('battery_power'), heat: which === 'fastest' ? pk.full_throttle_heat ?? made : made }; // The first as the drawings have it
  };
  // The height per charge at part throttle, which asks less of the motor: [throttle in %, height in m, climbs, height of each]
  const gentle = (() => {
    const w = d.power, m = w && w.mission_cheapest;
    return m ? { throttle: 100 * w.cheapest.throttle, height: m.climbs[1] * m.heights[1], climbs: m.climbs[1], each: m.heights[1] } : null;
  })();
  const motorRun = p.total_ascent / p.climb_rate; // [s] At full throttle, for the whole charge
  // The balsa pieces for the Cricut: how many, how many narrower than Cricut's own least piece, and the thinnest sheet
  const cricut = () => {
    const q = pk.bom.filter(r => r.kind === 'cut' && r.use === 'flown' && r.material === 'balsa' && ['rib', 'riblet', 'web', 'brace'].includes(r.group) && parseFloat(r.stock) > 0.45);
    const n = rows => rows.reduce((s, r) => s + r.quantity, 0);
    return { all: n(q), small: n(q.filter(r => minOf(r.size_mm.split(' x ').map(parseFloat)) < 1e3 * L.cricut_piece_min)), thin: pk.bom.some(r => r.kind === 'cut' && r.material === 'balsa' && parseFloat(r.stock) < 0.45) };
  };
  // A block drawn when it is opened: charts need the width of the page
  function more(el, title, draw, id) {
    const box = document.createElement('details');
    box.className = 'more';
    if (id) box.id = id; // For a link to it (page.html, toPlace)
    box.innerHTML = `<summary>${title}</summary><div></div>`;
    el.appendChild(box);
    box.ontoggle = () => { if (box.open && !box.dataset.drawn) { box.dataset.drawn = 1; draw(box.lastElementChild); } };
  }
  // Horizontal bars: [{name, value, text, color, hover}]
  function bars(div, items, title, t, o = {}) {
    const n = narrow(), left = Math.min(n ? 150 : 330, 12 + (n ? 6.2 : 7.4) * Math.max(...items.map(q => q.name.length)));
    const wrapped = items.map(q => ({ ...q, name: q.name.replace(/(\d) g$/, '$1\u00a0g') })).map(q => (n && q.name.length > 23 ? q.name.replace(/^(.{8,23}) /, '$1<br>') : q.name));
    const bar = { type: 'bar', orientation: 'h', x: items.map(q => q.value), y: items.map((_, k) => k), marker: { color: items.map(q => q.color) }, text: o.clear ? undefined : items.map(q => q.text), textposition: 'outside', cliponaxis: false, textfont: { color: t.ink }, customdata: items.map(q => q.hover || q.name), hovertemplate: '%{customdata}<extra></extra>' };
    // `o.clear`: a line at that value, which the bars' texts keep to one side of
    const texts = { type: 'scatter', mode: 'text', x: items.map(q => (q.value > 0.85 * o.clear && q.value < o.clear ? o.clear : q.value)), y: items.map((_, k) => k), text: items.map(q => ` ${q.text}`), textposition: 'middle right', cliponaxis: false, textfont: { color: t.ink }, hoverinfo: 'skip' };
    Plotly.react(plotDiv(div), o.clear ? [bar, texts] : [bar], base(t, {
      height: 62 + (n ? 30 : 26) * items.length, margin: { l: left, r: 14, t: 8, b: 46 }, bargap: 0.3,
      xaxis: axis(t, title, { range: [0, (o.room || (n ? 1.5 : 1.2)) * maxOf(items.map(q => q.value))], ...(o.x || {}) }),
      yaxis: axis(t, null, { tickvals: items.map((_, k) => k), ticktext: wrapped, autorange: 'reversed', ticks: '', showline: false, showgrid: false, zeroline: false }),
      shapes: o.shapes || [], annotations: o.ann || [],
    }), CONFIG);
  }

  // What explorer/review/*.js, each on one topic of a design review, adds to the tabs here: `Review.add('steady', 'modes', el => ...)`
  // draws at that place of that tab, if the topic has data. Their own tabs are in TABS, as these are
  const added = {};
  const extra = (el, tab, place) => (added[`${tab}.${place}`] || []).forEach(draw => draw(el));
  const add = (tab, place, draw) => (added[`${tab}.${place}`] = added[`${tab}.${place}`] || []).push(draw);

  ///// The header

  // What the wing's hours leave out: [what, count, minutes each]
  const leftOut = pk.hours_left_out || [], leftOutHours = leftOut.reduce((s, q) => s + q[1] * q[2], 0) / 60;

  const allHours = p.build_hours + leftOutHours;
  const REPOSITORY = 'https://github.com/peterdsharpe/Feather-RC-Glider';
  // A folder's files as the package has them, or zipped as on the web (make_site.py)
  const cad = { assembly: 'cad/assembly.step', parts: 'cad/parts/' };
  for (const k in cad) if (files('cad').includes(`cad/${k}.zip`)) cad[k] = `cad/${k}.zip`;
  const kind = (path, what) => [what, path.endsWith('.zip') ? 'zipped' : '', pk.large[path] ? size(pk.large[path]) : ''].filter(Boolean).join(', ');
  $('#foot').innerHTML = `By <a href="https://peterdsharpe.github.io">Peter Sharpe</a> · <a href="${REPOSITORY}">Code on GitHub</a>, at ${esc(pk.commit)} · Design: <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, code: MIT`;

  ///// Summary

  // Seen from above, nose up, in the page's colors
  function topView() {
    const g = d.geometry, s = 520 / tipToTip;
    const X = y => (300 + s * y).toFixed(1), Y = x => (s * (x - x0) + 34).toFixed(1);
    const body = g.body || [];
    const x0 = Math.min(0, ...body.map(b => b.xyz[0])), x1 = Math.max(...g.vtail.map(q => q.te[0]));
    const surface = secs => [1, -1].map(m => `<polygon points="${[...secs.map(q => `${X(m * q.le[1])},${Y(q.le[0])}`), ...[...secs].reverse().map(q => `${X(m * q.te[1])},${Y(q.te[0])}`)].join(' ')}" fill="var(--a)" fill-opacity="0.16" stroke="var(--a)" stroke-width="1.4"/>`).join('');
    const pod = body.length ? `<polygon points="${[...body.map(b => `${X(b.width / 2)},${Y(b.xyz[0])}`), ...[...body].reverse().map(b => `${X(-b.width / 2)},${Y(b.xyz[0])}`)].join(' ')}" fill="var(--context)"/>` : '';
    const cg = d.mass.cg[0], h = s * (x1 - x0) + 44;
    const tip = g.wing[g.wing.length - 1];
    return `<svg viewBox="0 0 600 ${h.toFixed(0)}" style="max-width:640px" role="img" aria-label="The airplane from above: ${f(1e3 * tipToTip, 0)} mm from tip to tip">
      ${surface(g.wing)}${pod}${surface(g.vtail)}
      <line x1="${X(-tipToTip / 2)}" x2="${X(tipToTip / 2)}" y1="22" y2="22" stroke="var(--ink3)"/><text x="${X(-tipToTip / 4)}" y="16" text-anchor="middle">${f(1e3 * tipToTip, 0)} mm from tip to tip</text>
      <circle cx="300" cy="${Y(cg)}" r="4.5" fill="var(--b)"/><text x="310" y="${(+Y(cg) + 4).toFixed(1)}" style="fill:var(--b)">CG</text>
      <text x="${X(tip.le[1])}" y="${(+Y(tip.te[0]) + 18).toFixed(1)}" text-anchor="end">tip chord ${f(1e3 * tip.chord, 0)}</text>
      <text x="${(+X(0) + 10)}" y="${(+Y(maxOf(g.wing.filter(q => s * q.le[1] < 130).map(q => q.te[0]))) + 18).toFixed(1)}">root chord ${f(1e3 * g.wing[0].chord, 0)}</text>
      <text x="${(+X(g.vtail[g.vtail.length - 1].le[1]) + 10)}" y="${(+Y((x1 + g.vtail[0].le[0]) / 2)).toFixed(1)}">V-tail</text>
      <line x1="${X(-tipToTip / 2)}" x2="${X(-tipToTip / 2)}" y1="${Y(x0)}" y2="${Y(x1)}" stroke="var(--ink3)"/><text x="${(+X(-tipToTip / 2) + 8).toFixed(1)}" y="${(+Y(x1) - 8).toFixed(1)}">${f(1e3 * (x1 - x0), 0)} mm long</text></svg>`;
  }
  const LIMIT = {
    leading_edge_radius: `the sharpest nose that can be built (${f(1e3 * L.leading_edge_radius_min, 1)} mm radius, an estimate)`, roll_control: 'enough roll from the rudders alone', stall_progression: 'a stall that does not begin at the tips, straight ahead',
    stall_progression_turn: 'a stall that does not begin at the tips, in the turn', stall_margin: 'distance to the stall at the slowest speed', stall_margin_turn: 'distance to the stall in the turn', static_margin: `static margin at the speeds the optimizer checked (at least ${pct(L.static_margin_min, 0)}%${ok(leastMargin) && leastMargin < L.static_margin_min - 5e-4 ? `; ${pct(leastMargin)}% between them` : ''})`,
    static_margin_dive: 'stability at the dive speed', boom_length: 'the boom’s length (that of the tube chosen)', vtail_taper: 'the V-tail no wider at its tips than at its root (the model does not see how the chord is spread along a panel, so it cannot price a wide tip)', design_confidence: `NeuralFoil’s confidence at least sink (at least ${L.design_confidence_min})`, confidence: `NeuralFoil’s confidence at the other speeds (at least ${L.confidence_min})`,
    turn_sideslip: `sideslip in the turn (at most ${f(L.turn_sideslip_max, 0)}°)`, turn_deflection: 'ruddervator throw in the turn', wing_divergence: 'the wing’s torsional divergence', boom_twist: `the boom’s twist under full rudder (at most ${f(L.boom_twist_max, 0)}°)`, LD: `glide ratio of at least ${f(L.LD_min, 0)}`,
    climb_rate: `climb of at least ${f(L.climb_rate_min, 1)} m/s`, total_ascent: `at least ${f(L.total_ascent_min, 0)} m per charge at full throttle`, trim_deflection: 'ruddervator throw to trim', speed_margin: 'speed stability (more up-elevator the slower it flies)', rudder_pitch: 'how much a rudder input moves the nose up or down', climb_spiral: 'a bank that must not steepen fast in the full-power climb', root_joint: 'the plate and glue that join the wing’s halves', wing_rib_tail_depth: 'the thinnest rib tail that can be cut (an estimate)', wing_te_strip_buckling: 'the trailing-edge strip’s buckling',
    wing_rib_cap_wrinkling: 'wrinkling of the rib caps under the film’s pull', airfoil_top_convex: 'an airfoil top without a hollow', wing_chords_concave: 'a chord that never grows outward and is concave along the span',
    airfoil_surfaces_apart: 'an airfoil whose surfaces do not cross', tail_reversal: 'reversal of the ruddervators', tail_divergence: 'divergence of the tail’s panels', tail_roll: 'the tail rolling the boom over', vtail_adapter_bearing: 'the tail adapter’s sockets', battery_current: 'the battery’s current', climb_current: 'the ESC’s current', pod_clearance: 'the pod ending ahead of the wing',
    wing_dbox_shear_buckling: 'shear buckling of the D-box', wing_caps_fit: 'room for the web between the spar caps', wing_cap_buckling_on_web: 'buckling of the spar caps', wing_cap_compressive_strength: 'strength of the spar caps', vtail_sheet_strength: 'strength of the tail’s panels', aft_flex_in_range: 'flex of the wing’s aft section', wing_chords: 'the chords’ bounds',
    spiral: `a bank left alone ${L.spiral_time_to_double_min < 0 ? 'halving within' : 'doubling no faster than in'} ${f(Math.abs(L.spiral_time_to_double_min), 0)} s`, dutch_roll: `the Dutch roll’s damping (a ratio of at least ${L.dutch_roll_damping_min})`,
    dutch_roll_decay: `how fast the Dutch roll dies out${L.dutch_roll_decay_min ? ` (halving within ${f(Math.LN2 / L.dutch_roll_decay_min, 1)} s)` : ''}`, short_period: 'the damping of the fast motion in pitch', horizontal_tail_volume: 'the least size of the tail in pitch',
    vtail_aspect_ratio_max: `the most slender V-tail allowed (an aspect ratio of ${f(L.vtail_aspect_ratio_max * L.vtail_aspect_ratio_2023, 0)})`, vtail_aspect_ratio_min: 'the least slender V-tail allowed',
    vtail_adapter_cheeks: 'the walls of the tail adapter’s sockets', vtail_root: 'room at the V-tail’s root for the adapter’s tabs', vtail_ruddervators_clear: 'the ruddervators clear of each other at full throw',
    wing_rib_joint_bend: 'the joint of the ribs’ tails and the spar', cap_ends_in_order: 'the spar’s layers ending in order', spar_strength: 'the spar’s strength', wing_strength: 'the strength of the wing’s skin',
    spar_fit: 'room for the spar in the airfoil', spar_stepped_down: 'a spar that only gets thinner outward', airfoil_TE_thickness: 'the thinnest trailing edge that can be built', airfoil_LE_radius: 'the sharpest nose that can be built',
    airfoil_thickness: 'the airfoil’s least thickness', airfoil_thickness_spread: 'the airfoil’s least thickness along the chord', airfoil_no_bulge: 'an airfoil without a bulge behind its thickest point',
  };
  // The requirements that hold the optimum back, by what the optimizer's objective [m/s of sink] gains if each is eased by a tenth of itself: its
  // multipliers, which are per unit of its own measure, times that tenth. Those with no size to take a tenth of (a sign, an order) have null.
  const TENTH = {
    LD: L.LD_min, roll_control: L.roll_control_min, turn_sideslip: L.turn_sideslip_max, static_margin: L.static_margin_min, speed_margin: L.speed_margin_min, boom_twist: L.boom_twist_max, boom_length: p.boom_length,
    confidence: L.confidence_min, design_confidence: L.design_confidence_min, leading_edge_radius: 1, trim_deflection: L.trim_deflection_max, climb_rate: L.climb_rate_min,
    stall_progression: L.stall_progression_min, short_period: L.short_period_damping_min, dutch_roll: L.dutch_roll_damping_min,
    dutch_roll_decay: L.dutch_roll_decay_min || null, turn_deflection: L.turn_deflection_max, vtail_aspect_ratio_max: L.vtail_aspect_ratio_max, root_joint: pk.joint && pk.joint.height,
  };
  const active = Object.entries(p).filter(([k]) => k.startsWith('multiplier_')).map(([k, v]) => {
    const name = k.slice(11), sum = [v].flat(2).reduce((a, x) => a + (ok(x) ? Math.abs(x) : 0), 0);
    return [name, name.startsWith('wing_') && !name.startsWith('wing_chords') ? 0.1 * sum : ok(TENTH[name]) ? 0.1 * TENTH[name] * sum : null, sum]; // (The wing's members: shares of their strength)
  }).filter(([, gain, sum]) => (gain === null ? sum > 1e-3 : gain > 1e-4)).sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0));
  const whatIf = start => pk.what_if.filter(q => q[0].startsWith(start));
  // What the servos' test covers (feather.cad.tail.servo_test_load), and what full throw at the dive speed would take
  const SERVO = (s => s && `1.5 times what the air and the rod’s friction ask at full throw at ${f(s.fast_speed, 1)} m/s, or in a dive at ${f(s.dive_speed, 1)} with no more throw than a glide’s trim takes (${f(s.most, 0)}°). Full throw in that dive would take about ${f(10 * Math.ceil(150 * (s.dive_full + s.friction) / 9.81), 0)} g`)(pk.linkage);
  const tooWeak = (margin, asked) => (margin < 1 ? ': <span class="bad">too weak</span>' : margin < 0.995 * asked ? `: <span class="bad">less than the ${f(asked, 2)} times asked</span>` : '');
  // The wing's twisting off [m/s] if a number under it is wrong, against the speed required
  const falls = V => `${f(V, 1)} m/s${V < p.dive_speed ? `, <span class="bad">under the dive speed itself</span>` : V < required ? `, short of the ${f(required, 1)} required` : ''}`;
  const dboxShare = dc('dbox_shear_buckling'), dboxBends = dc('dbox_buckling_1g'), softShare = get(pk, 'soft_balsa', 'share') || 0.75;
  const DBOX = ok(dboxShare) ? `At ${f(p.dive_speed, 1)} m/s its balsa sheet carries ${f(100 * dboxShare, 0)}% of the twisting load at which it buckles, with no factor of safety. With balsa ${f(100 * (1 - softShare), 0)}% softer that is about ${f(100 * dboxShare / softShare, 0)}%.${ok(dboxBends) ? ` In a pull-up it buckles at about ${f(1 / dboxBends, 1)} g. The spar still carries the wing then, but the nose is softer in twist, and whether the wing would twist off is not known.` : ''}` : '';
  // What no row of the Assumptions' table has
  const unsure = () => {
    const s = pk.linkage, cut = cricut();
    return [
      s ? `<b>The servos’ push.</b> Nobody publishes it. Each must lift ${f(s.test, 0)} g over ${f(s.needed_stroke, 1)} mm: ${SERVO}.` : '',
      cut.small ? `<b>Cutting the ribs.</b> ${f(cut.small, 0)} of the ${f(cut.all, 0)} pieces are narrower than the 0.75 in that Cricut advises for its knife.` : '',
      '<b>Flutter of the V-tail,</b> on its tape hinges: not computed.',
      get(d, 'review', 'evidence', 'panel') ? `<b>The V-tail’s section.</b> The aerodynamics take its panels as ${f(100 * d.review.evidence.panel.model, 0)}% thick. They are ${d.review.evidence.panel.thickness.map(x => f(100 * x, 0)).join(' to ')}%, and may stall at least sink: ${atLink('assumptions', 'tail-panel', 'what that does')}.` : '',
      `<b>Landings:</b> only the wing’s mount is sized for them, on judged loads.`,
      weakness ? `<b>The limit load.</b> The wing was meant for ${f(L.n_limit, 1)} g with a factor of 1.5, but ${weakness}. What that leaves is ${f(pull.limit_load, 1)} g.` : '',
      pk.handling ? `<b>Hands:</b> ${f(pk.handling.tip, 0)} g on a wing tip breaks the outer spar${pk.handling.tip <= 1e3 * K.mass ? `, and the airplane weighs ${f(1e3 * K.mass, 0)} g` : ''}. ${tabLink('repairs', 'Repairs')} has the loads of the other parts.` : '',
      heat() ? `<b>The motor’s temperature.</b> Full throttle makes ${f(heat().heat, 1)} W of heat inside the pod; how hot that gets is not computed.` : '',
      DBOX ? `<b>The D-box,</b> the closed nose of the wing. ${DBOX}` : '',
      openBottom ? '<b>The open bottom.</b> Its drag is an estimate. What it does to the lift, the pitching moment, and the stall is not in the airfoil model, which sees no step.' : '',
      pk.hands_off ? '<b>Damp and heat:</b> not computed.' : '<b>Gusts,</b> damp, and heat: not computed.',
    ].filter(Boolean);
  };
  // The film's limits (make_package.film_limits) in words, and the first that more tension reaches
  const FILM = {
    rib_cap_wrinkling: 'the rib caps have less than a factor of 1.5 before they wrinkle in the fastest dive', rib_cap_wrinkling_limit: 'the rib caps wrinkle in the fastest dive', te_strip_tipping: 'the trailing-edge strip has less than a factor of 1.5 before it tips over and warps between ribs',
    te_strip_buckling: 'the trailing-edge strip buckles in the wing’s own bending', te_strip_strength: 'the trailing-edge strip breaks between ribs',
  };
  const tightest = get(pk, 'film_limits') ? pk.film_limits.limits.filter(q => FILM[q[0]] && q[1]).sort((a, b) => a[1] - b[1])[0] : null;
  // The tests that settle the most, the first first: [what, how]
  const testFirst = () => [
    pk.linkage ? ['The servos', `each lifts ${f(pk.linkage.test, 0)} g over ${f(pk.linkage.needed_stroke, 1)} mm (${servoTest})`] : null,
    cricut().small ? ['A trial cut', `rib 1, riblets, and a piece of the web, on the Cricut (${trialCut})`] : null,
    pk.joint ? ['A trial root joint', `loaded until it breaks (${jointTest})`] : null,
    tightest ? ['The film', `shrunk on a small frame, to measure its pull (${tabLink('assumptions', 'Assumptions')})`] : null,
    pk.soft_balsa ? ['The closed D-box', `its stiffness in twist, which sets how fast it may dive (${boxTest})`] : null,
    ['The first glides', `in calm air: they should sink about ${f(sinkOf('polar'), 2)} m/s${part(/first flight/i) ? ` (${buildPart(/first flight/i)})` : ''}`],
    heat() ? ['The motor', `from the hand at ${f(100 * (get(pk, 'hands_off', 'first', 'throttle') ?? 0.5), 0)}% throttle, then 20 s at ${f(gentle.throttle, 0)}%; feel how warm it is (${buildPart(/first flight/i)})`] : null,
  ].filter(Boolean);
  // The limit load, and which part sets it
  const limitLoad = `${f(pull.limit_load, 1)} g${weakness ? `, all that the weakest part leaves of the ${f(L.n_limit, 1)} g meant: ${weakness}` : pull.members.length ? ` that it is sized for. The parts nearest their limits at 1.5 times that: ${list(pull.members.slice(0, 2).map(q => `${q.name} (${f(100 * q.share, 0)}%)`))}` : ''}`;
  const flyingLimits = () => [
    ['First flights', `at most ${f(checked, 1)} m/s, the fastest glide that was optimized`],
    ['Never faster than', `${f(get(pk, 'never', 'speed') ?? p.dive_speed, 1)} m/s${get(pk, 'never', 'speed') < p.dive_speed ? `, until the D-box has shown its stiffness (${boxTest}). Nothing on board measures speed: no dives` : ''}`],
    ok(maneuvering) ? ['Full up elevator', `${ok(get(pk, 'never', 'gentle')) ? `only below ${f(pk.never.gentle, 1)} m/s, where the nose’s sheet starts to buckle; never above ${f(maneuvering, 1)}, where it can break the wing` : `only below ${f(maneuvering, 1)} m/s: faster, it can overload the wing`} (${tabLink('strength', 'Structure')})`] : null,
    ok(K.stall) ? ['Stall', `at ${f(K.stall, 1)} m/s${turnStall ? `, and at ${f(turnStall.speed, 1)} in a ${f(L.turn_bank_angle, 0)}° turn, the ${turnStall.half} wing first` : ''}. ${get(pk, 'low_lift', 'stall') > K.stall ? `It may come as early as ${f(pk.low_lift.stall, 1)} (${tabLink('assumptions', 'Assumptions')})` : 'The real one may come at a little more speed'}`] : null,
    ['Balance', `${cg} behind the wing root’s leading edge`],
    pk.hands_off ? ['Climb', `at 60% throttle. At full power it does not fly itself: with the stick let go, it soon goes over, or past its top speed${pk.hands_off.climb60.wind_4[0] < pk.hands_off.climb60.wind_4[1] / 2 ? '. In a wind of 4 m/s it needs you at 60% too' : ''}`] : null,
    pk.hands_off ? ['In wind', `trim for ${f(pk.hands_off.fast.speed, 0)} m/s: at least sink, gusts stall it (${tabLink('steady', 'Stability')})`] : slowMotions() ? ['Hands on the sticks', slowMotions()] : null,
    pk.handling && pk.handling.tip <= 1e3 * K.mass ? ['On the ground', `never rest it on a wing tip: its own weight there breaks the outer spar (${tabLink('repairs', 'Repairs')})`] : null,
  ].filter(Boolean);
  // The slow motions that grow by themselves at the speeds it was designed for (make_package.slow_modes), in one line for the pilot
  const slowMotions = () => {
    const SEE = { spiral: 'a bank can steepen', phugoid: 'a slow swoop can build up', divergence: 'the nose can leave its trim' };
    const found = [...new Set(air.flatMap(([k]) => (get(pk, 'slow_modes', 'air', k, 'grows') || []).filter(q => !q.below).map(q => q.mode)))];
    return found.length ? `at some speeds ${list(found.map(q => SEE[q]))} (${tabLink('steady', 'Stability')})` : '';
  };
  // This wing against the others of its round (make_package.py --others)
  const otherWings = () => {
    const rows = get(pk, 'others', 'designs') || [];
    if (rows.length < 2) return '';
    const [own, ...others] = rows, best = others.reduce((a, q) => (q.sink_rate < a.sink_rate ? q : a));
    const lightest = others.every(q => q.mass > own.mass && q.build_hours > own.build_hours);
    return `<h2>What other wing constructions would give</h2><p>This compares the constructions, not this airplane: its own numbers are above. ${lightest ? 'This construction is the lightest and takes the fewest hours. ' : ''}${best.sink_rate < own.sink_rate ? `Against the best of the others it gives up ${f(1e3 * (own.sink_rate - best.sink_rate), 1)} mm/s of least sink.` : 'None of the others sinks slower.'}${pk.others.note ? ` ${esc(pk.others.note)}` : ''}</p>` +
      table(['Wing', num('Least sink [m/s]'), num(`Sink in the ${f(L.turn_bank_angle, 0)}° turn [m/s]`), num('All-up mass [g]'), num('Hours for the wing, without its trials and joints')], rows.map(q => row([`${KIND_NAME[q.construction]}, ${KIND_TEXT[q.construction]}${q === own ? ' (this construction)' : ''}`, f(q.sink_rate, 3), f(q.turn_sink_rate, 3), f(1e3 * q.mass, 1), f(q.build_hours, 1)])));
  };
  // The sizes on offer (make_package.py --sizes)
  const sizes = () => {
    const rows = pk.sizes || [];
    if (rows.length < 2) return '';
    const small = rows[0], big = rows[rows.length - 1], mm = 1e3 * (small.sink_rate - big.sink_rate), turn = 1e3 * (small.turn_sink_rate - big.turn_sink_rate);
    const differs = (x, more, less, unit, n = 0) => [Math.abs(x) < 0.5 / 10 ** n ? '' : `${f(Math.abs(x), n)} ${unit} ${x > 0 ? more : less}`, x];
    const parts = [ // What the smaller does against the larger: its text, and whether that is a gain
      [differs(mm, 'more sink in a straight glide', 'less sink in a straight glide', 'mm/s', 1), mm < 0],
      [differs(turn, 'more sink in the turn', 'less sink in the turn', 'mm/s', 1), turn < 0],
      [differs(1e3 * (small.mass - big.mass), 'heavier', 'lighter', 'g', 1), small.mass < big.mass],
      [differs(small.total_ascent - big.total_ascent, 'more height per charge', 'less height per charge', 'm'), small.total_ascent > big.total_ascent],
      [differs(small.build_hours - big.build_hours, 'more work on the wing', 'less work on the wing', 'h', 1), small.build_hours < big.build_hours],
    ].filter(q => q[0][0]);
    const say = gain => list(parts.filter(q => q[1] === gain).map(q => q[0][0]));
    return `<h2>The sizes on offer</h2><p>Against the ${f(big.tip_to_tip, 2)} m wing, the ${f(small.tip_to_tip, 2)} m one ${say(true) ? `gains: ${say(true)}` : 'gains nothing'}. ${say(false) ? `It gives up: ${say(false)}` : 'It gives up nothing'}.</p>` +
      table(['Size', num('Least sink, ordinary air [m/s]'), num(`Sink in the ${f(L.turn_bank_angle, 0)}° turn [m/s]`), num('All-up mass [g]'), num('Climb per charge, full throttle [m]'), num('Hours for the wing, without its trials and joints')], rows.map(q => row([`${q.own ? '<b>' : ''}${f(q.tip_to_tip, 2)} m from tip to tip (${f(q.span, 2)} along the wing)${q.own ? ' (this one)</b>' : ''}`, f(q.sink_rate, 3), f(q.turn_sink_rate, 3), f(1e3 * q.mass, 1), f(q.total_ascent, 0), f(q.build_hours, 1)]))) +
      '<p class="meta">Each size’s least sink is from the glides computed again from its finished design, as at the top of its own page. The rest are the optimizer’s.</p>';
  };
  // One fact a line: what it is, and the fact
  const facts = rows => `<table class="facts"><tbody>${rows.filter(Boolean).map(([k, v]) => `<tr><th>${k}</th><td>${v}</td></tr>`).join('')}</tbody></table>`;
  TABS.summary = el => {
    const ms = get(d, 'polar', 'min_sink') || {}, bg = get(d, 'polar', 'best_glide') || {}, flight = K.flight;
    block(el, `<div class="cards">
      ${card('Least sink', f(ms.sink_rate ?? p.sink_rate, 2), 'm/s', `at ${f(ms.speed ?? p.speed, 1)} m/s`)}
      ${card(`Sink in a ${f(L.turn_bank_angle, 0)}° turn`, f(p.turn_sink_rate, 2), 'm/s', `${f(p.turn_radius, 1)} m radius`)}
      ${card('Best glide', f(bg.LD ?? p.LD, 0), ': 1', ok(bg.speed) ? `at ${f(bg.speed, 1)} m/s` : '')}
      ${card('All-up mass', f(1e3 * K.mass, 0), 'g', 'ready to fly')}
      ${card('Span', f(tipToTip, 2), 'm', 'tip to tip')}
      ${card('Climb per charge', f(gentle ? gentle.height : p.total_ascent, 0), 'm', flight ? `${f(flight[1], 0)} min in still air` : '')}
    </div>`);
    const picture = pk.picture ? `<img class="hero" src="${pk.picture.src}" width="${pk.picture.width}" height="${pk.picture.height}" alt="The airplane, drawn from its CAD">` : topView();
    block(el, `<div class="two"><div class="top">${picture}</div><div>${facts([
      ['Wing', P.wing_construction === 'A' ? 'balsa ribs, cut on a vinyl cutter, on a carbon and balsa spar; film on the top only' : KIND_TEXT[P.wing_construction]],
      ['Tail', 'a V-tail on a carbon boom; its two ruddervators do all the steering'],
      ['Motor', `EX1103${P.folding_propeller ? ', with a folding propeller' : ''}`],
      ['Battery', `one ${f(p.battery_capacity / 3.6, 0)} mAh LiPo cell`],
      ['Radio', 'Crossover-RX MXL-RX62E: receiver, 5 A speed controller, and two linear servos in one'],
      ['Work', `about ${f(allHours, 0)} hours for the wing`],
    ])}<p>${tabLink('shape', 'See it in 3D')} · ${pk.simulator ? `${tabLink('fly', 'Fly it')} · ` : ''}${tabLink('build', 'Build it')} · ${tabLink('drawings', 'Drawings and files')}</p></div></div>`);
    if (sizes()) block(el, sizes());
    // The airplane on one page: the first of the drawings
    const [file, title] = pk.sheets[0];
    block(el, `<div class="two onepage"><div><h2>On one page</h2><a href="${href(file)}"><img src="${href(file)}" alt="${esc(title)}: front, top and side views with their dimensions, the wing’s airfoil, and the main numbers"></a><p class="meta">The first of ${tabLink('drawings', 'the drawings')}. Click it to read it at full size.</p></div>
      <div><h2>Flying limits</h2>${facts(flyingLimits())}<h2>Test these first</h2>${facts(testFirst())}<p>${tabLink('assumptions', 'What else could be wrong')}</p></div></div>`);
    if (otherWings()) block(el, otherWings());
  };
  // The limits that the optimizer pushed against
  const whatHoldsIt = el => {
    const limit = k => LIMIT[k] || `the wing’s ${memberName(k.replace(/^wing_|_at_cap_ends$/g, ''))}`, sized = active.filter(q => q[1] !== null), plain = active.filter(q => q[1] === null);
    block(el, `<p>What easing each limit by a tenth would gain, in the mean of the sink in still air and in the turn, all else optimized again. By the optimizer’s slopes, so roughly.</p>${table(['Limit', num('Gain [mm/s]')], sized.slice(0, 8).map(([k, g]) => row([upper(limit(k)), f(1e3 * g, 1)])))}${plain.length ? `<p>It also pushed against ${list(plain.map(([k]) => limit(k)))}, of which no tenth can be taken.</p>` : ''}`);
  };
  // Every file, for the Drawings tab. A folder opens as a list only from a disk; on the web its files are in the tab that is about them, or here
  const allFiles = el => {
    const local = location.protocol === 'file:', about = { cut: 'build', print: 'build', templates: 'build', jig: 'build', hotwire: 'build', 'feather-sim': 'fly' };
    const where = k => (!pk.files[k] || local ? link(k + (pk.files[k] ? '/' : ''), k) : about[k] ? tabLink(about[k], k) : k);
    const listed = k => (local || !pk.files[k] || about[k] || k === 'drawings' ? '' : `<br>${files(k).map(q => link(q, `${q.slice(k.length + 1)}${pk.large[q] ? ` (${size(pk.large[q])})` : ''}`)).join(' · ')}`);
    block(el, `<h2>All files</h2>${pk.zip ? `<p><a href="${REPOSITORY}/releases/latest/download/${pk.zip}">All of it as one zip</a>, about ${size(Object.values(pk.bytes).reduce((a, n) => a + n, 0))} unzipped, with this page.</p>` : ''}${table(['Where', 'What', num('Files'), num('Size')], Object.entries(pk.folders).filter(([k]) => k !== 'index.html').map(([k, v]) => row([where(k), words(esc(v) + listed(k)), pk.files[k] ? String(pk.files[k].length) : '1', pk.bytes[k] ? size(pk.bytes[k]) : ''])))}`);
  };

  ///// 3D and three-view

  TABS.shape = el => {
    TABS.view3d(el, d);
    $('h2', el).textContent = 'The CAD’s parts, assembled';
    el.lastElementChild.insertAdjacentHTML('beforeend', `<p class="meta">Every flown part of the CAD, as fine triangles. The exact shapes: ${link(cad.assembly, `the airplane (${kind(cad.assembly, 'STEP')})`)} and ${link(cad.parts, `each part (${kind(cad.parts, 'STEP')})`)}. Untick the film and the D-box to see the frame, or cut the airplane open with a section. The ribs are shown as they fly, without the small tabs that stand in the jig: the CAD files still have those.</p>`);
    TABS.geometry(el, d);
    if (layers <= 1) el.lastElementChild.remove(); // The spar's layers, drawn along the span: nothing to see with one
  };

  ///// Performance

  // The optimizer's own trimmed points: its design point, its other speeds, and those in smoother air, whose speeds follow
  // from their sink rates and path angles
  function optimizerPoints(key) {
    if (key === 'polar') {
      const V = [p.speed, ...(p.envelope_speeds || []), ...(p.polar_speeds || [])], s = [p.sink_rate, ...(p.envelope_sink_rates || []), ...(p.polar_sink_rates || [])];
      return { V, s };
    }
    const s = p.robust_sinks || [], g = p.robust_gammas || [];
    return { V: s.map((x, k) => x / Math.sin(-g[k] * Math.PI / 180)), s };
  }
  // Banks of turn.csv whose trim is past the ruddervators' travel
  const tooSteep = () => {
    const c = get(d, 'circling', 'midday'), banks = c.bank_angle.filter((b, i) => ok(c.elevator[i]) && Math.abs(c.elevator[i]) + Math.abs(c.rudder[i]) > L.ruddervator_travel);
    return banks.length ? ` From ${f(Math.min(...banks), 0)}° of bank a turn asks for more than the ruddervators’ ${f(L.ruddervator_travel, 0)}°, so the airplane cannot fly it.` : '';
  };
  // The same bank in turn.csv, which flies its own speed of least sink with no limit on the sideslip
  const turnNote = () => {
    const c = get(d, 'circling', 'midday'), i = c ? c.bank_angle.indexOf(L.turn_bank_angle) : -1;
    if (i < 0 || !ok(c.sideslip[i])) return '';
    return `<p class="meta">${link('analysis/turn.csv')} gives ${f(Math.abs(c.sideslip[i]), 1)}° of sideslip at this bank: it flies each bank at its speed of least sink, with no limit on sideslip.${tooSteep()}</p>`;
  };
  TABS.performance = el => {
    const t = theme();
    const color = c => (c === 'a' ? t.a : t.b);
    block(el, `<h2>Straight glides</h2>`, div => {
      if (!air.length) { div.insertAdjacentHTML('beforeend', na(d, 'polar', 'The glides')); return; }
      const mk = (title, key, extra) => ({
        title, ...(extra || {}),
        traces: [...air.map(([k, n, c, dash]) => line(d[k].speed, d[k][key], color(c), { name: n, line: { color: color(c), width: 2.3, dash }, hovertemplate: `${n}: %{y:.3f} at %{x:.2f} m/s<extra></extra>` })), ...((extra || {}).traces || [])],
        labels: narrow() ? [] : air.map(([k, n, c]) => ({ xs: d[k].speed, ys: d[k][key], text: n, color: color(c) })),
      });
      const vmax = fastest;
      const inside = (key, lo = 0) => range(air.map(([k]) => d[k][key].map((v, i) => (d[k].speed[i] <= vmax ? v : null))).concat([lo]), 0.06);
      const pts = air.map(([k, n, c]) => { const q = optimizerPoints(k); return { type: 'scatter', mode: 'markers', x: q.V, y: q.s, name: n, marker: { symbol: 'circle-open', size: 8, color: color(c), line: { width: 1.5 } }, hovertemplate: `the optimizer, ${n}: %{y:.3f} at %{x:.2f} m/s<extra></extra>` }; });
      const mins = air.map(([k, n, c]) => mark(d[k].min_sink.speed, d[k].min_sink.sink_rate, color(c), `least sink, ${n}`));
      const T = L.trim_deflection_max;
      // Where NeuralFoil's confidence is under the requirement's, in each air
      const doubtful = air.flatMap(([k, n, c]) => {
        const V = d[k].speed, low = d[k].confidence.map(x => ok(x) && x < L.confidence_min), out = [];
        low.forEach((x, i) => { if (x) { if (i && low[i - 1]) out[out.length - 1][1] = V[i]; else out.push([V[i], V[i]]); } });
        const edge = (i, j) => (V[j] == null ? V[i] : V[i] + (V[j] - V[i]) * (L.confidence_min - d[k].confidence[i]) / (d[k].confidence[j] - d[k].confidence[i])); // Between the last doubtful speed and the next
        return out.map(([a, b]) => ({ type: 'rect', x0: edge(V.indexOf(a), V.indexOf(a) - 1), x1: edge(V.indexOf(b), V.indexOf(b) + 1), y0: 0, y1: 1, yref: 'domain', fillcolor: rgba(color(c), 0.13), line: { width: 0 }, layer: 'below' }));
      });
      const shaded = q => ({ ...q, shapes: [...doubtful, ...(q.shapes || [])] });
      div.insertAdjacentHTML('beforeend', whichAir());
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panelPx: narrow() ? 190 : 230, x: { range: [0.96 * minOf(air.map(([k]) => d[k].speed)), vmax] }, mr: narrow() ? 20 : 135, panels: [
        mk(`Sink rate [m/s]${doubtful.length && !narrow() ? '; shaded: the airfoil model is unsure' : ''}`, 'sink_rate', { traces: [...pts, ...mins], y: { range: inside('sink_rate') }, h: 1.3 }),
        mk(`Glide ratio L/D [–]${dotted(`at least ${f(L.LD_min, 0)}`)}`, 'LD', { y: { range: inside('LD') }, shapes: [hline(L.LD_min, t.ctx)], }),
        mk(`Elevator to trim, trailing edge down [deg]${maxOf(inside('elevator')) >= T ? dotted(`at most ${f(T, 0)}`) : ''}`, 'elevator', { y: { range: inside('elevator') }, ...(maxOf(inside('elevator')) >= T ? { shapes: [hline(T, t.ctx)] } : {}) }),
      ].map(shaded) });
      const overTrim = air.map(([k, n]) => {
        const over = d[k].speed.map((V, i) => [V, d[k].elevator[i]]).filter(([V, e]) => ok(e) && e > T && V <= vmax);
        return over.length ? `up to ${f(maxOf(over.map(q => q[1])), 1)}° in ${n}, ${over.length > 1 ? `from ${f(over[0][0], 1)} to ${f(over[over.length - 1][0], 1)}` : `at ${f(over[0][0], 1)}`} m/s` : '';
      }).filter(Boolean);
      const rows = air.map(([k, n, c]) => {
        const q = d[k], r = robustness(q);
        return row([`<span style="color:${color(c)}">${nowrap(upper(n))}</span>`, `${f(q.min_sink.sink_rate, 3)} at ${f(q.min_sink.speed, 2)}`, r ? `${f(r.b10.V[0], 2)}–${f(r.b10.V[1], 2)}` : '—', `${f(q.best_glide.LD, 1)} at ${f(q.best_glide.speed, 2)}`, r && r.ld6 ? `${f(r.ld6.V[0], 1)}–${f(r.ld6.V[1], 1)}` : '—', f(q.stall.speed, 2)]);
      });
      div.insertAdjacentHTML('beforeend', table(['Air', num('Least sink, at speed [m/s]'), num('Speeds within 10% of it [m/s]'), num('Best L/D, at speed [m/s]'), num(`Speeds with L/D ≥ ${f(L.LD_min, 0)} [m/s]`), num('Stall speed [m/s]')], rows) +
        `<p class="meta">Trimmed by the elevator, at sea level, motor off. Ordinary and very smooth air are NeuralFoil’s n<sub>crit</sub> ${f(d[air[0][0]].n_crit ?? 9, 0)} and ${f(L.smooth_n_crit, 0)}: how long the boundary layer stays laminar. Open circles: the optimizer’s own trims. Shaded in each air’s color: NeuralFoil’s confidence is under ${f(L.confidence_min, 1)} (1 is best), so take those speeds as rough. A steep step in the elevator curve is where a laminar bubble moves on the wing.${overTrim.length ? ` The elevator goes past the ${f(T, 0)}° that the optimizer held at its own speeds: ${list(overTrim)}. The ruddervators move ±${f(L.ruddervator_travel, 0)}°.` : ''}</p>`);
    });
    extra(el, 'performance', 'after-glides');
    block(el, `<h2>Thermalling turn, ${f(L.turn_bank_angle, 0)}° of bank</h2><div class="cards">
      ${card('Sink', f(p.turn_sink_rate, 3), 'm/s', `L/D ${f(p.turn_LD, 1)}`)}${card('Radius', f(p.turn_radius, 1), 'm', `at ${f(p.turn_speed, 2)} m/s`)}
      ${card('Ruddervators', `${f(Math.abs(p.turn_elevator) + Math.abs(p.turn_rudder), 1)}`, 'deg', `elevator plus rudder, of ±${f(L.ruddervator_travel, 0)}° of travel`)}
      ${card('Sideslip', f(Math.abs(p.turn_sideslip), 1), 'deg', `${f(L.turn_sideslip_max, 0)}° allowed: with no ailerons, sideslip holds the bank`)}</div>${turnNote()}`);
    const thermals = [['A weak morning thermal', get(d, 'circling', 'early_morning')], ['A weak midday thermal', get(d, 'circling', 'midday')]].filter(q => ok(get(q[1], 'best', 'climb_rate')));
    if (thermals.length) block(el, `<h2>Climb in a thermal</h2><div class="cards">${thermals.map(([name, q]) => card(name, f(q.best.climb_rate, 2), 'm/s', `circling at ${f(q.best.bank_angle, 0)}° of bank, where the air rises at ${f(q.best.updraft, 2)} m/s and the airplane sinks at ${f(q.best.sink_rate, 2)}`)).join('')}</div>
      <p class="meta">Assumed: Allen’s model of a thermal, ${f(thermals[0][1].thermal.z, 0)} m up, circled about its center, where the air rises at ${thermals.map(([, q]) => f(q.thermal.w_peak, 2)).join(' and ')} m/s. Each at its best bank, not the ${f(L.turn_bank_angle, 0)}° above.</p>`);
    const w = d.power;
    extra(el, 'performance', 'before-climb');
    block(el, '<h2>Climb on the motor</h2>', div => {
      if (!w) { div.insertAdjacentHTML('beforeend', na(d, 'power', 'The climb')); return; }
      div.insertAdjacentHTML('beforeend', `<div class="cards">
        ${card('Fastest climb', f(p.climb_rate, 2), 'm/s', `full throttle at ${f(p.climb_speed, 1)} m/s, ${f(p.climb_current, 1)} A`)}
        ${card('Height per charge', f(gentle.height, 0), 'm', `at ${f(gentle.throttle, 0)}% throttle, each climb with its glide down`)}
        ${card('The same, full throttle', f(p.total_ascent, 0), 'm', `from ${f(10 * Math.round(motorRun / 10), 0)} s of it in all. Whether the motor stands the heat is not computed`)}
        ${card('Time per charge', f(w.mission_cheapest.flight_time[1] / 60, 0), 'min', `in still air, climbing to ${f(w.mission_cheapest.heights[1], 0)} m at ${f(100 * w.cheapest.throttle, 0)}% throttle and gliding down`)}
        ${card('Climbs per charge', f(w.mission_cheapest.climbs[1], 1), '', `to ${f(w.mission_cheapest.heights[1], 0)} m, the same way`)}</div>`);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Both climbs use this airplane’s own propeller${P.folding_propeller ? ' (the 5.5 × 3.3 in folder)' : ''}. The simpler model flies the wing as built, not as the air twists it, and takes its induced drag from AeroBuildup, not from a lifting line. The time and the climbs per charge are by the simpler model.</p>`);
    });
    more(el, 'More: lift curve, turns at every bank', box => TABS.aero(box, d));
    more(el, 'More: climb at every throttle, and the power budget', box => TABS.power(box, d));
    if (active.some(q => q[1] !== null)) more(el, 'More: what holds the sink rate up', whatHoldsIt);
  };

  ///// Stability

  // How it handles at the glides at which the optimizer held its modes (make_explorer.held_glides), and what a pilot would feel of it
  const handling = () => {
    const q = d.stability_at_glides;
    if (!q) return '';
    const NEUTRAL = get(pk, 'slow_modes', 'neutral_time') ?? 20; // [s] to halve or double
    const t2 = s => { const x = Math.LN2 / Math.abs(s); return !ok(s) ? '—' : x > NEUTRAL ? 'about neutral' : `${s > 0 ? '<span class="bad">doubles</span>' : 'halves'} in ${f(x, x < 1 ? 2 : 1)} s`; };
    const rows = q.speed.map((V, i) => row([`${f(V, 2)} m/s${Math.abs(V / p.speed - 1) < 1e-6 ? ' (least sink)' : ''}`, t2(q.dutch_roll_eigenvalue[i]), f(q.dutch_roll_damping[i], 2), t2(q.spiral_eigenvalue[i]), t2(q.phugoid_eigenvalue[i]), minus(100 * q.speed_margin[i], 1)]));
    const worstOf = (key, sign = 1) => q[key].reduce((a, v, i) => (ok(v) && (a < 0 || sign * v > sign * q[key][a]) ? i : a), -1);
    const wag = q.dutch_roll_damping[worstOf('dutch_roll_damping', -1)], left = wag >= 1 ? 0 : Math.exp(-2 * Math.PI * wag / Math.sqrt(1 - wag * wag)); // Of a swing, one swing later
    const slowly = (key, what, grows = 'grows') => { const i = worstOf(key), s = q[key][i], x = Math.LN2 / Math.abs(s); return x > NEUTRAL ? `${what} stays about as it is` : s > 0 ? `${what} ${grows}, doubling in ${f(x, 1)} s at ${f(q.speed[i], 1)} m/s, and has to be stopped` : `${what} fades by itself, by half in ${f(x, 1)} s at the slowest (${f(q.speed[i], 1)} m/s)`; };
    const loose = worstOf('speed_margin', -1);
    return `<h2>How it would handle</h2><p>To the pilot: a wag of the tail ${wag <= 0 ? 'grows' : left < 0.1 ? 'is gone within one swing' : `is down to ${f(100 * left, 0)}% after one swing`}; ${slowly('spiral_eigenvalue', 'a bank left alone', 'steepens')}; ${slowly('phugoid_eigenvalue', 'a slow swoop')}; and it holds its speed most loosely near ${f(q.speed[loose], 1)} m/s.</p>` +
      table(['Glide', num('Dutch roll'), num('Its damping ratio [–]'), num('Spiral'), num('Slow pitch motion'), num('Speed stability [%]')], rows) +
      `<p class="meta">In ordinary air, controls held, at the glides at which the optimizer held its limits. Times are for a disturbance to halve or double. The Dutch roll is a wagging in yaw and roll, the spiral a bank that rights itself or steepens, and the slow pitch motion a swoop that trades height for speed. Gusts, and how fast the pilot and the servos react, are not in it.</p>`;
  };
  // What the project's flight simulator found with the sticks held (hands_off_summary.py)
  const handsOff = () => {
    const h = pk.hands_off;
    if (!h) return '';
    const NAME = { glide: 'Glide, least sink', fast: 'Glide, faster', turn: 'Turn, 25° of bank', climb60: 'Climb, 60% throttle', climb: 'Climb, full throttle' };
    const of = q => `${q[0] < q[1] / 2 ? `<span class="bad">${q[0]}</span>` : q[0]} of ${q[1]}`, signed = x => minus(Math.abs(x) < 0.05 ? 0 : x, 1);
    return '<h2>Hands off</h2><p>Flights of one minute in the project’s simulator, the sticks held where they trim that flight. How many it flew by itself, without stalling again and again, rolling over, or coming down:</p>' +
      table(['', num('Speed [m/s]'), num('Elevator, down [deg]'), num('Rudder [deg]'), num('Calm, after a small push'), num('Wind of 2 m/s'), num('Wind of 4 m/s')],
        Object.keys(NAME).map(k => row([NAME[k], f(h[k].speed, 1), signed(h[k].elevator), signed(h[k].rudder), of(h[k].calm), of(h[k].wind_2), of(h[k].wind_4)]))) +
      (mix ? `<p>${ok(get(pk, 'first_trim', 'ours')) ? `For ${f(pk.first_trim.speed, 0)} m/s the simulator has the elevator ${f(Math.abs(pk.first_trim.ours - pk.first_trim.theirs), 1)}° farther up than the glides of ${tabLink('performance', 'Performance')}: it has the wing’s lift farther aft. Only flights can tell which is right. So trim by a timed glide, not by an angle (${buildPart(/first flight/i)}).</p><p>` : ''}${ok(mix.most) ? `In the simulator, no speed asks for more than ${f(mix.most, 1)}° of elevator at ${f(100 * mix.throttle, 0)}% throttle: with more, the airplane finds no steady flight, and dives. ` : ''}So the throttle mixes in only ${f(mix.elevator, 1)}°: with the trim for ${f(mix.from_speed, 0)} m/s that is ${f(h.fast.elevator + mix.elevator, 1)}° in all${ok(mix.most) ? `, and leaves ${f(mix.most - h.fast.elevator - mix.elevator, 1)}° for a wrong trim` : ''}. With that, and the stick let go, it climbs at ${f(mix.climb, 1)} m/s, at ${f(mix.speed, 1)} m/s, in a circle to the ${mix.turn > 0 ? 'right' : 'left'} of ${f(360 / Math.abs(mix.turn), 0)} s a turn, its nose up to ${f(mix.peak, 0)}° and then near ${f(5 * Math.round(mix.nose / 5), 0)}°. In a wind of 2 m/s it climbed on in ${mix.wind_2[0]} of ${mix.wind_2[1]} flights${mix.wind_2_stall ? `, with a short stall or two in ${mix.wind_2_stall} of them` : ''}.</p>` : '');
  };
  TABS.steady = el => {
    const t = theme();
    if (pk.hands_off) block(el, handsOff());
    extra(el, 'steady', 'after-hands-off');
    block(el, '<h2>Stability at every speed</h2>', div => {
      if (!d.stability_over_speed) { div.insertAdjacentHTML('beforeend', na(d, 'stability_over_speed', 'The stability over speed')); return; }
      const color = c => (c === 'a' ? t.a : t.b);
      const vmax = fastest;
      const have = air.filter(([k]) => S[k]);
      const mk = (title, key, scale, extra) => ({
        title, ...(extra || {}),
        traces: have.map(([k, n, c, dash]) => line(S[k].speed, S[k][key].map(v => (ok(v) ? scale * v : null)), color(c), { name: n, mode: 'lines+markers', marker: { size: 4, color: color(c) }, line: { color: color(c), width: 2.2, dash }, hovertemplate: `${n}: %{y:.3g} at %{x:.2f} m/s<extra></extra>` })),
        labels: narrow() ? [] : have.map(([k, n, c]) => ({ xs: S[k].speed, ys: S[k][key].map(v => (ok(v) ? scale * v : null)), text: n, color: color(c) })),
      });
      const inside = (key, scale, also) => range(have.map(([k]) => S[k][key].map((v, i) => (S[k].speed[i] <= vmax && ok(v) ? scale * v : null))).concat(also), 0.08);
      const damped = (title, key, floor) => mk(`${title}${floor ? dotted(`at least ${floor}`) : ''}`, key, 1, { y: { range: inside(key, 1, [0, floor ?? 0]) }, shapes: [hline(0, t.ctx, 'solid'), ...(floor ? [hline(floor, t.ctx)] : [])] });
      // The slow motions (make_package.slow_modes)
      const slow = get(pk, 'slow_modes', 'air') || {}, neutral = get(pk, 'slow_modes', 'neutral_time');
      const MODE = { spiral: 'A bank left alone steepens', phugoid: 'A slow swoop builds up', divergence: 'The nose leaves its trim' };
      const growing = air.flatMap(([k, n]) => ((slow[k] || {}).grows || []).filter(q => !q.below).map(q =>
        `<li>${MODE[q.mode]} at ${list(q.speeds.map(V => f(V, 1)))} m/s in ${n}, doubling in about ${f(Math.max(1, q.time_to_double), 0)} s${q.speeds.length > 1 ? ' at worst' : ''}${q.mode !== 'divergence' ? '' : ok(q.wander) ? `, and stops about ${f(q.wander, 1)}° away` : ', and may not come back'}.</li>`)).join('');
      // The weakest numbers first
      const speedy = leastOf('speed_margin'), at = q => `${pct(q[1])}% in ${q[0]}, at ${f(q[2], 2)} m/s`;
      const named = (what, q) => `${what} is ${q[0][1] > 0 ? `<b>${pct(q[0][1])}%</b>` : `<span class="bad">${minus(100 * q[0][1], 1)}%: unstable</span>`} in ${q[0][0]}, at ${f(q[0][2], 2)} m/s${q[1] ? ` (${at(q[1])})` : ''}`;
      // Where a margin is under what the optimizer held at its own speeds: [air, slowest, fastest speed] of each stretch
      const dips = (key, held) => have.flatMap(([k, n]) => {
        const out = []; let last = false;
        S[k][key].forEach((v, i) => {
          const low = ok(v) && v < held - 5e-4 && inRange(S[k].speed[i]);
          if (low && last) out[out.length - 1][2] = S[k].speed[i]; else if (low) out.push([n, S[k].speed[i], S[k].speed[i]]);
          last = low;
        });
        return out;
      });
      const stretches = q => air.map(([, n]) => [n, q.filter(x => x[0] === n)]).filter(x => x[1].length).map(([n, x]) => `${list(x.map(([, a, b]) => (f(a, 1) === f(b, 1) ? `at ${f(a, 1)}` : `from ${f(a, 1)} to ${f(b, 1)}`)))} m/s in ${n}`).join(', and ');
      const under = (key, held) => { const q = dips(key, held); return ` The optimizer held ${pct(held, 0)}% ${key === 'speed_margin' ? 'from each of its speeds to the next' : 'at each of its speeds'}, in ordinary air${q.length ? `; it is less ${stretches(q)}` : '; it is nowhere less'}.`; };
      const weakest = `<p>${leastMargins.length ? `${named('The least static margin', leastMargins)}.${under('static_margin', L.static_margin_min)}` : ''}</p><p>${speedy.length ? `${named('The least speed stability', speedy)}.${under('speed_margin', L.speed_margin_min)} Where it is low, the airplane is slow to come back to its trimmed speed, and a little elevator changes the speed a lot.` : ''}</p>`;
      // What is good, only as far as it is
      const wag = leastOf('dutch_roll_damping'), good = `<p>What is good: ${leastMargins.concat(speedy).every(q => q[1] > 0) ? 'both margins are above zero at every speed it was designed for, and ' : ''}the Dutch roll, a wagging in yaw and roll, has a damping ratio of ${f(wag[0][1], 2)} or more (${L.dutch_roll_damping_min} asked).</p>`;
      // Past the fastest glide at which the optimizer held anything, up to the fastest computed
      const past = V => V > 1.005 * checked, beyond = [['static margin', leastOf('static_margin', past)], ['speed stability', leastOf('speed_margin', past)]].filter(q => q[1].length);
      const faster = `<p>Above ${f(checked, 1)} m/s the optimizer held none of this.${beyond.length ? ` Up to ${f(lastGlide[0], 1)} m/s, ${list(beyond.map(([what, q]) => `the least ${what} computed is ${q[0][1] > 0 ? `${pct(q[0][1])}%` : `<span class="bad">${minus(100 * q[0][1], 1)}%: unstable</span>`}`))}, by an airfoil model that is unsure there.` : ''} From there to the dive speed of ${f(p.dive_speed, 1)} m/s, nothing was computed.</p>`;
      div.insertAdjacentHTML('beforeend', `${weakest}${growing ? `<p>Some slow motions grow by themselves, and the pilot has to stop them:</p><ul class="plain">${growing}</ul>` : ''}${wag.length ? good : ''}${faster}`);
      // A single speed's jump far off the others would flatten the panel: it is marked at the edge instead
      const SPIRAL_MAX = 2; // [1/s]
      const spiral = () => {
        const kept = Object.fromEntries(have.map(([k]) => [k, S[k].spiral_eigenvalue.map(v => (ok(v) && Math.abs(v) <= SPIRAL_MAX ? v : null))]));
        const r = range(have.map(([k]) => kept[k].map((v, i) => (S[k].speed[i] <= vmax ? v : null))).concat([0]), 0.12);
        const off = have.flatMap(([k, n, c]) => S[k].spiral_eigenvalue.map((v, i) => [S[k].speed[i], v, color(c)]).filter(([V, v]) => V <= vmax && ok(v) && Math.abs(v) > SPIRAL_MAX));
        const q = mk('Spiral mode [1/s]: below zero it returns to level by itself', 'spiral_eigenvalue', 1, { y: { range: r }, shapes: [hline(0, t.ctx, 'solid')], ann: off.map(([V, v, c]) => label(V, v < 0 ? r[0] : r[1], `${minus(v, 1)}, off the scale`, c, { xanchor: 'right', xshift: -9, yanchor: v < 0 ? 'bottom' : 'top' })) });
        q.traces.forEach((tr, i) => { tr.y = kept[have[i][0]]; });
        q.traces.push(...off.map(([V, v, c]) => ({ type: 'scatter', mode: 'markers', x: [V], y: [v < 0 ? r[0] : r[1]], cliponaxis: false, marker: { symbol: v < 0 ? 'triangle-down' : 'triangle-up', size: 10, color: c }, hovertemplate: `${f(v, 1)} at %{x:.2f} m/s<extra></extra>` })));
        return q;
      };
      div.insertAdjacentHTML('beforeend', whichAir());
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panelPx: narrow() ? 150 : 165, x: { range: [0.96 * minOf(have.map(([k]) => S[k].speed)), vmax] }, mr: narrow() ? 20 : 135, panels: [
        mk(`Static margin [% of the mean chord]${dotted(`the ${pct(L.static_margin_min, 0)}% held, and the slowest speed designed for`)}`, 'static_margin', 100, { h: 1.5, y: { range: inside('static_margin', 100, [0]) }, shapes: [hline(100 * L.static_margin_min, t.ctx), hline(0, t.ctx, 'solid'), vline(slowest, t.ctx)] }),
        mk(`Speed stability: the same, the wing free to twist [%]${dotted(`the ${pct(L.speed_margin_min, 0)}% held from one of the optimizer’s speeds to the next`)}`, 'speed_margin', 100, { y: { range: inside('speed_margin', 100, [0]) }, shapes: [hline(100 * L.speed_margin_min, t.ctx), hline(0, t.ctx, 'solid')] }),
        damped('Damping ratio of the fast motion in pitch [–]', 'short_period_damping', L.short_period_damping_min),
        damped('Damping ratio of the Dutch roll [–]', 'dutch_roll_damping', L.dutch_roll_damping_min),
        damped('Damping ratio of the phugoid [–]', 'phugoid_damping'),
        spiral(),
      ] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">About the CG, each speed trimmed and with the wing in the shape it takes there. The static margin is a mean over ±1° of angle of attack; speed stability is that margin along the trimmed glides, where a faster flight also twists the wing nose-down: it brings the airplane back to its trimmed speed, and below zero it drifts to another; the modes rest on derivatives at a point, which jump where a laminar bubble moves, so single points of theirs mean little. A gap in the phugoid’s curve is a speed at which it is no swoop: one of its two roots is real and positive, a divergence in pitch (listed above, unless it takes over ${f(neutral, 0)} s to double). Left of the dotted line it is within ${f(100 * (slowest / get(d, 'polar', 'stall', 'speed') - 1), 0)}% of the stall speed. A damping ratio of 1 or more returns without swinging.</p>`);
    });
    extra(el, 'steady', 'after-speeds');
    if (handling()) block(el, handling());
    extra(el, 'steady', 'before-balance');
    block(el, `<h2>Balance and control</h2><div class="cards">
      ${card('Balance point (CG)', f(1e3 * K.xcg, 1), `± ${f(L.cg_tolerance, 0)} mm`, `behind the wing root’s leading edge (the tolerance is judged)${ok(leastMargin) ? `; the least static margin is ${f(1e3 * leastMargin * p.wing_mac, 0)} mm of CG` : ''}`)}
      ${card('Roll by rudder', f(p.roll_control, 2), '', `how well the rudder alone rolls it: the fin’s size times the wing’s dihedral, as Mark Drela rates it (V<sub>v</sub>·B). At least ${L.roll_control_min} asked; 0.2 is very effective`)}
      ${card('Margin at the dive speed', pct(p.static_margin_dive), '%', `static margin with the boom bending, at ${f(p.dive_speed, 1)} m/s. It takes the wing as rigid, but the wing twists far at that speed (${tabLink('strength', 'Structure')}), so the real margin there is not known`)}</div>`);
    more(el, 'More: neutral point by three methods, the CG’s range, and the modes at least sink', box => TABS.stability(box, d));
  };

  ///// Structure

  const member = k => memberName(k).replace(/^TE strip/, 'trailing-edge strip');
  // Members whose limit is the load itself at which they buckle, go slack, or break, in the glide or the dive: no factor of safety on it (feather.constructions.constraints)
  const NO_FACTOR = ['dbox_buckling_1g', 'dbox_shear_buckling', 'covering_taut_1g', 'te_strip_strength', 'te_strip_buckling'];
  TABS.strength = el => {
    const t = theme(), c = d.construction, b = get(d, 'structure', 'boom') || {}, j = pk.joint, mount = get(pk, 'mount', 'worst');
    const members = Object.keys(get(c, 'members', 'margins') || {}).filter(k => k !== GEOMETRIC);
    const used = [
      ...members.map(k => [`Wing: ${member(k)}${NO_FACTOR.includes(k) ? ' (no factor)' : ''}`, dc(k), `${memberText(k)}${NO_FACTOR.includes(k) ? '. No factor of safety: at 100% it gives way' : ''}`]),
      ...(j ? [['the glue', 'bond'], ['the plate', 'plate']].map(([what, k]) => [`Root joint: ${what.slice(4)}`, j[`${k}_asked`] / j[`${k}_margin`], `${upper(what)} at the ultimate load times ${f(j.fitting_factor, 2)}, with ${f(j[`${k}_asked`], 2)} times that asked of ${k === 'bond' ? 'a judged' : 'its'} ${f(j[`${k}_strength`] / 1e6, 0)} MPa`, j[`${k}_margin`] < 1]) : []),
      ...(mount ? [[`Wing’s mount: ${mount.part.replace(/ \[.*\]/, '').replace(/'/g, '’')}`, 1 / mount.margin, `${upper(mount.case)}: the part of the mount nearest its strength, at the ultimate load times 1.15`, mount.margin < 1]] : []),
      ['Wing: divergence speed', ok(ae.divergence_speed) ? required / ae.divergence_speed : null, 'The speed required over the vortex lattice’s divergence speed'],
      ['Wing: flutter speed', ok(ae.flutter_speed) ? required / ae.flutter_speed : null, 'The speed required over the flutter speed'],
      ['Boom: twist, full rudder', p.boom_twist / L.boom_twist_max, `The optimizer’s twist over the ${f(L.boom_twist_max, 0)}° allowed`],
      ['Boom: strength', maxOf(Object.values(b.failure_indices || {})), 'The highest failure index under full ruddervator'],
      ['V-tail: panels', maxOf(p.vtail_sheet_loads || []), 'Stalled at the dive speed'],
      ['V-tail: control reversal', required / p.tail_reversal_speed, 'The speed required over the reversal speed'],
      ['V-tail: sockets', p.vtail_adapter_bearing, 'Bearing in the printed adapter at the ultimate tail load'],
    ].filter(q => ok(q[1])).sort((a, q) => q[1] - a[1]);
    extra(el, 'strength', 'first');
    block(el, '<h2>How much of each limit is used</h2>', div => {
      const named = q => `${q[0].includes('mount') ? 'the ' : ''}${esc(q[0].replace(/ \(no factor\)$/, '').replace(/^Wing: /, 'the wing’s ').replace(/^(Root joint|Boom): /, m => `the ${m.slice(0, -2).toLowerCase()}’s `).replace(/^V-tail: /, 'the V-tail’s ').replace(/^Wing’s mount: (.*)/, 'wing’s mount ($1)'))}`;
      const over = used.filter(q => q[1] > 1.005).map(q => `${named(q)} ${q[3] === false ? 'has less margin than was asked' : q[3] ? 'is over its strength' : 'is over its limit'} (${pct(q[1])}%)`), at = used.filter(q => q[1] > 1 && q[1] <= 1.005 && f(100 * q[1], 1) !== '100.0'), soft = pk.soft_balsa, diverging = used.find(q => q[0] === 'Wing: divergence speed');
      div.insertAdjacentHTML('beforeend', `<p>${over.length ? `<span class="bad">${upper(over.join('; '))}.</span> ` : at.length ? `Nothing is over its limit by more than the optimizer’s tolerance of 0.5%: ${list(at.map(q => `${named(q)} (${pct(q[1])}%)`))}. ` : 'Nothing is over its limit. '}${soft && diverging ? `The wing’s divergence is at ${pct(diverging[1])}% with balsa’s nominal stiffness: sheet ${f(100 * (1 - soft.share), 0)}% softer brings it from ${f(ae.divergence_speed, 1)} down to ${falls(soft.divergence_speed)} (${boxTest} measures it). ` : ''}${dc('rib_cap_wrinkling') > 0.95 ? `The rib caps’ wrinkling rests on the film’s tension, which is assumed: measure it on a frame before you cover the wing (${tabLink('assumptions', 'Assumptions')}). ` : ''}What stands near 100% sizes the airplane. The gray parts are as strong as they are because of the stock sold, or for stiffness.</p>${DBOX ? `<p><b>The D-box,</b> the closed nose of the wing. ${DBOX} The bars marked “no factor” reach 100% where the part itself gives way.</p>` : ''}`);
      bars(div, used.map(q => ({ name: q[0], value: 100 * q[1], text: `${f(100 * q[1], q[1] > 0.9 ? 1 : 0)}%`, color: q[1] > 1.005 ? t.b : q[1] > 0.95 ? t.a : rgba(t.ctx, 0.75), hover: esc(q[2]) })), 'Share of the limit used [%]', t, { clear: 100, shapes: [{ type: 'line', x0: 100, x1: 100, y0: 0, y1: 1, yref: 'paper', line: { color: t.b, width: 1.2 } }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each bar is a load over the strength that meets it, a speed that must be reached over the speed computed, or a stiffness or cutting limit over what the design has. The ultimate load is ${f(L.n_ultimate, 2)} g: a limit of ${f(L.n_limit, 1)} g times 1.5 (CS-22).${j ? ` The root joint’s bars take ${f(j.fitting_factor, 2)} times that, as a fitting, and the margins asked over its judged strengths: ${f(j.plate_asked, 2)} for the plate, ${f(j.bond_asked, 1)} for the glue. Sheet ${sheet(/root joint|brace/i)} has the margins themselves.` : ''}${ok(dc('rib_joint_bend')) ? ` The rib joint’s bar has a factor of 1.5 in it as well, for a judged strength: the drawings’ table of the rib joint gives the share of the strength itself, as “kink”.` : ''} Aeroelastic speeds must reach ${f(L.aeroelastic_margin, 1)} times the dive speed of ${f(p.dive_speed, 1)} m/s: ${f(required, 1)} m/s.</p>`);
    });
    extra(el, 'strength', 'after-limits');
    if (c) block(el, '<h2>What sizes each part of the wing</h2>', div => {
      const sv = c.settings, v = c.variables, mm = (x, n = 2) => `${f(1e3 * x, n)} mm`;
      const parts = [
        ['Spar caps', `${esc(stock(sv.cap_stock))}, ${f(layers, 0)} layer${layers > 1 ? 's' : ''} at the root`, ['cap_compressive_strength', 'cap_buckling_on_web', 'caps_fit'], layers <= 1 ? 'one layer is the least there is' : 'its layers follow the bending moment'],
        ['Spar web', `${mm(sv.web_sheet)} balsa, grain upright`, ['web_shear_strength', 'web_shear_buckling'], 'cut from the riblets’ sheet'],
        ['D-box', `${mm(sv.dbox_sheet)} balsa sheet`, ['dbox_buckling_1g', 'dbox_shear_buckling'], 'it gives the wing its stiffness in twist, against divergence'],
        ['Ribs', `${mm(sv.rib_sheet)} balsa, every ${mm(v.rib_spacing, 0)}`, ['rib_tail_strength', 'rib_tail_shear', 'rib_tail_depth', 'rib_joint_bend'], 'their spacing trades weight and hours against the film’s sag'],
        ['Rib caps', `carbon, ${mm(v.rib_cap_thickness)} thick`, ['rib_tail_strength', 'rib_cap_wrinkling', 'rib_tail_sideways'], 'stock size'],
        ['Trailing-edge strip', `${esc(stock(sv.te_strip))}`, ['te_strip_strength', 'te_strip_buckling', 'te_strip_tipping'], 'stock size'],
        ['Film', `Mylar, ${f(1e6 * sv.mylar, 1)} µm`, ['covering_taut_1g'], 'stock size'],
      ].map(([name, what, checks, otherwise]) => {
        const has = checks.filter(k => get(c, 'members', 'margins', k) != null && k !== GEOMETRIC);
        if (!has.length) return '';
        const sizing = has.filter(k => dc(k) > 0.95).sort((a, b) => dc(b) - dc(a)), top = has.reduce((a, k) => (dc(k) > dc(a) ? k : a));
        return row([name, words(what), words(sizing.length ? `<b>${esc(sizing.map(member).join('; '))}</b>` : esc(otherwise)), `${f(100 * dc(top), 0)}% (${esc(member(top))})`]);
      });
      div.insertAdjacentHTML('beforeend', table(['Part', 'As built', 'What sizes it', num('Its most used limit')], parts));
    });
    const tipInDive = (get(d, 'structure', 'dive_twist', 'one_g') || []).slice(-1)[0];
    if (ok(maneuvering)) block(el, `<h2>Full up elevator</h2><p>Above <b>${f(maneuvering, 1)} m/s</b>, don’t pull full up elevator (${f(L.ruddervator_travel, 0)}°). There the wing’s most lift reaches the ${limitLoad}. The lift grows with the square of the speed. Slower than that, the wing stalls first.${ok(get(pk, 'never', 'gentle')) ? ` Until the wing has flown, pull it only below <b>${f(pk.never.gentle, 1)} m/s</b>: above that it buckles the D-box’s sheet.` : ''} Computed on the wing without its twist, and without the relief of the pitching itself (${link('analysis/full_elevator.csv', 'the load factor by speed')}).</p>`);
    block(el, `<h2>Twist and divergence</h2><div class="cards">
      ${card('Tip twist at least sink', minus(p.twist[p.twist.length - 1], 2), 'deg', 'by the air’s load; nose up is positive')}
      ${card('Tip twist, fastest', minus((p.envelope_twists || []).flat().slice(-1)[0], 2), 'deg', `at ${f(maxOf(p.envelope_speeds), 1)} m/s`)}
      ${ok(tipInDive) ? card('Tip twist at the dive speed', minus(tipInDive, 0), 'deg', `at ${f(p.dive_speed, 1)} m/s and 1 g: too much, see below`) : ''}
      ${card('Divergence speed', f(ae.divergence_speed, 1), 'm/s', `vortex lattice; ${f(required, 1)} m/s required`)}
      ${card('Flutter speed of the wing', f(ae.flutter_speed, 1), 'm/s', 'the same method; the tail’s is not computed')}</div>
      <p>The optimizer’s own divergence speed, by a simpler method, is ${f(required / Math.sqrt(1 - p.wing_divergence_margin), 1)} m/s${p.wing_divergence_margin < 1 - 0.99 / L.divergence_speed_ratio ** 2 ? `, at its limit: it is held ${f(100 * (L.divergence_speed_ratio - 1), 0)}% above the speed required, as it reads above the vortex lattice` : ''}. ${get(pk, 'never', 'speed') < p.dive_speed ? `Both with balsa 25% softer and with the lift 3% of the chord farther forward, it would diverge at ${f(pk.never.divergence, 1)} m/s: so the page’s limit for the pilot is ${f(pk.never.speed, 1)} m/s, not the dive speed of ${f(p.dive_speed, 1)} that the wing was sized for.` : `Treat the dive speed of ${f(p.dive_speed, 1)} m/s as one never to exceed.`}</p>${ok(tipInDive) ? `<p>In a dive the wing twists nose-down toward its tips. The model’s ${f(Math.abs(tipInDive), 0)}° at ${f(p.dive_speed, 1)} m/s overstates it: its lift is linear in the angle, so the tips keep loading where real ones would stall. The wing does twist a lot there, but the number is no forecast. The D-box’s load in a dive rests on the same model.</p>` : ''}`);
    extra(el, 'strength', 'before-more');
    more(el, 'More: bending, each member along the span, twist at every speed, the boom', box => TABS.structure(box, d));
  };

  ///// Mass and hours

  TABS.masshours = el => {
    const t = theme(), tot = pk.totals;
    const kinds = [[/^wing/, 'wing', t.a], [/^vtail|^link/, 'tail and control', t.b], [/^motor|^prop|^brick|^battery/, 'bought equipment', t.ink2], [/./, 'pod, boom, and allowance for glue and small parts', t.ctx]];
    const kind = n => kinds.find(k => k[0].test(n));
    const parts = [...d.mass.parts].filter(q => q.mass > 5e-6).sort((a, b) => b.mass - a.mass);
    const sum = k => parts.filter(q => kind(q.name) === k).reduce((s, q) => s + q.mass, 0);
    block(el, `<h2>All-up mass ${f(1e3 * d.mass.total, 1)} g</h2><p>${kinds.map(k => `<b style="color:${k[2]}">${k[1]}</b> ${f(1e3 * sum(k), 1)} g`).join(' · ')}</p>`, div => {
      const name = q => (q.name === 'glue' ? 'Growth: glue, joints, small parts' : q.name === 'pod' ? 'Mounts and wires' : partName(q.name.replace(/^wing_/, 'wing: ')));
      bars(div, parts.map(q => ({ name: name(q), value: 1e3 * q.mass, text: `${f(1e3 * q.mass, 2)} g`, color: kind(q.name)[2], hover: `${esc(name(q))}: ${f(1e3 * q.mass, 2)} g, ${pct(q.mass / d.mass.total)}% of the airplane` })), 'Mass [g]', t);
      div.insertAdjacentHTML('beforeend', `<p class="meta">The mass model’s figures. The parts drawn in CAD weigh ${f(tot.cad_flown_g, 1)} g; with the model’s glue the CAD’s airplane is ${f(tot.cad_all_up_g, 1)} g (${link('cad/masses.txt', 'part by part')}). The growth is what the parts leave out; no margin for the unexpected is added.</p>`);
    });
    const h = get(d, 'construction', 'hours');
    if (h) block(el, `<h2>Hands-on hours for the wing: about ${f(allHours, 0)} h</h2>`, div => {
      const items = Object.entries(h.breakdown).filter(q => q[1] > 1e-6).sort((a, b) => b[1] - a[1]);
      bars(div, items.map(([k, v]) => ({ name: TASKS[k] || k, value: v, text: `${f(v, 1)} h`, color: t.a, hover: `${esc(TASKS[k] || k)}: ${sig(h.counts[k], 3)} × ${h.minutes[k][0]} min, ${esc(h.minutes[k][1])}` })), 'Hands-on time [h]', t);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Both halves: ${f(h.total, 1)} h in the chart${leftOut.length ? `, and ${f(leftOutHours, 1)} h in the table below` : ''}. Glue curing and the Cricut cutting on its own are not counted. The minutes per task are estimates; tap or hover over a bar for its count. Not estimated: the tail, the pod and boom, and the 3D prints, the jig’s included.</p>`);
      if (leftOut.length) div.insertAdjacentHTML('beforeend', `<h3>The other ${f(leftOutHours, 1)} h</h3><p>The optimizer’s estimate, which the chart shows, has no time for these. The minutes are judged.</p>` + table(['Task', num('Number'), num('Minutes each'), num('Hours')], leftOut.map(([what, n, m]) => row([esc(what), String(n), sig(m, 2), f(n * m / 60, 1)]))));
    });
    extra(el, 'masshours', 'before-more');
    more(el, 'More: where each mass sits', box => TABS.mass(box, d));
  };

  ///// Build

  TABS.build = el => {
    block(el, `<h2>Build sequence</h2><p>In this order, because later steps close off earlier ones. The words are those of the drawings’ notes; parts have the same names in the drawings, the cut files, and the jig. The “brick” is the receiver, ESC, and servos in one unit. “Judged” marks an estimate that no source or test backs.</p>` +
      pk.sequence.map(([title, steps], n) => `<details class="more" ${n ? '' : 'open'}><summary>${n + 1}. ${esc(title)}</summary><ol class="steps">${steps.map(s => `<li>${esc(s).replace('Pass: ', '<b>Pass:</b> ')}</li>`).join('')}</ol></details>`).join(''));
    const stem = q => q.replace(/^.*\//, '').replace(/\.[^.]*$/, '');
    const mats = files('cut').filter(q => q.endsWith('.png'));
    block(el, `<h2>Cut on the Cricut: ${mats.length} mats</h2><div class="sheets mats">${mats.map(q => `<div><a href="${href(q)}"><img loading="lazy" alt="Mat ${esc(stem(q))}" src="${href(q)}"></a>${esc(stem(q).replace(/^balsa_([\d.]+)_(\d+)$/, 'Balsa $1 mm, mat $2'))}: ${['svg', 'dxf', 'txt'].filter(x => pk.files.cut.includes(`cut/${stem(q)}.${x}`)).map(x => link(`cut/${stem(q)}.${x}`, x === 'txt' ? 'legend' : x.toUpperCase())).join(' · ')}</div>`).join('')}</div><p class="meta">${link('cut/summary.txt', 'The mats and what is on them')}. Cricut Design Space takes the SVG; check its size after import.</p>`);
    const list = (folder, title, note) => (files(folder).length ? `<h3>${title}</h3><p class="meta">${note}</p><ul class="files">${files(folder).map(q => `<li>${link(q, q.slice(folder.length + 1))}</li>`).join('')}</ul>` : '');
    block(el, `<h2>Print, cut by hand, and the jig</h2><div class="two"><div>${list('print', 'Printed parts of the airplane', `STL, on the bed as printed. The masses assume LW-PLA foamed to a density of ${f(L.lw_pla_density / 1e3, 2)} g/cm³, except the motor’s plate and mount, in solid PETG, and the horns, the pushrods’ guides, and the propeller’s hub, in solid PLA. The wing’s mount and the tail adapter are of the same maker’s LW-ASA, as light: it stands ${f(L.lw_asa_softens, 0)} °C, where LW-PLA softens from ${f(L.lw_pla_softens, 0)}. Print those in white.`)}${list('templates', 'Templates, full size', 'Print at 100% and check a length. The building board’s plan is tiled on letter paper.')}${list('hotwire', 'Hot-wire cuts', 'Root and tip coordinates, cut together.')}</div><div><details><summary><h3 style="display:inline">The jig’s ${files('jig').length} parts</h3></summary>${list('jig', '', 'Names ending in _L are the left half’s.')}</details></div></div>`);
    const buy = r => r.stock || r.material;
    const ALIKE = ['rib', 'riblet', 'rib_cap', 'web', 'dbox']; // Many sizes of one thing: a row each in the CSV
    // What a row is made of: its material and stock, without saying a word twice
    const made = r => {
      const what = (r.stock || '').replace(/ \([\d. x]+ mm\)$/, '').replace(/^(strip|rod) (.*)$/, '$2 $1'), of = r.material.replace(/_/g, ' ');
      if (r.material === 'bought') return what.toLowerCase() === r.parts.replace(/_/g, ' ').toLowerCase() ? '' : what;
      return what.toLowerCase().includes(of.toLowerCase()) ? what : [of, what].filter(Boolean).join(', ');
    };
    // "wing_screw_front .. wing_screw_rear (2)" as "wing screws (2)": the words both names share, a fixed panel by its name
    const together = name => {
      const m = name.match(/^(\S+) \.\. (\S+) \((\d+)\)$/);
      if (!m) return name;
      const b = m[2].split('_'), shared = m[1].split('_').filter(q => b.includes(q)).join(' ').replace(/fixed/, 'fixed panel');
      return `${shared.replace(/\bvtail\b/, 'V-tail')}s (${m[3]})`;
    };
    const group = (title, rows) => (rows.length ? `<h3>${title}</h3>` + table(['Part', 'What it is', num('Size [mm]'), num('Number'), num('Mass, all [g]')], rows.map(r => row([esc(partName(together(r.parts)).replace(/^Le strip/, 'Leading-edge strip').replace(/^Te strip/, 'Trailing-edge strip')), words(esc(made(r))), esc(r.size_mm), String(r.quantity), f(r.mass_total_g, 2)]))) : '');
    // Rows that differ only in size (ribs, riblets) as one: the drawings and the CSV have each
    const merge = rows => {
      const by = {};
      for (const r of rows) (by[[r.group, r.kind, r.material, buy(r)]] = by[[r.group, r.kind, r.material, buy(r)]] || []).push(r);
      return Object.values(by).map(q => (q.length < 3 || !ALIKE.includes(q[0].group) ? q : [{ ...q[0], parts: `${q[0].group} (${q.length} sizes)`, size_mm: 'see CSV', quantity: q.reduce((s, r) => s + r.quantity, 0), mass_total_g: q.reduce((s, r) => s + r.mass_total_g, 0) }])).flat();
    };
    const flown = kind => merge(pk.bom.filter(r => r.use === 'flown' && r.kind === kind));
    if (pk.stock) block(el, `<h2>Stock to buy</h2><p>For the flown parts, the spares, the trial root joint, and the jig, with a margin for spoilage.</p>${table(['Stock', num('Buy'), 'Of [mm, unless it says]', 'What the parts take'], pk.stock.map(r => row([esc(r.parts), String(r.quantity), esc(r.size_mm), words(esc(r.stock))])))}`);
    if (pk.spares) block(el, `<h2>Spares to make with the rest</h2><p>While the mats, the layup, and the printer are set up. They are in the stock to buy, and in no mass of the airplane.</p>${table(['Spare', 'Of', num('Size [mm]'), num('Number'), num('Mass, all [g]')], pk.spares.map(r => row([esc(partName(r.parts)), words(esc(`${r.material}: ${r.stock}`)), esc(r.size_mm), String(r.quantity), esc(r.mass_total_g)])))}`);
    block(el, `<h2>Bill of materials</h2><p>${link('bill-of-materials.csv', 'Every row as CSV')}. Glues, solvents, and tapes other than the hinges’ are only in the CSV. A maker’s name means that part was chosen; no prices were collected, and there is no list of shops.${pk.totals.cad_as_cut_g ? ` The flown rows weigh ${f(pk.totals.cad_as_cut_g, 1)} g, as cut. As built the same parts weigh ${f(pk.totals.cad_flown_g, 1)} g (Mass and hours): ${f(pk.totals.sealer_g, 1)} g of dope on the D-box comes on, and the ribs’ jig tabs come off.` : ''}${P.folding_propeller ? ' The propeller is HyperFlight’s 5.5 × 3.3 in folding blades in a 25.5 mm spinner, on a hub on the motor’s shaft.' : ''}${P.vtail_skin ? ` The tail’s ${esc(P.vtail_skin)} skins are one layer of ${{ glass: '25 g/m² cloth', carbon: '20 g/m² spread tow' }[P.vtail_skin] || 'cloth'} a side, laid at ±45°.` : ''}</p>${group('Buy', flown('bought'))}${group('Cut to length', flown('stock'))}${group('Cut from sheet', flown('cut'))}${group('Print', flown('printed'))}${group('Make', flown('made'))}`);
  };

  ///// Repairs (feather/repairs.py)

  if (!R) document.querySelectorAll('[aria-controls=repairs], #repairs').forEach(q => q.remove());
  else TABS.repairs = el => {
    const heavy = whatIf('All-up mass +5')[0], perGram = heavy ? 1e3 * (heavy[2] - sinkOf('polar')) / 5 : null;
    const adds = q => (ok(q.grams) ? `${f(q.grams, 2)} g more${q.ballast > 0.05 ? `, and ${f(q.ballast, 2)} in the nose` : ''}` : 'no weight');
    const plain = q => `<ul class="plain">${q.map(x => `<li>${esc(x).replace('Pass: ', '<b>Pass:</b> ')}</li>`).join('')}</ul>`;
    block(el, `<h2>What breaks, and how to repair it</h2><p>The airplane weighs ${f(1e3 * K.mass, 0)} g, and a thumb in the wrong place can break it. The parts most often broken, the rear ends of the wing’s ribs, take ten minutes at the field, because the wing is open below. The breaks that can lose the airplane are in the tail, the boom, the wing’s mount, and the spar: look for those before each flight.</p>
      <p>The loads are computed, in grams as a kitchen scale shows them. How often each happens (in a season of about 40 outings), the times, and what a break does in flight are judged.</p>`);
    block(el, `<h2>Before each flight</h2>${plain(R.checks)}`);
    block(el, `<h2>Break by break</h2>${table(['What, and how often', 'What breaks it', 'What then', 'At the field', 'At home', 'Hands-on time, and what it adds'], R.table.map(q => row([`<b>${esc(q.part)}</b><br><span class="meta">${esc(q.often)}</span>`, words(esc(q.cause)), words(esc(q.then)), words(q.field ? esc(q.field) : '<b>Do not fly it.</b>'), words(esc(q.home)), { text: `${esc(q.time)}<br>${adds(q)}`, cls: 'left' }])))}
      ${ok(perGram) ? `<p class="meta">A gram more costs about ${f(perGram, 1)} mm/s of sink.</p>` : ''}`);
    block(el, `<h2>Any repair</h2>${plain(R.notes)}`);
    block(el, `<div class="two"><div><h2>In the airplane’s box</h2><ul class="plain">${R.kit.map(([what, n]) => `<li>${upper(esc(what))}: ${esc(n)}</li>`).join('')}</ul><p>${esc(R.keep)}.</p></div><div><h2>What is glued to the boom, and how it comes off</h2>${plain(R.apart)}</div></div>`);
  };

  ///// Drawings

  TABS.drawings = el => {
    block(el, `<h2>${pk.sheets.length} sheets</h2><p>${link('drawings/drawings.pdf', `All sheets as one PDF${pk.large['drawings/drawings.pdf'] ? ` (${size(pk.large['drawings/drawings.pdf'])})` : ''}`)}, and ${link(cad.assembly, `the airplane’s CAD (${kind(cad.assembly, 'STEP')})`)}. Dimensioned in mm, for letter paper unless a sheet says otherwise. A sheet opens as a picture.</p>
      <div class="sheets">${pk.sheets.map(([file, title], k) => `<a href="${href(file)}"><img loading="lazy" alt="Sheet ${k + 1}: ${esc(title)}" src="${href(file)}">${k + 1}. ${esc(title)}</a>`).join('')}</div>`);
    allFiles(el);
  };

  ///// Assumptions

  // The film's tension: where each limit that rests on it is reached, and a frame to measure it on (make_package.film_limits)
  const film = () => {
    const q = pk.film_limits;
    if (!q) return null;
    const MPa = x => `${f(x / 1e6, 1)} MPa`, at = Object.fromEntries(q.limits), fr = q.frame, cap = at.rib_cap_wrinkling, slack = at.covering_taut_1g, te = at.te_strip_buckling, tips = at.te_strip_tipping;
    const more = [cap ? `over ${MPa(cap)} the rib caps have less than the factor of safety of 1.5 in the fastest dive${at.rib_cap_wrinkling_limit ? `, and at ${MPa(at.rib_cap_wrinkling_limit)} they wrinkle in it` : ''}` : '', tips ? `over ${MPa(tips)} the trailing-edge strip has less than a factor of 1.5 before it tips over and warps between ribs` : '', te ? `at ${MPa(te)} it buckles in the wing’s own bending` : ''].filter(Boolean);
    return ['The film’s tension once shrunk', `${MPa(q.assumed)} (assumed), in ${f(1e6 * q.film, 1)} µm film`, `${more.length ? `More of it presses on the frame: ${more.join('; ')}. ` : ''}${slack ? `Less of it, under ${MPa(slack)}, and the top film goes slack in level flight` : ''}`,
      `Before covering, make a frame: a stiff stick and ${f(1e3 * fr.span, 0)} mm of the ${esc(stock(fr.strip))}, lying flat, ${f(1e3 * fr.depth, 0)} mm apart, with a stick between their ends that the strip can pivot on. Glue film to those two only, and shrink it as on the wing. At ${MPa(q.assumed)} the middle of the strip bows in by ${f(1e3 * fr.bow, 1)} mm; twice the tension, twice the bow`];
  };
  TABS.assumptions = el => {
    const j = pk.joint, s = pk.linkage, base_ = sinkOf('polar');
    const conf = [p.confidence, ...(p.envelope_confidence || [])];
    const sm = sinkOf('polar_smooth');
    const leastSure = air.map(([k, n]) => [n, ...d[k].speed.map((V, i) => [d[k].confidence[i], V]).filter(([x, V]) => ok(x) && V >= 0.995 * slowest && V <= fastest).reduce((a, q) => (q[0] < a[0] ? q : a))]).filter(q => q[1] < L.confidence_min);
    const doubt = leastSure.length ? `, and between or just past them falls to ${leastSure.map(([n, x, V]) => `${f(x, 2)} in ${n} at ${f(V, 1)} m/s`).join(' and ')}` : '';
    block(el, `<h2>What is least sure</h2><ul class="plain">${unsure().map(q => `<li>${q}</li>`).join('')}</ul>`);
    const webShare = dc('web_shear_strength');
    const T_ = pk.build_twist, I = pk.more_current, w = d.power;
    const mms = x => (Math.abs(1e3 * x) < 0.05 ? 'changes nothing' : `${x > 0 ? 'costs' : 'gains'} ${f(Math.abs(1e3 * x), 1)} mm/s`);
    const what = [
      ['The airfoils’ polars come from NeuralFoil, a fit to XFoil', `No measurement was found at Reynolds numbers so low: ${REYNOLDS}${get(d, 'review', 'evidence') ? `. ${atLink('assumptions', 'evidence', 'What is known')}, against XFoil and wind tunnels` : ''}. NeuralFoil’s own “confidence” says how familiar a case is to it, and nothing of how large the error is. It is ${f(Math.min(...conf), 2)} to ${f(Math.max(...conf), 2)} at the speeds designed for (1 is best)${doubt}${lastGlide[0] ? `. At ${f(lastGlide[0], 1)} m/s, the fastest glide computed, it is ${f(lastGlide[1], 2)}; nothing at all was computed of a glide between there and the dive speed` : ''}`, ok(sm) ? `Least sink ${f(base_, 3)} m/s in ordinary air, ${f(sm, 3)} in very smooth air: ${sm > base_ ? 'smoother air is not better for this wing' : 'the smoother, the better'}. The next two rows show what an error of the model would do` : 'As the next two rows', `Time glides in calm air, early in the morning.${ok(sm) ? ` If that air is very smooth, the prediction to test is ${f(sm, 3)} m/s` : ''}`],
      ...pk.what_if.map(([name, value, sink, stall, turn]) => [name.replace(/ -(\d)/, ' −$1'), value,
        `Least sink ${f(sink, 3)} m/s, ${sink >= base_ ? '+' : '−'}${f(Math.abs(1e3 * (sink - base_)), 0)} mm/s${Math.abs(stall - K.stall) > 0.015 ? `. Stall at ${f(stall, 2)} m/s, not ${f(K.stall, 2)}` : ''}${turn && turnStall ? `; in the ${f(L.turn_bank_angle, 0)}° turn, which flies at ${f(p.turn_speed, 2)} m/s, it begins at ${f(turn, 2)} m/s, not ${f(turnStall.speed, 2)}` : ''}${name.startsWith('A wing twice') ? '. So the +10 g above is no upper bound' : name.startsWith('Drag of the open') ? '. Only the step’s drag was varied, not what it does to the lift' : name.startsWith('More drag') ? '. This is the bad case, not any row alone' : ''}`,
        name.startsWith('Drag of the open') ? 'Glide one wing with the bottom open, then faired' : name.startsWith('More drag') ? 'Time glides, and weigh the airplane' : name.startsWith('Drag') ? 'Time glides: more sink at every speed' : name.startsWith('Maximum lift') ? 'Slow it down high up, straight and then in a turn, and see where it drops' : 'Weigh each part as it is made, against the CAD’s mass']),
      ...(pk.soft_balsa && ok(ae.divergence_speed) ? [['The balsa’s stiffness in the D-box', `${f(pk.soft_balsa.modulus / 1e6, 0)} MPa in shear, for sheet of 6 lb/ft³: a handbook’s ratios, scaled to this density`, `The wing twists off in a dive at a lower speed. With ${f(100 * (1 - pk.soft_balsa.share), 0)}% less, that is ${f(pk.soft_balsa.divergence_speed, 1)} m/s, not ${f(ae.divergence_speed, 1)}: ${pk.soft_balsa.divergence_speed < required ? `short of the ${f(required, 1)} m/s required` : 'still enough'}. ${ok(pk.soft_balsa.at_dive_speed) ? `With ${f(100 * (1 - pk.soft_balsa.at_dive_speed), 0)}% less it is the dive speed itself, ${f(p.dive_speed, 1)} m/s` : ''}`, `Twist the closed D-box with a known weight (${boxTest}): that says how fast it may ever fly`]] : []),
      ...(pk.balance_moved ? [['How stable it is at this balance point', `A static margin of ${pct(p.static_margin, 0)}% at the speed of least sink, by the AeroSandbox that the design was made with`, `A newer AeroSandbox gives less: along the trimmed glides ${pct(pk.balance_moved.margin, 0)}% at the worst speed. So the pod, boom, and tail stand farther forward than the optimizer had them, and the CG ${f(1e3 * pk.balance_moved.forward, 0)} mm. That costs ${f(1e3 * pk.balance_moved.sink, 0)} mm/s of sink in the glide, and ${f(1e3 * pk.balance_moved.turn_sink, 0)} in the turn. Each mm aft would take about ${f(0.1 / p.wing_mac, 1)}%`, 'Push it off its speed high up: it has to come back by itself. If it does not, move the CG forward']] : []),
      ...(pk.lift_ahead && ok(ae.divergence_speed) ? [['Where the wing’s lift acts', `As the vortex lattice has it, about a quarter of the chord behind the leading edge: only ${pct(pk.lift_ahead.arm)}% of the chord ahead of the spar, about which it twists the wing`, `If it acts ${pct(pk.lift_ahead.by, 0)}% of the chord farther forward (judged), the wing twists off at ${falls(pk.lift_ahead.divergence_speed)}, not ${f(ae.divergence_speed, 1)}`, `It cannot be measured on the ground. So the speed never to exceed${ok(get(pk, 'never', 'speed')) ? `, ${f(pk.never.speed, 1)} m/s,` : ''} already counts it, together with softer balsa`]] : []),
      ...(ok(webShare) ? [['The balsa’s strength in the spar’s web', 'A handbook’s shear strength, scaled to sheet of 6 lb/ft³', `With 25% less, the web is at ${f(100 * webShare / 0.75, 0)}% of its limit: at the ${f(L.n_limit, 1)} g that the wing is sized for, its factor of safety is ${f(1.5 * 0.75 / webShare, 2)} and not ${f(1.5 / webShare, 2)}`, 'Weigh the sheet that the webs are cut from: light wood is weaker, nearly in proportion. Keep the heaviest for them']] : []),
      ...(film() ? [film()] : []),
      ...(j ? [['Strength of the glue in the root joint', `${f(j.bond_strength / 1e6, 0)} MPa over ${f(j.bond_area, 0)} mm² (judged)`, `It needs ${f(j.bond_strength / 1e6 / j.bond_margin, 1)} MPa at the ultimate load times ${f(j.fitting_factor, 2)}, the factor for a fitting; ${f(j.bond_strength / 1e6, 0)} is assumed${tooWeak(j.bond_margin, j.bond_asked)}`, 'Load a trial joint to failure'],
        ['Strength of the aluminium plate in the root joint', `${f(j.plate_strength / 1e6, 0)} MPa, the least of 7075-T6 plate (to be checked against its certificate)`, `It needs ${f(j.plate_strength / 1e6 / j.plate_margin, 0)} MPa at that load${tooWeak(j.plate_margin, j.plate_asked)}. Another alloy, such as 6061, has little more than half the strength: too weak`, 'Buy it as 7075-T6 or T651, by name. The same trial joint']] : []),
      ...(mix ? [['How far the nose rises as the motor starts', `With ${f(mix.elevator, 1)}° of elevator mixed in at ${f(100 * mix.throttle, 0)}% throttle, from a glide at ${f(mix.from_speed, 0)} m/s, it goes up to ${f(mix.peak, 0)}° and settles near ${f(5 * Math.round(mix.nose / 5), 0)}°: by the simulator alone, the stick let go`, `Too little mix is a steep nose: ${f(mix.without, 0)}° with none, and it still climbs. Too much is a dive: with ${f(mix.too_much, 1)}° it goes into the ground. An error of the glide’s trim adds to it: with ${f(mix.trim_off, 1)}° of that, either way, it still climbs`, `The first climbs (${buildPart(/first flight/i)}). Change the mix by half a degree at a time; add to it only if the nose rises past ${f(5 * Math.ceil(mix.peak / 5), 0)}°`]] : []),
      ...(T_ ? [['The wing’s twist as built', 'Exactly as drawn', `${T_.one_half}° at the tip of one half only asks for about ${f(T_.rudder, 1)}° of rudder, and ${f(T_.sideslip, 1)}° of sideslip, to fly straight at least sink. ${f(T_.both, 0)}° more washout at both tips ${mms(T_.sink_more)}; ${f(T_.both, 0)}° less ${mms(T_.sink_more_up)}, and brings the tips nearer to their stall`, 'The incidence gauges on the jig; then the rudder trim of the first hand glides']] : []),
      ...(w ? [['The propeller’s data and the motor', P.folding_propeller ? 'No data were found for the 5.5 × 3.3 in folding blades. Theirs are those that UIUC measured of two 9 in carbon folding propellers, brought to this pitch and size. The motor, with its ESC and leads, is a resistance fitted to one published static test, with another propeller' : 'UIUC’s data of this propeller; the motor, with its ESC and leads, is a resistance fitted to one published static test', `10% less thrust costs about ${f(0.1 * w.fastest.thrust * w.fastest.airspeed / (d.mass.total * 9.81), 2)} of the ${f(p.climb_rate, 2)} m/s of climb, and the height per charge nearly in proportion`, 'Pull and current at full throttle, held against a kitchen scale']] : []),
      ...(I ? [['The current that the servos draw in the glide', `None: the ${f(1e3 * I.idle, 0)} mA assumed is for the receiver and idle servos (judged)`, `Each ${f(1e3 * I.extra, 0)} mA more costs ${f(I.minutes, 1)} min of the time per charge and ${f(I.height, 0)} m of the height`, 'Measure the battery’s current with the ruddervators at the glide’s trim']] : []),
      ['The sharpest leading edge that can be built', `${f(1e3 * L.leading_edge_radius_min, 1)} mm radius (judged)`, active.some(q => q[0] === 'leading_edge_radius') ? 'The airfoil is at this limit: a blunter nose costs sink' : 'The airfoil’s nose is blunter than this', 'Sand a trial piece, and measure it'],
      ['The thinnest rib tail that can be cut', `${f(1e3 * L.rib_tail_depth_min, 1)} mm of balsa (judged)`, dc('rib_tail_depth') === undefined ? 'Every rib is this deep at its rear end, and deeper from there to the spar: a deeper end costs next to nothing' : dc('rib_tail_depth') > 0.95 ? 'The ribs are at this limit: thicker tails cost sink' : 'The ribs are thicker than this', 'Cut a tapered trial strip'],
      ['Hours', `About ${f(allHours, 0)} h for the wing, from judged minutes per task`, 'The choice of rib and riblet spacing rests on them', 'Time the first half'],
    ];
    block(el, `<h2>What each number does if it is wrong</h2><p>“Judged” marks an estimate that no source or test backs.</p>${table(['Assumption', 'Value', 'If it is wrong', 'How to find out'], what.map(q => row([q[0], ...q.slice(1).map(x => words(x))])))}<p class="meta">Each “if” flies the finished design as it is, trimmed again at its new speed of least sink. The design rests on many more judged numbers, mostly small sizes and clearances. These are the ones found to matter most.</p>`);
    extra(el, 'assumptions', 'before-methods');
    block(el, `<h2>How the numbers were made</h2><p>The airplane was optimized as a whole for least sink, half in a straight glide and half in the turn, with the wing’s shape, structure, mass, and hours in one model. The aerodynamics are AeroSandbox’s AeroBuildup with NeuralFoil, and a lifting line for the wing’s induced drag, on the wing as it bends and twists in flight. The glides, turns, climbs, and structure on this page were computed again from the finished design, by the same models (the charts of the climb by a simpler one). That checks the optimizer’s arithmetic. It does not test the models against a real airplane.</p>`);
    const site = (url, text) => `<a href="${url}">${text}</a>`;
    block(el, `<h2>Tools, data, and names</h2><p>The model is built on ${site('https://github.com/peterdsharpe/AeroSandbox', 'AeroSandbox')} and ${site('https://github.com/peterdsharpe/NeuralFoil', 'NeuralFoil')}, which was fitted to Mark Drela’s ${site('https://web.mit.edu/drela/Public/web/xfoil/', 'XFoil')}. The propeller’s data come from the ${site('https://m-selig.ae.illinois.edu/props/propDB.html', 'UIUC Propeller Data Site')}, and the thermals from Michael Allen’s updraft model (NASA, 2006). The CAD is made with ${site('https://github.com/CadQuery/cadquery', 'CadQuery')}, the charts with ${site('https://plotly.com/javascript/', 'Plotly.js')}, and the 3D view with ${site('https://threejs.org', 'three.js')}. ${site(`${REPOSITORY}/blob/master/feather/hardware.py`, 'The code')} cites the source of each part’s mass and size. Makers and products are named only to say which part was used.</p>`);
  };

  ///// For explorer/review/*.js

  // A link to one thing of a tab, by its element's id
  const atLink = (tab, id, text) => `<a href="#tab=${tab}&at=${id}">${text}</a>`;
  window.Review = { add, TABS, kit, d, P, p, pk, L, K, S, R: d.review || {}, air, table, num, words, facts, link, href, tabLink, atLink, step, buildPart, sheet, more, bars, upper, minus, list, files, whichAir, dotted, slowest, fastest, LIMIT, REPOSITORY };
})();
