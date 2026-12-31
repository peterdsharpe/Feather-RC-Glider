// The page of one design's package (make_package.py): its tabs, on the charts and tabs of explorer/app.js.
// Every number comes from the design's data; what is written here holds for any design of its construction.
'use strict';
(function () {
  const { TABS, kit } = window.Explorer;
  const { F, $, esc, ok, f, sig, pct, get, minOf, maxOf, narrow, theme, rgba, na, block, table: plainTable, row, card, axis, base, label, vline, hline, range, chart, plotDiv, line, mark, CONFIG, keys, robustness, partName, worst, memberName, memberText, series, GEOMETRIC, TASKS, constructionText, KIND_NAME, KIND_TEXT } = kit;
  const d = F.designs[F.order[0]], P = d.params, p = d.performance, pk = d.package, L = pk.limits;
  const K = keys(d), R = pk.repairs;
  const air = [['polar', 'ordinary air', 'a', 'solid'], ['polar_smooth', 'very smooth air', 'b', 'dash']].filter(q => d[q[0]]);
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
  const dc = k => worst(d.construction)[k]; // A wing member's highest demand over capacity along the span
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
  const sizedFor = weakness ? `The wing was meant for ${f(L.n_limit, 1)} g with a factor of 1.5, but ${weakness}: what that leaves is ${f(pull.limit_load, 1)} g` : `The wing is sized for flight at ${f(L.n_limit, 1)} g, with a factor of 1.5`;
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
  function more(el, title, draw) {
    const box = document.createElement('details');
    box.className = 'more';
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

  ///// The header

  // What the wing's hours leave out: [what, count, minutes each]
  const leftOut = pk.hours_left_out || [], leftOutHours = leftOut.reduce((s, q) => s + q[1] * q[2], 0) / 60;

  const allHours = p.build_hours + leftOutHours;
  const REPOSITORY = 'https://github.com/peterdsharpe/Feather-RC-Glider';
  // A folder's files as the package has them, or zipped as on the web (make_site.py)
  const cad = { assembly: 'cad/assembly.step', parts: 'cad/parts/' };
  for (const k in cad) if (files('cad').includes(`cad/${k}.zip`)) cad[k] = `cad/${k}.zip`;
  const kind = (path, what) => [what, path.endsWith('.zip') ? 'zipped' : '', pk.large[path] ? size(pk.large[path]) : ''].filter(Boolean).join(', ');
  $('#built').innerHTML = [
    `By <a href="https://peterdsharpe.github.io">Peter Sharpe</a>`, new Date(`${pk.built}T12:00`).toLocaleDateString('en-US', { dateStyle: 'long' }),
    link('drawings/drawings.pdf', `Drawings (${kind('drawings/drawings.pdf', 'PDF')})`), { wide: link(cad.assembly, `CAD (${kind(cad.assembly, 'STEP')})`) }, link('bill-of-materials.csv', 'Bill of materials (CSV)'),
    `<a href="${REPOSITORY}">Code and README on GitHub</a>`,
  ].map((q, k) => `<span${q.wide ? ' class="wide"' : ''}>${k ? ' · ' : ''}${q.wide || q}</span>`).join(''); // (Not on a phone: large, and in the 3D tab and the table of files)
  $('#foot').innerHTML = `Design ${esc(d.name)}, made by <code>make_package.py</code> of <a href="${REPOSITORY}">the repository</a> at commit ${esc(pk.commit)}. The numbers are in ${link('analysis/design.json')}, ${link('analysis/page.json')}, and the tables beside them. The page works offline; its links open the files that come with it.`;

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
    climb_rate: `climb of at least ${f(L.climb_rate_min, 1)} m/s`, total_ascent: `at least ${f(L.total_ascent_min, 0)} m per charge at full throttle`, trim_deflection: 'ruddervator throw to trim', speed_margin: 'speed stability (more up-elevator the slower it flies)', root_joint: 'the plate and glue that join the wing’s halves', wing_rib_tail_depth: 'the thinnest rib tail that can be cut (an estimate)', wing_te_strip_buckling: 'the trailing-edge strip’s buckling',
    wing_rib_cap_wrinkling: 'wrinkling of the rib caps under the film’s pull', airfoil_top_convex: 'an airfoil top without a hollow', wing_chords_concave: 'a chord that never grows outward and is concave along the span',
    airfoil_surfaces_apart: 'an airfoil whose surfaces do not cross', tail_reversal: 'reversal of the ruddervators', tail_divergence: 'divergence of the tail’s panels', tail_roll: 'the tail rolling the boom over', vtail_adapter_bearing: 'the tail adapter’s sockets', battery_current: 'the battery’s current', climb_current: 'the ESC’s current', pod_clearance: 'the pod ending ahead of the wing',
    wing_dbox_shear_buckling: 'shear buckling of the D-box', wing_caps_fit: 'room for the web between the spar caps', wing_cap_buckling_on_web: 'buckling of the spar caps', wing_cap_compressive_strength: 'strength of the spar caps', vtail_sheet_strength: 'strength of the tail’s panels', aft_flex_in_range: 'flex of the wing’s aft section', wing_chords: 'the chords’ bounds',
    spiral: `a bank left alone doubling no faster than in ${f(L.spiral_time_to_double_min, 0)} s`, dutch_roll: `the Dutch roll’s damping (a ratio of at least ${L.dutch_roll_damping_min})`,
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
  // What the root joint's plate and glue need at the ultimate load, against what is assumed of them
  const jointNeeds = j => [['the plate', j.plate_strength, j.plate_margin, j.plate_asked, 0], ['the glue', j.bond_strength, j.bond_margin, j.bond_asked, 1]].sort((a, b) => a[2] / a[3] - b[2] / b[3])
    .map(([what, holds, margin, asked, n]) => `${what} needs ${f(holds / margin / 1e6, n)} MPa, and ${f(holds / 1e6, 0)} is assumed${margin < 1 ? ' <span class="bad">(too weak)</span>' : margin < 0.995 * asked ? ` <span class="bad">(less than the ${f(asked, 2)} times asked)</span>` : ''}`).join('; ');
  // The wing's twisting off [m/s] if a number under it is wrong, against the speed required
  const falls = V => `${f(V, 1)} m/s${V < p.dive_speed ? `, <span class="bad">under the dive speed itself</span>` : V < required ? `, short of the ${f(required, 1)} required` : ''}`;
  const dboxShare = dc('dbox_shear_buckling'), dboxBends = dc('dbox_buckling_1g'), softShare = get(pk, 'soft_balsa', 'share') || 0.75;
  const DBOX = ok(dboxShare) ? `At ${f(p.dive_speed, 1)} m/s its balsa sheet carries ${f(100 * dboxShare, 0)}% of the twisting load at which it buckles. No factor of safety is in that, and it takes balsa’s nominal stiffness: sheet ${f(100 * (1 - softShare), 0)}% softer would make it about ${f(100 * dboxShare / softShare, 0)}%.${ok(dboxBends) ? ` In a pull-up the sheet on top buckles at about ${f(1 / dboxBends, 1)} g. The spar’s caps still carry the bending then, but the sheet no longer gives the wing all of its stiffness in twist: whether the wing would twist off in a fast pull-up is not known.` : ''}` : '';
  const atRisk = () => {
    const j = pk.joint, step = whatIf('Drag of the open bottom'), heavy = whatIf('All-up mass +5')[0];
    const div = ok(ae.divergence_speed) ? ae.divergence_speed : null, s = pk.linkage, soft = pk.soft_balsa, twice = whatIf('A wing twice')[0], cut = cricut();
    return [
      s ? `<b>The servos’ push and stroke.</b> Receiver, speed controller, and servos are one unit, the “brick”. Each ruddervator’s servo moves it by a pushrod, over ${f(s.needed_stroke, 1)} mm, and must lift ${f(10 * Math.ceil(s.test / 10), 0)} g: ${SERVO}. What the brick’s servos give is not published. Test it before you build the wing (${servoTest}).` : '',
      j ? `<b>The wing’s root joint.</b> The two halves meet on a ${f(j.thickness, 1)} mm carbon plate glued between the spar caps. At the ultimate load times ${f(j.fitting_factor, 2)}, the factor for a fitting, ${jointNeeds(j)}. What is assumed is judged, with no test behind it. Load a trial joint until it breaks first (${jointTest}).` : '',
      cut.small ? `<b>Cutting the ribs.</b> ${f(cut.small, 0)} of the ${f(cut.all, 0)} pieces on the ribs’ mat are narrower than 0.75 in, the least that Cricut advises for its knife blade${cut.thin ? '; nor does it list the 1/64 in balsa of the D-box' : ''}. So a trial cut comes first (${trialCut}).` : '',
      `<b>Flutter of the V-tail</b> on its tape hinges is not computed. Fly the first dives in small steps of speed.`,
      `<b>Landing loads</b> are mostly not computed. ${sizedFor}. Only the wing’s mount is sized for a landing, on loads set by judgment.`,
      pk.handling ? `<b>Handling.</b> ${pk.handling.tip <= 1e3 * K.mass ? `The airplane’s own weight on one wing tip breaks the outer spar: it takes ${f(pk.handling.tip, 0)} g there, and the airplane weighs ${f(1e3 * K.mass, 0)}` : `${f(pk.handling.tip, 0)} g on a wing tip breaks the outer spar`}. ${tabLink('repairs', 'Repairs')} has what each part takes from a hand.` : '',
      heat() ? `<b>The motor’s heat</b> is not computed. The ${f(p.total_ascent, 0)} m per charge at full throttle would run it for ${f(10 * Math.round(motorRun / 10), 0)} s in all, at ${f(p.climb_current, 1)} A, with ${f(heat().heat, 1)} W of heat in the motor, the ESC, and the leads. The one published test of this motor ran at 2.8 A, and does not say for how long.` : '',
      DBOX ? `<b>The D-box,</b> the closed nose of the wing, in a dive and in a pull-up. ${DBOX}` : '',
      div != null ? `<b>Twisting off in a dive.</b> The wing should hold to ${f(required, 1)} m/s (${f(L.aeroelastic_margin, 1)} times the dive speed). The vortex-lattice check puts its divergence at ${div < required ? `<span class="bad">${f(div, 1)} m/s, ${f(100 * (1 - div / required), 1)}% short</span>` : `${f(div, 1)} m/s`}${soft ? `, by balsa’s nominal stiffness: with sheet ${f(100 * (1 - soft.share), 0)}% softer it is ${falls(soft.divergence_speed)}` : ''}${pk.lift_ahead ? `; with the wing’s lift ${pct(pk.lift_ahead.by, 0)}% of the chord farther forward, ${falls(pk.lift_ahead.divergence_speed)}` : ''}.${soft ? ` So measure the closed D-box in twist (${boxTest}), and lower the speed never to exceed if it is soft.` : ''}` : '',
      tightest ? `<b>The film’s tension</b> is assumed, ${f(pk.film_limits.assumed / 1e6, 1)} MPa. At ${f(tightest[1] / 1e6, 1)} ${tightest[1] > pk.film_limits.assumed ? 'it reaches' : '<span class="bad">it is already past</span>'} the first limit on the frame: ${FILM[tightest[0]]}. Shrink some film on a small frame first, and see how far it bends a strip (${tabLink('assumptions', 'Assumptions')}).` : '',
      openBottom && step.length > 1 ? `<b>The open bottom’s drag</b> is an estimate; no measurement was found. Over our estimate of that drag alone, the least sink is ${f(minOf(step.map(q => q[2])), 3)} to ${f(maxOf(step.map(q => q[2])), 3)} m/s. What the open bottom does to the lift, the pitching moment, and the stall was not varied: the airfoil model has no step in it.` : '',
      heavy ? `<b>Weight.</b> The masses of the parts to be built are computed. 5 g over the estimate costs ${f(1e3 * (heavy[2] - sinkOf('polar')), 0)} mm/s of sink.${twice ? ` Such sums run light: one weighed wing of this size came out at twice its parts’ sum. That would cost ${f(1e3 * (twice[2] - sinkOf('polar')), 0)} mm/s.` : ''}` : '',
    ].filter(Boolean);
  };
  // The film's limits (make_package.film_limits) in words, and the first that more tension reaches
  const FILM = {
    rib_cap_wrinkling: 'the rib caps have less than a factor of 1.5 before they wrinkle in the fastest dive', rib_cap_wrinkling_limit: 'the rib caps wrinkle in the fastest dive', te_strip_tipping: 'the trailing-edge strip has less than a factor of 1.5 before it tips over and warps between ribs',
    te_strip_buckling: 'the trailing-edge strip buckles in the wing’s own bending', te_strip_strength: 'the trailing-edge strip breaks between ribs',
  };
  const tightest = get(pk, 'film_limits') ? pk.film_limits.limits.filter(q => FILM[q[0]] && q[1]).sort((a, b) => a[1] - b[1])[0] : null;
  // From here to the first dives, in the build sequence's order
  const doNext = () => [
    pk.linkage ? `<b>The servos’ push and stroke,</b> before anything is built: hang the weight on each servo’s arm (${servoTest}).` : '',
    cricut().small ? `<b>A trial cut</b> of the smallest pieces on the Cricut (${trialCut}).` : '',
    `<b>Trial pieces,</b> in spare stock: a leading edge sanded to ${f(1e3 * L.leading_edge_radius_min, 1)} mm radius, a rib tail cut to ${f(1e3 * L.rib_tail_depth_min, 1)} mm, ${pk.film_limits ? `film shrunk on a small frame (${tabLink('assumptions', 'Assumptions')}), ` : ''}and the printed box that shows the LW-PLA’s density (${tabLink('drawings', 'the drawings’ notes')}).`,
    pk.joint ? `<b>A trial root joint,</b> loaded until it breaks. ${jointTest} has the weights.` : '',
    `<b>The wing.</b> Weigh the parts against ${link('bill-of-materials.csv', 'the bill of materials')}: the small ones (ribs, riblets, web pieces) all of a kind together, as one alone is under what a 0.01 g scale can tell. Proof-load the joint before you cover it.`,
    part(/^Linkage/) < part(/^Balance/) ? `<b>The pod, the boom, the tail, and the linkage</b> (parts ${part(/^Pod/)}, ${part(/^Tail/)}, and ${part(/^Linkage/)}).` : `<b>The pod, the boom, and the tail</b> (parts ${part(/^Pod/)} and ${part(/^Tail/)}).`,
    `<b>Weigh and balance:</b> CG ${cg} behind the wing root’s leading edge, before the wing’s mount is glued (part ${part(/^Balance/)}).${part(/^Linkage/) > part(/^Balance/) ? ' Then the linkage.' : ''}`,
    `<b>A hand glide</b>${part(/first flight/i) ? ` (${buildPart(/first flight/i)})` : ''}. Time glides in calm air, early in the morning: about ${f(sinkOf('polar'), 2)} m/s is the prediction in ordinary air${ok(sinkOf('polar_smooth')) ? `, ${f(sinkOf('polar_smooth'), 2)} m/s if that air is very smooth` : ''}.`,
    heat() ? `<b>The motor,</b> in climbs of about 10 s at first (a guess), at ${f(gentle.throttle, 0)}% throttle: then feel the motor and the ESC. That makes ${f(heat('cheapest').heat, 1)} W of heat in the motor, the ESC, and the leads; full throttle makes ${f(heat().heat, 1)} W. How hot either makes them is not computed, so make the climbs longer, and the throttle higher, only as long as they stay cool enough to hold.` : '<b>The motor,</b> in short climbs at first.',
    `<b>First dives,</b> in small steps of speed and within the limits below.`,
  ].filter(Boolean);
  // The limit load, and which part sets it
  const limitLoad = `${f(pull.limit_load, 1)} g${weakness ? `, all that the weakest part leaves of the ${f(L.n_limit, 1)} g meant: ${weakness}` : pull.members.length ? ` that it is sized for. The parts nearest their limits at 1.5 times that: ${list(pull.members.slice(0, 2).map(q => `${q.name} (${f(100 * q.share, 0)}%)`))}` : ''}`;
  const flyingLimits = () => [
    `<b>First flights: no faster than ${f(checked, 1)} m/s</b> (${times(checked)}). That is the fastest glide that the optimizer checked.`,
    `<b>Never faster than ${f(p.dive_speed, 1)} m/s,</b> the dive speed (${times(p.dive_speed)}). The structure was sized for it, but no glide that fast was computed. ${lastGlide[0] ? `The fastest on this page is at ${f(lastGlide[0], 1)} m/s, where NeuralFoil’s confidence is down to ${f(lastGlide[1], 2)} (1 is best, at least ${L.confidence_min} was asked), and ` : ''}${lastGlide[0] ? 'the' : 'The'} wing’s twist at the dive speed is no forecast. Take the speeds between as unknown.`,
    ok(maneuvering) ? `<b>Above ${f(maneuvering, 1)} m/s, don’t pull full up elevator</b> (${times(maneuvering)}). It can load the wing past the ${limitLoad}. Slower than that, the wing stalls first.` : '',
    ok(K.stall) ? `<b>Stall</b> at ${f(K.stall, 2)} m/s, straight ahead in ordinary air.` : '',
    turnStall ? `<b>In a ${f(L.turn_bank_angle, 0)}° turn the stall begins at about ${f(turnStall.speed, 1)} m/s,</b> on the ${turnStall.half} wing, ${f(100 * turnStall.eta, 0)}% of the way to its tip. The turn on this page flies at ${f(p.turn_speed, 2)} m/s.` : '',
    ok(K.stall) ? `<b>The real stall</b> probably comes at a higher speed than computed, and farther out: NeuralFoil overstates the most lift at such low Reynolds numbers, and more so the lower they are, as toward the tips${turnStall && turnStall.half === 'inner' ? ' and on the slow inner wing' : ''}.` : '',
    slowMotions(),
    `<b>CG</b> ${cg} behind the wing root’s leading edge${ok(leastMargin) ? `. The least static margin, ${pct(leastMargin)}%, is ${f(1e3 * leastMargin * p.wing_mac, 0)} mm of CG` : ''}.`,
  ].filter(Boolean);
  // The slow motions that grow by themselves at the speeds it was designed for (make_package.slow_modes), in one line for the pilot
  const slowMotions = () => {
    const SEE = { spiral: 'a bank left alone steepens', phugoid: 'a slow swoop, up and down, builds up', divergence: 'the nose leaves its trim, up or down' };
    const by = {}; // Of both airs together, as the pilot cannot tell which it is
    air.forEach(([k]) => (get(pk, 'slow_modes', 'air', k, 'grows') || []).filter(q => !q.below).forEach(q => { (by[q.mode] = by[q.mode] || []).push(q); }));
    const said = Object.entries(by).map(([mode, q]) => {
      const V = [...new Set(q.flatMap(x => x.speeds).sort((a, b) => a - b).map(v => f(v, 1)))], fast = Math.min(...q.map(x => x.time_to_double));
      const wander = mode !== 'divergence' ? '' : q.every(x => ok(x.wander)) ? `, and stops by itself about ${f(Math.max(...q.map(x => x.wander)), 1)}° away` : ', and may not come back';
      return `<li>${SEE[mode]}: at ${list(V)} m/s, doubling in ${fast < 10 ? f(fast, 1) : f(fast, 0)} s${V.length > 1 ? ' at worst' : ''}${wander}</li>`;
    });
    return said.length ? `<b>Do not let go of the sticks for long.</b> At some speeds, by the computed model, a slow motion grows by itself:<ul class="plain">${said.join('')}</ul>Correct it as it starts, with small inputs: the bank with the rudder, the pitch with the elevator (${tabLink('steady', 'Stability')}).` : '';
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
  TABS.summary = el => {
    const ms = get(d, 'polar', 'min_sink') || {}, sm = get(d, 'polar_smooth', 'min_sink'), bg = get(d, 'polar', 'best_glide') || {};
    const flight = K.flight;
    block(el, `<div class="cards">
      ${card('Least sink, ordinary air', f(ms.sink_rate ?? p.sink_rate, 2), 'm/s', `at ${f(ms.speed ?? p.speed, 1)} m/s, by an airfoil model whose error is not known`)}
      ${sm ? card('Least sink, very smooth air', f(sm.sink_rate, 2), 'm/s', `at ${f(sm.speed, 1)} m/s`) : ''}
      ${card(`Sink in a ${f(L.turn_bank_angle, 0)}° turn`, f(p.turn_sink_rate, 2), 'm/s', `radius ${f(p.turn_radius, 1)} m, at ${f(p.turn_speed, 2)} m/s`)}
      ${card('Best glide', f(bg.LD ?? p.LD, 1), ': 1', ok(bg.speed) ? `at ${f(bg.speed, 2)} m/s` : '')}
      ${card('All-up mass', f(1e3 * K.mass, 1), 'g', 'with the growth to expect for glue and joints')}
      ${card('Span', f(tipToTip, 2), 'm', `from tip to tip; ${f(p.span, 2)} m along the wing`)}
      ${card('Climb per charge', f(gentle ? gentle.height : p.total_ascent, 0), 'm', gentle ? `at ${f(gentle.throttle, 0)}% throttle, on ${f(p.battery_capacity / 3.6, 0)} mAh; ${f(p.total_ascent, 0)} m at full throttle, if the motor stands it` : 'at full throttle')}
      ${flight ? card('Time per charge', f(flight[1], 0), 'min', `in the same flight: ${f(gentle.climbs, 1)} climbs to ${f(gentle.each, 0)} m at ${f(gentle.throttle, 0)}% throttle, in still air`) : ''}
      ${card('Hands-on hours', f(allHours, 0), 'h', 'for the wing, both halves; the tail, pod, and prints are not estimated')}
    </div>`);
    if (sizes()) block(el, sizes());
    block(el, `<div class="two"><div class="top">${topView()}</div><div class="text"><p>${constructionText(d).replace(/^<b>.*?<\/b>/, `<b>Wing, ${KIND_TEXT[P.wing_construction]}:</b>`)}</p>
      <p><b>Tail and control:</b> a V-tail whose two ruddervators do all the steering; the wing has no control surfaces. Each has a carbon pushrod to its servo.</p>
      <p><b>Power:</b> a ${f(p.battery_capacity / 3.6, 0)} mAh single cell and an EX1103 motor${P.folding_propeller ? ' with a folding propeller, which lies along the pod in the glide' : ''}.</p>
      <p><b>Electronics:</b> ${esc((pk.bom.find(r => r.parts === 'brick') || {}).stock || 'a receiver, a speed controller, and two servos')}.</p>
      <p><b>Cost:</b> not known. No prices were collected; ${tabLink('build', 'Build')} lists the stock to buy.</p>
      <p>${tabLink('shape', 'See it in 3D')} · ${tabLink('build', 'how to build it')} · ${tabLink('drawings', `all ${pk.sheets.length} drawings`)}</p></div></div>`);
    block(el, `<h2>What is not proven yet</h2><ul class="plain">${atRisk().map(q => `<li>${q}</li>`).join('')}</ul><p>${tabLink('assumptions', 'All the assumptions that matter, and what was not checked')}</p>`);
    block(el, `<h2>If you build it, in this order</h2><ol class="steps">${doNext().map(q => `<li>${q}</li>`).join('')}</ol>`);
    block(el, `<h2>Flying limits</h2><ul class="plain">${flyingLimits().map(q => `<li>${q}</li>`).join('')}</ul><p class="meta">All computed. Nothing on board measures airspeed, so keep well clear of these speeds.</p>`);
    const limit = k => LIMIT[k] || `the wing’s ${memberName(k.replace(/^wing_|_at_cap_ends$/g, ''))}`, sized = active.filter(q => q[1] !== null), plain = active.filter(q => q[1] === null);
    if (sized.length) block(el, `<h2>What holds the sink rate up</h2><p>The limits that the optimizer pushed against, and what easing each by a tenth of itself would gain, in the mean of the sink in still air and in the turn, all else re-optimized. By its own slopes at the optimum, so roughly.</p>${table(['Limit', num('Gain [mm/s]')], sized.slice(0, 8).map(([k, g]) => row([upper(limit(k)), f(1e3 * g, 1)])))}${plain.length ? `<p>It also pushed against ${list(plain.map(([k]) => limit(k)))}, of which no tenth can be taken.</p>` : ''}`);
    if (otherWings()) block(el, otherWings());
    // A folder opens as a list only from a disk; on the web its files are in the tab that is about them, or here
    const local = location.protocol === 'file:', about = { drawings: 'drawings', cut: 'build', print: 'build', templates: 'build', jig: 'build', hotwire: 'build' };
    const where = k => (!pk.files[k] || local ? link(k + (pk.files[k] ? '/' : ''), k) : about[k] ? tabLink(about[k], k) : k);
    const listed = k => (local || !pk.files[k] || about[k] ? '' : `<br>${files(k).map(q => link(q, `${q.slice(k.length + 1)}${pk.large[q] ? ` (${size(pk.large[q])})` : ''}`)).join(' · ')}`);
    block(el, `<h2>The files</h2>${pk.zip ? `<p><a href="${REPOSITORY}/releases/latest/download/${pk.zip}">All of it as one zip</a> (about ${size(Object.values(pk.bytes).reduce((a, n) => a + n, 0))} once unzipped): this page, which then works offline, and every file below.</p>` : ''}${table(['Where', 'What', num('Files'), num('Size')], Object.entries(pk.folders).filter(([k]) => k !== 'index.html').map(([k, v]) => row([where(k), words(esc(v) + listed(k)), pk.files[k] ? String(pk.files[k].length) : '1', pk.bytes[k] ? size(pk.bytes[k]) : '']))) }`);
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
    return banks.length ? ` It marks the turn${banks.length > 1 ? 's' : ''} at ${list(banks.map(b => `${f(b, 0)}°`))} of bank, whose elevator and rudder together need more than the ruddervators’ ${f(L.ruddervator_travel, 0)}°: the airplane cannot fly ${banks.length > 1 ? 'those' : 'that'}.` : '';
  };
  // The same bank in turn.csv, which flies its own speed of least sink with no limit on the sideslip
  const turnNote = () => {
    const c = get(d, 'circling', 'midday'), i = c ? c.bank_angle.indexOf(L.turn_bank_angle) : -1;
    if (i < 0 || !ok(c.sideslip[i])) return '';
    return `<p class="meta">${link('analysis/turn.csv')} gives ${f(Math.abs(c.sideslip[i]), 1)}° of sideslip at this bank. The model is the same; the speed is not: the table flies at the speed of least sink, ${f(c.speed[i], 3)} m/s, with no limit on sideslip, and the optimizer at ${f(p.turn_speed, 3)} m/s to stay within ${f(L.turn_sideslip_max, 0)}°. In this turn the sideslip changes that fast with speed.${tooSteep()}</p>`;
  };
  TABS.performance = el => {
    const t = theme();
    const color = c => (c === 'a' ? t.a : t.b);
    block(el, `<h2>Straight glides</h2>`, div => {
      if (!air.length) { div.insertAdjacentHTML('beforeend', na(d, 'polar', 'The glides')); return; }
      const mk = (title, key, extra) => ({
        title, ...(extra || {}),
        traces: [...air.map(([k, n, c, dash]) => line(d[k].speed, d[k][key], color(c), { name: n, line: { color: color(c), width: 2.3, dash }, hovertemplate: `${n}: %{y:.3f} at %{x:.2f} m/s<extra></extra>` })), ...((extra || {}).traces || [])],
        labels: narrow() && key !== 'sink_rate' ? [] : air.map(([k, n, c]) => ({ xs: d[k].speed, ys: d[k][key], text: n, color: color(c) })),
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
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panelPx: narrow() ? 190 : 230, x: { range: [0.96 * minOf(air.map(([k]) => d[k].speed)), vmax] }, mr: narrow() ? 20 : 135, panels: [
        mk(`Sink rate [m/s]${doubtful.length ? '; shaded: the airfoil model is unsure' : ''}`, 'sink_rate', { traces: [...pts, ...mins], y: { range: inside('sink_rate') }, h: 1.3 }),
        mk(`Glide ratio L/D [–]; dotted: at least ${f(L.LD_min, 0)}`, 'LD', { y: { range: inside('LD') }, shapes: [hline(L.LD_min, t.ctx)], }),
        mk(`Elevator to trim, trailing edge down [deg]${maxOf(inside('elevator')) >= T ? `; dotted: at most ${f(T, 0)}` : ''}`, 'elevator', { y: { range: inside('elevator') }, ...(maxOf(inside('elevator')) >= T ? { shapes: [hline(T, t.ctx)] } : {}) }),
      ].map(shaded) });
      const overTrim = air.map(([k, n]) => {
        const over = d[k].speed.map((V, i) => [V, d[k].elevator[i]]).filter(([V, e]) => ok(e) && e > T && V <= vmax);
        return over.length ? `<p>In ${n} the glide needs more than the ${f(T, 0)}° of elevator at ${f(over[0][0], 1)}${over.length > 1 ? ` to ${f(over[over.length - 1][0], 1)}` : ''} m/s: up to ${f(maxOf(over.map(q => q[1])), 1)}°. ${k === 'polar' ? 'The optimizer held the limit only at the speeds it checked.' : 'The optimizer held that limit in ordinary air only.'} The ruddervators move ±${f(L.ruddervator_travel, 0)}°, so it can still be flown.</p>` : '';
      }).join('');
      const rows = air.map(([k, n, c]) => {
        const q = d[k], r = robustness(q);
        return row([`<span style="color:${color(c)}">${nowrap(upper(n))}</span>`, `${f(q.min_sink.sink_rate, 3)} at ${f(q.min_sink.speed, 2)}`, r ? `${f(r.b10.V[0], 2)}–${f(r.b10.V[1], 2)}` : '—', `${f(q.best_glide.LD, 1)} at ${f(q.best_glide.speed, 2)}`, r && r.ld6 ? `${f(r.ld6.V[0], 1)}–${f(r.ld6.V[1], 1)}` : '—', f(q.stall.speed, 2)]);
      });
      div.insertAdjacentHTML('beforeend', table(['Air', num('Least sink, at speed [m/s]'), num('Speeds within 10% of it [m/s]'), num('Best L/D, at speed [m/s]'), num(`Speeds with L/D ≥ ${f(L.LD_min, 0)} [m/s]`), num('Stall speed [m/s]')], rows) +
        `<p class="meta">Trimmed by the elevator, at sea level, motor off. Ordinary and very smooth air are NeuralFoil’s n<sub>crit</sub> ${f(d[air[0][0]].n_crit ?? 9, 0)} and ${f(L.smooth_n_crit, 0)}: how long the boundary layer stays laminar. Open circles: the optimizer’s own trims. Shaded in each air’s color: NeuralFoil’s confidence is under ${f(L.confidence_min, 1)} (1 is best), so take those speeds as rough. A steep step in the elevator curve is where a laminar bubble moves on the wing.</p>${overTrim}`);
    });
    block(el, `<h2>Thermalling turn, ${f(L.turn_bank_angle, 0)}° of bank</h2><div class="cards">
      ${card('Sink', f(p.turn_sink_rate, 3), 'm/s', `L/D ${f(p.turn_LD, 1)}`)}${card('Radius', f(p.turn_radius, 1), 'm', `at ${f(p.turn_speed, 2)} m/s`)}
      ${card('Ruddervators', `${f(Math.abs(p.turn_elevator) + Math.abs(p.turn_rudder), 1)}`, 'deg', `elevator plus rudder, of ±${f(L.ruddervator_travel, 0)}° of travel`)}
      ${card('Sideslip', f(Math.abs(p.turn_sideslip), 1), 'deg', `${f(L.turn_sideslip_max, 0)}° allowed: with no ailerons, sideslip holds the bank`)}</div>${turnNote()}`);
    const thermals = [['A weak morning thermal', get(d, 'circling', 'early_morning')], ['A weak midday thermal', get(d, 'circling', 'midday')]].filter(q => ok(get(q[1], 'best', 'climb_rate')));
    if (thermals.length) block(el, `<h2>Climb in a thermal</h2><div class="cards">${thermals.map(([name, q]) => card(name, f(q.best.climb_rate, 2), 'm/s', `circling at ${f(q.best.bank_angle, 0)}° of bank, where the air rises at ${f(q.best.updraft, 2)} m/s and the airplane sinks at ${f(q.best.sink_rate, 2)}`)).join('')}</div>
      <p class="meta">Assumed: Allen’s model of a thermal, ${f(thermals[0][1].thermal.z, 0)} m up, circled about its center, where the air rises at ${thermals.map(([, q]) => f(q.thermal.w_peak, 2)).join(' and ')} m/s. Each at its best bank, not the ${f(L.turn_bank_angle, 0)}° above.</p>`);
    const w = d.power;
    block(el, '<h2>Climb on the motor</h2>', div => {
      if (!w) { div.insertAdjacentHTML('beforeend', na(d, 'power', 'The climb')); return; }
      div.insertAdjacentHTML('beforeend', `<div class="cards">
        ${card('Fastest climb', f(p.climb_rate, 2), 'm/s', `full throttle at ${f(p.climb_speed, 1)} m/s, ${f(p.climb_current, 1)} A; the charts below, by a simpler model, give ${f(w.fastest.climb_rate, 2)}`)}
        ${card('Height per charge', f(gentle.height, 0), 'm', `at ${f(gentle.throttle, 0)}% throttle, each climb with its glide down`)}
        ${card('The same, full throttle', f(p.total_ascent, 0), 'm', `if the motor stands ${f(10 * Math.round(motorRun / 10), 0)} s of it in all: its heat is not computed`)}
        ${card('Time per charge', f(w.mission_cheapest.flight_time[1] / 60, 0), 'min', `in still air, climbing to ${f(w.mission_cheapest.heights[1], 0)} m at ${f(100 * w.cheapest.throttle, 0)}% throttle and gliding down`)}
        ${card('Climbs per charge', f(w.mission_cheapest.climbs[1], 1), '', `to ${f(w.mission_cheapest.heights[1], 0)} m, the same way`)}</div>`);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Both climbs use this airplane’s own propeller${P.folding_propeller ? ' (the 5.5 × 3.3 in folder)' : ''}. The simpler model flies the wing as built, not as the air twists it, and takes its induced drag from AeroBuildup, not from a lifting line. The time and the climbs per charge are by the simpler model.</p>`);
    });
    more(el, 'More: lift curve, turns at every bank, airfoil polars, span loads', box => TABS.aero(box, d));
    more(el, 'More: climb at every throttle, and the power budget', box => TABS.power(box, d));
  };

  ///// Stability

  // How it handles at the glides at which the optimizer held its modes (make_explorer.held_glides), and what a pilot would feel of it
  const handling = () => {
    const q = d.stability_at_glides;
    if (!q) return '';
    const t2 = s => { const x = Math.LN2 / Math.abs(s); return !ok(s) ? '—' : x > L.spiral_time_to_double_min ? 'about neutral' : `${s > 0 ? '<span class="bad">doubles</span>' : 'halves'} in ${f(x, x < 1 ? 2 : 1)} s`; };
    const rows = q.speed.map((V, i) => row([`${f(V, 2)} m/s${Math.abs(V / p.speed - 1) < 1e-6 ? ' (least sink)' : ''}`, t2(q.dutch_roll_eigenvalue[i]), f(q.dutch_roll_damping[i], 2), t2(q.spiral_eigenvalue[i]), t2(q.phugoid_eigenvalue[i]), minus(100 * q.speed_margin[i], 1)]));
    const worstOf = (key, sign = 1) => q[key].reduce((a, v, i) => (ok(v) && (a < 0 || sign * v > sign * q[key][a]) ? i : a), -1);
    const wag = q.dutch_roll_damping[worstOf('dutch_roll_damping', -1)], left = wag >= 1 ? 0 : Math.exp(-2 * Math.PI * wag / Math.sqrt(1 - wag * wag)); // Of a swing, one swing later
    const slowly = (key, what, grows = 'grows') => { const i = worstOf(key), s = q[key][i], x = Math.LN2 / Math.abs(s); return x > L.spiral_time_to_double_min ? `${what} stays about as it is` : s > 0 ? `${what} ${grows}, doubling in ${f(x, 1)} s at ${f(q.speed[i], 1)} m/s, and has to be stopped` : `${what} fades by itself, by half in ${f(x, 1)} s at the slowest (${f(q.speed[i], 1)} m/s)`; };
    const loose = worstOf('speed_margin', -1);
    return `<h2>How it would handle</h2><p>To the pilot: a wag of the tail ${wag <= 0 ? 'grows' : left < 0.1 ? 'is gone within one swing' : `is down to ${f(100 * left, 0)}% after one swing`}; ${slowly('spiral_eigenvalue', 'a bank left alone', 'steepens')}; ${slowly('phugoid_eigenvalue', 'a slow swoop')}; and it holds its speed most loosely near ${f(q.speed[loose], 1)} m/s.</p>` +
      table(['Glide', num('Dutch roll'), num('Its damping ratio [–]'), num('Spiral'), num('Slow pitch motion'), num('Speed stability [%]')], rows) +
      `<p class="meta">In ordinary air, controls held, at the glides at which the optimizer held its limits. Times are for a disturbance to halve or double. The Dutch roll is a wagging in yaw and roll, the spiral a bank that rights itself or steepens, and the slow pitch motion a swoop that trades height for speed. Gusts, and how fast the pilot and the servos react, are not in it.</p>`;
  };
  TABS.steady = el => {
    const t = theme();
    block(el, '<h2>Stability at every speed</h2>', div => {
      if (!d.stability_over_speed) { div.insertAdjacentHTML('beforeend', na(d, 'stability_over_speed', 'The stability over speed')); return; }
      const color = c => (c === 'a' ? t.a : t.b);
      const vmax = fastest;
      const have = air.filter(([k]) => S[k]);
      const mk = (title, key, scale, extra) => ({
        title, ...(extra || {}),
        traces: have.map(([k, n, c, dash]) => line(S[k].speed, S[k][key].map(v => (ok(v) ? scale * v : null)), color(c), { name: n, mode: 'lines+markers', marker: { size: 4, color: color(c) }, line: { color: color(c), width: 2.2, dash }, hovertemplate: `${n}: %{y:.3g} at %{x:.2f} m/s<extra></extra>` })),
        labels: narrow() && key !== 'static_margin' ? [] : have.map(([k, n, c]) => ({ xs: S[k].speed, ys: S[k][key].map(v => (ok(v) ? scale * v : null)), text: n, color: color(c) })),
      });
      const inside = (key, scale, also) => range(have.map(([k]) => S[k][key].map((v, i) => (S[k].speed[i] <= vmax && ok(v) ? scale * v : null))).concat(also), 0.08);
      const damped = (title, key, floor) => mk(floor ? `${title}; dotted: at least ${floor}` : title, key, 1, { y: { range: inside(key, 1, [0, floor ?? 0]) }, shapes: [hline(0, t.ctx, 'solid'), ...(floor ? [hline(floor, t.ctx)] : [])] });
      // The slow motions (make_package.slow_modes)
      const slow = get(pk, 'slow_modes', 'air') || {}, neutral = get(pk, 'slow_modes', 'neutral_time');
      const MODE = {
        spiral: ['The spiral', 'a bank left alone steepens'], phugoid: ['The phugoid', 'a slow swoop, up and down, builds up'],
        divergence: ['A divergence in pitch', 'the nose leaves its trim, up or down, in place of the phugoid'],
      };
      const doubles = q => `doubling in ${f(q.time_to_double, q.time_to_double < 10 ? 1 : 0)} s`;
      const growing = air.flatMap(([k, n]) => ((slow[k] || {}).grows || []).filter(q => !q.below).map(q =>
        `<li><b>${MODE[q.mode][0]}</b> in ${n} at ${q.speeds.map(V => f(V, 2)).join(', ')} m/s: ${MODE[q.mode][1]}, ${doubles(q)}${q.speeds.length > 1 ? ' at the worst' : ''}.${q.mode !== 'divergence' ? '' : ok(q.wander) ? ` It does not go far: the computed pitching moment balances again at most ${f(q.wander, 1)}° away, controls held. The cause is a narrow step in the computed lift of the wing, where its airfoils’ laminar flow gives way.` : ' No new balance was found within 2° of the trim.'}</li>`)).join('');
      // What each does at each air's speed of least sink
      const SAY = { 'dies out': 'dies out by itself', neutral: `is about neutral (over ${f(neutral, 0)} s to double or halve)`, grows: 'grows' };
      const calm = air.filter(([k]) => get(slow, k, 'at_min_sink')).map(([k, n]) => {
        const q = slow[k].at_min_sink, m = Object.entries(q.modes), same = m.every(x => x[1] === m[0][1]);
        const name = x => MODE[x][0].replace(/^./, c => c.toLowerCase());
        return `At the speed of least sink in ${n}, ${f(q.speed, 2)} m/s, ${same ? `${list(m.map(x => name(x[0])))} ${{ 'dies out': 'both die out by themselves', neutral: `are both about neutral (over ${f(neutral, 0)} s to double or halve)`, grows: 'both grow' }[m[0][1]]}` : list(m.map(x => `${name(x[0])} ${SAY[x[1]]}`))}.`;
      }).join(' ');
      // Slower than the design's slowest speed, which the figures above leave out
      const slower = air.map(([k, n]) => {
        const q = ((slow[k] || {}).grows || []).filter(x => x.below), V = [...new Set(q.map(x => x.speed))];
        return V.map(v => `at ${f(v, 2)} m/s in ${n}, ${f(100 * (v / d[k].stall.speed - 1), 0)}% above the stall, ${list(q.filter(x => x.speed === v).map(x => `${MODE[x.mode][0].replace(/^./, c => c.toLowerCase())} grows, ${doubles(x)}`))}`);
      }).flat();
      const below = slower.length ? `<p>All of this leaves out the speeds under ${f(slowest, 2)} m/s, the slowest that the airplane was designed for. There, close to the stall, it is worse: ${slower.join('; ')}.</p>` : '';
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
      const under = (key, held) => { const q = dips(key, held); return ` The optimizer held ${pct(held, 0)}% ${key === 'speed_margin' ? 'on the whole from each of its speeds to the next' : 'at each of its speeds'}, in ordinary air. ${q.length ? `It is less than that ${stretches(q)}.` : 'It is nowhere less between them, nor in very smooth air.'}`; };
      const weakest = `<p>${leastMargins.length ? `${named('The least static margin', leastMargins)}.${under('static_margin', L.static_margin_min)}` : ''}</p><p>${speedy.length ? `${named('The least speed stability', speedy)}.${under('speed_margin', L.speed_margin_min)} Where it is low, the airplane is slow to come back to its trimmed speed, and a little elevator changes the speed a lot.` : ''}</p>`;
      // What is good, only as far as it is
      const good = [
        leastMargins.every(q => q[1] > 0) && speedy.every(q => q[1] > 0) ? 'the static margin and the speed stability are above zero at every speed it was designed for' : '',
        ...[['dutch_roll_damping', 'the Dutch roll, a wagging in yaw and roll,', L.dutch_roll_damping_min], ['short_period_damping', 'the fast motion in pitch', L.short_period_damping_min]].map(([key, what, floor]) => { const q = leastOf(key); return q.length && q[0][1] > floor ? `${what} has a damping ratio of at least ${f(q[0][1], 2)}, where ${floor} was asked` : ''; }),
      ].filter(Boolean);
      // Past the fastest glide at which the optimizer held anything, up to the fastest computed
      const past = V => V > 1.005 * checked, beyond = [['static margin', leastOf('static_margin', past)], ['speed stability', leastOf('speed_margin', past)]].filter(q => q[1].length);
      const faster = `<p><b>Above ${f(checked, 1)} m/s,</b> the fastest glide at which the optimizer held any of this, ${beyond.length ? `${list(beyond.map(([what, q]) => `the least ${what} computed is ${minus(100 * q[0][1], 1)}% (${q[0][0]}, ${f(q[0][2], 1)} m/s)`))}${beyond.some(q => q[1][0][1] <= 0) ? ': <span class="bad">it is not stable there</span>' : ''}. The fastest glide computed is at ${f(lastGlide[0], 1)} m/s, where the airfoil model’s confidence is ${f(lastGlide[1], 2)}. From there to the dive speed, ${f(p.dive_speed, 1)} m/s,` : `up to the dive speed, ${f(p.dive_speed, 1)} m/s,`} nothing is known.</p>`;
      div.insertAdjacentHTML('beforeend', `${weakest}${growing ? `<p>At these speeds a slow motion grows by itself:</p><ul class="plain">${growing}</ul><p>The pilot has to correct it as it starts: the bank with the rudder${growing.includes(MODE.phugoid[0]) || growing.includes(MODE.divergence[0]) ? ', the pitch with the elevator' : ''}.</p>` : ''}${good.length ? `<p>What is good: ${good.join('; ')}.</p>` : ''}${calm ? `<p>${calm}</p>` : ''}${faster}${below}`);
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
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panelPx: narrow() ? 150 : 165, x: { range: [0.96 * minOf(have.map(([k]) => S[k].speed)), vmax] }, mr: narrow() ? 20 : 135, panels: [
        mk(narrow() ? 'Static margin [% of the mean chord]' : `Static margin [% of the mean chord]; dotted: the ${pct(L.static_margin_min, 0)}% held, and the slowest speed designed for`, 'static_margin', 100, { h: 1.5, y: { range: inside('static_margin', 100, [0]) }, shapes: [hline(100 * L.static_margin_min, t.ctx), hline(0, t.ctx, 'solid'), vline(slowest, t.ctx)] }),
        mk(narrow() ? 'Speed stability, the wing free to twist [%]' : `Speed stability: the same, the wing free to twist [%]; dotted: the ${pct(L.speed_margin_min, 0)}% held from one of the optimizer’s speeds to the next`, 'speed_margin', 100, { y: { range: inside('speed_margin', 100, [0]) }, shapes: [hline(100 * L.speed_margin_min, t.ctx), hline(0, t.ctx, 'solid')] }),
        damped('Damping ratio of the short period, the fast motion in pitch [–]', 'short_period_damping', L.short_period_damping_min),
        damped('Damping ratio of the Dutch roll [–]', 'dutch_roll_damping', L.dutch_roll_damping_min),
        damped('Damping ratio of the phugoid [–]', 'phugoid_damping'),
        spiral(),
      ] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">About the CG, each speed trimmed and with the wing in the shape it takes there. The static margin is a mean over ±1° of angle of attack; speed stability is that margin along the trimmed glides, where a faster flight also twists the wing nose-down: it brings the airplane back to its trimmed speed, and below zero it drifts to another; the modes rest on derivatives at a point, which jump where a laminar bubble moves, so single points of theirs mean little. A gap in the phugoid’s curve is a speed at which it is no swoop: one of its two roots is real and positive, a divergence in pitch (listed above, unless it takes over ${f(neutral, 0)} s to double). Left of the dotted line it is within ${f(100 * (slowest / get(d, 'polar', 'stall', 'speed') - 1), 0)}% of the stall speed. A damping ratio of 1 or more returns without swinging.</p>`);
    });
    if (handling()) block(el, handling());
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
      ...(j ? [['the glue', 'bond'], ['the plate', 'plate']].map(([what, k]) => [`Root joint: ${what.slice(4)}`, j[`${k}_asked`] / j[`${k}_margin`], `${upper(what)} at the ultimate load times ${f(j.fitting_factor, 2)}, with ${f(j[`${k}_asked`], 2)} times that asked of a judged ${f(j[`${k}_strength`] / 1e6, 0)} MPa`, j[`${k}_margin`] < 1]) : []),
      ...(mount ? [[`Wing’s mount: ${mount.part.replace(/ \[.*\]/, '')}`, 1 / mount.margin, `${upper(mount.case)}: the part of the mount nearest its strength, at the ultimate load times 1.15`, mount.margin < 1]] : []),
      ['Wing: divergence speed', ok(ae.divergence_speed) ? required / ae.divergence_speed : null, 'The speed required over the vortex lattice’s divergence speed'],
      ['Wing: flutter speed', ok(ae.flutter_speed) ? required / ae.flutter_speed : null, 'The speed required over the flutter speed'],
      ['Boom: twist, full rudder', p.boom_twist / L.boom_twist_max, `The optimizer’s twist over the ${f(L.boom_twist_max, 0)}° allowed`],
      ['Boom: strength', maxOf(Object.values(b.failure_indices || {})), 'The highest failure index under full ruddervator'],
      ['V-tail: panels', maxOf(p.vtail_sheet_loads || []), 'Stalled at the dive speed'],
      ['V-tail: control reversal', required / p.tail_reversal_speed, 'The speed required over the reversal speed'],
      ['V-tail: sockets', p.vtail_adapter_bearing, 'Bearing in the printed adapter at the ultimate tail load'],
    ].filter(q => ok(q[1])).sort((a, q) => q[1] - a[1]);
    block(el, '<h2>How much of each limit is used</h2>', div => {
      const named = q => `${q[0].includes('mount') ? 'the ' : ''}${esc(q[0].replace(/ \(no factor\)$/, '').replace(/^Wing: /, 'the wing’s ').replace(/^(Root joint|Boom): /, m => `the ${m.slice(0, -2).toLowerCase()}’s `).replace(/^V-tail: /, 'the V-tail’s ').replace(/^Wing’s mount: (.*)/, 'wing’s mount ($1)'))}`;
      const over = used.filter(q => q[1] > 1.005).map(q => `${named(q)} ${q[3] === false ? 'has less margin than was asked' : q[3] ? 'is over its strength' : 'is over its limit'} (${pct(q[1])}%)`), at = used.filter(q => q[1] > 1 && q[1] <= 1.005 && f(100 * q[1], 1) !== '100.0'), soft = pk.soft_balsa, diverging = used.find(q => q[0] === 'Wing: divergence speed');
      div.insertAdjacentHTML('beforeend', `<p>${over.length ? `<span class="bad">${upper(over.join('; '))}.</span> ` : at.length ? `Nothing is over its limit by more than the optimizer’s tolerance of 0.5%: ${list(at.map(q => `${named(q)} (${pct(q[1])}%)`))}. ` : 'Nothing is over its limit. '}${soft && diverging ? `The wing’s divergence is at ${pct(diverging[1])}% with balsa’s nominal stiffness: sheet ${f(100 * (1 - soft.share), 0)}% softer brings it from ${f(ae.divergence_speed, 1)} down to ${falls(soft.divergence_speed)} (${boxTest} measures it). ` : ''}${dc('rib_cap_wrinkling') > 0.95 ? `The rib caps’ wrinkling rests on the film’s tension, which is assumed: measure it on a frame before you cover the wing (${tabLink('assumptions', 'Assumptions')}). ` : ''}What stands near 100% sizes the airplane. The gray parts are as strong as they are because of the stock sold, or for stiffness.</p>${DBOX ? `<p><b>The D-box,</b> the closed nose of the wing. ${DBOX} The other bars marked “no factor” also reach 100% at the load where the part itself gives way.</p>` : ''}`);
      bars(div, used.map(q => ({ name: q[0], value: 100 * q[1], text: `${f(100 * q[1], q[1] > 0.9 ? 1 : 0)}%`, color: q[1] > 1.005 ? t.b : q[1] > 0.95 ? t.a : rgba(t.ctx, 0.75), hover: esc(q[2]) })), 'Share of the limit used [%]', t, { clear: 100, shapes: [{ type: 'line', x0: 100, x1: 100, y0: 0, y1: 1, yref: 'paper', line: { color: t.b, width: 1.2 } }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each bar is a load over the strength that meets it, a speed that must be reached over the speed computed, or a stiffness or cutting limit over what the design has. The ultimate load is ${f(L.n_ultimate, 2)} g: a limit of ${f(L.n_limit, 1)} g times 1.5 (CS-22).${j ? ` The root joint’s bars take ${f(j.fitting_factor, 2)} times that, as a fitting, and the margins asked over its judged strengths: ${f(j.plate_asked, 2)} for the plate, ${f(j.bond_asked, 1)} for the glue. Sheet ${sheet(/root joint|brace/i)} has the margins themselves.` : ''}${ok(dc('rib_joint_bend')) ? ` The rib joint’s bar has a factor of 1.5 in it as well, for a judged strength: the drawings’ table of the rib joint gives the share of the strength itself, as “kink”.` : ''} Aeroelastic speeds must reach ${f(L.aeroelastic_margin, 1)} times the dive speed of ${f(p.dive_speed, 1)} m/s: ${f(required, 1)} m/s.</p>`);
    });
    if (c) block(el, '<h2>What sizes each part of the wing</h2>', div => {
      const sv = c.settings, v = c.variables, mm = (x, n = 2) => `${f(1e3 * x, n)} mm`;
      const parts = [
        ['Spar caps', `${esc(stock(sv.cap_stock))}, ${f(layers, 0)} layer${layers > 1 ? 's' : ''} at the root`, ['cap_compressive_strength', 'cap_buckling_on_web', 'caps_fit'], layers <= 1 ? 'one layer is the least there is' : 'its layers follow the bending moment'],
        ['Spar web', `${mm(sv.web_sheet)} balsa, grain upright`, ['web_shear_strength', 'web_shear_buckling'], 'cut from the ribs’ sheet'],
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
    if (ok(maneuvering)) block(el, `<h2>Full up elevator</h2><p>Above <b>${f(maneuvering, 1)} m/s</b>, don’t pull full up elevator (${f(L.ruddervator_travel, 0)}°). There the wing’s most lift reaches the ${limitLoad}. It grows with the square of the speed. Slower than that, the wing stalls first. Computed on the wing without its twist, and without the relief of the pitching itself (${link('analysis/full_elevator.csv', 'the load factor by speed')}).</p>`);
    block(el, `<h2>Twist and divergence</h2><div class="cards">
      ${card('Tip twist at least sink', minus(p.twist[p.twist.length - 1], 2), 'deg', 'by the air’s load; nose up is positive')}
      ${card('Tip twist, fastest', minus((p.envelope_twists || []).flat().slice(-1)[0], 2), 'deg', `at ${f(maxOf(p.envelope_speeds), 1)} m/s`)}
      ${ok(tipInDive) ? card('Tip twist at the dive speed', minus(tipInDive, 0), 'deg', `at ${f(p.dive_speed, 1)} m/s and 1 g: too much, see below`) : ''}
      ${card('Divergence speed', f(ae.divergence_speed, 1), 'm/s', `vortex lattice; ${f(required, 1)} m/s required`)}
      ${card('Flutter speed of the wing', f(ae.flutter_speed, 1), 'm/s', 'the same method; the tail’s is not computed')}</div>
      <p>The optimizer’s own divergence speed, by a simpler method, is ${f(required / Math.sqrt(1 - p.wing_divergence_margin), 1)} m/s${p.wing_divergence_margin < 1 - 0.99 / L.divergence_speed_ratio ** 2 ? `, at its limit: it is held ${f(100 * (L.divergence_speed_ratio - 1), 0)}% above the speed required, as it reads above the vortex lattice` : ''}. Treat the dive speed of ${f(p.dive_speed, 1)} m/s as one never to exceed.</p>${ok(tipInDive) ? `<p>In a dive the wing twists nose-down toward its tips. The model’s ${f(Math.abs(tipInDive), 0)}° at ${f(p.dive_speed, 1)} m/s overstates it: its lift is linear in the angle, so the tips keep loading where real ones would stall. The wing does twist a lot there, but the number is no forecast. The D-box’s load in a dive rests on the same model.</p>` : ''}`);
    more(el, 'More: bending, each member along the span, twist at every speed, the boom', box => TABS.structure(box, d));
  };

  ///// Mass and hours

  TABS.masshours = el => {
    const t = theme(), tot = pk.totals;
    const kinds = [[/^wing/, 'wing', t.a], [/^vtail|^link/, 'tail and control', t.b], [/^motor|^prop|^brick|^battery/, 'bought equipment', t.ink2], [/./, 'pod, boom, and growth', t.ctx]];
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
      if (leftOut.length) div.insertAdjacentHTML('beforeend', `<h3>The other ${f(leftOutHours, 1)} h</h3><p>The optimizer’s estimate, which the chart shows, has no time for these. The minutes are judged.</p>` + table(['Task', num('Number'), num('Minutes each'), num('Hours')], leftOut.map(([what, n, m]) => row([esc(what), String(n), f(m, 0), f(n * m / 60, 1)]))));
    });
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
      <p>The loads are computed, in grams as a kitchen scale shows them. How often each happens (in a season of about 40 outings), the times, and what a break does in flight are judged. Nothing has been built yet, so none of it has been tried.</p>`);
    block(el, `<h2>Before each flight</h2>${plain(R.checks)}`);
    block(el, `<h2>Break by break</h2>${table(['What, and how often', 'What breaks it', 'What then', 'At the field', 'At home', 'Hands-on time, and what it adds'], R.table.map(q => row([`<b>${esc(q.part)}</b><br><span class="meta">${esc(q.often)}</span>`, words(esc(q.cause)), words(esc(q.then)), words(q.field ? esc(q.field) : '<b>Do not fly it.</b>'), words(esc(q.home)), { text: `${esc(q.time)}<br>${adds(q)}`, cls: 'left' }])))}
      ${ok(perGram) ? `<p class="meta">A gram more costs about ${f(perGram, 1)} mm/s of sink.</p>` : ''}`);
    block(el, `<h2>Any repair</h2>${plain(R.notes)}`);
    block(el, `<div class="two"><div><h2>In the airplane’s box</h2><ul class="plain">${R.kit.map(([what, n]) => `<li>${upper(esc(what))}: ${esc(n)}</li>`).join('')}</ul><p>${esc(R.keep)}.</p></div><div><h2>What is glued to the boom, and how it comes off</h2>${plain(R.apart)}</div></div>`);
  };

  ///// Drawings

  TABS.drawings = el => {
    block(el, `<h2>${pk.sheets.length} sheets</h2><p>${link('drawings/drawings.pdf', 'All sheets as one PDF')}, dimensioned in mm, for letter paper unless a sheet says otherwise. A sheet opens as a picture.</p>
      <div class="sheets">${pk.sheets.map(([file, title], k) => `<a href="${href(file)}"><img loading="lazy" alt="Sheet ${k + 1}: ${esc(title)}" src="${href(file)}">${k + 1}. ${esc(title)}</a>`).join('')}</div>`);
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
    block(el, `<p>“Judged” marks an estimate that no source or test backs.</p><h2>What was not checked</h2><ul class="plain">
      <li><b>Flutter of the V-tail,</b> its panels and ruddervators on tape hinges. The wing’s flutter was computed; the tail’s divergence and control reversal too.</li>
      <li><b>Landing loads,</b> on the wing, pod, boom, and tail. Only the wing’s mount is sized for a landing, on judged loads.${R ? ` What a hand or a knock breaks is computed, and nothing is sized for it: ${tabLink('repairs', 'Repairs')} has the loads.` : ''}</li>
      ${heat() ? `<li><b>How hot the motor gets.</b> At full throttle ${f(heat().heat, 1)} of the battery’s ${f(heat().all, 1)} W become heat in the motor, the ESC, and the leads, all inside the pod. Nothing was found on how long this motor stands that.</li>` : ''}
      ${j ? '<li><b>The strength of the glued root joint.</b> The numbers used for its plate and its glue are judged; no test or data for this joint was found.</li>' : ''}
      ${s ? `<li><b>The servos.</b> Nobody publishes the stroke or the force of the brick’s linear servos. The tail needs ${f(s.needed_stroke, 1)} mm for ±25°, and each servo must lift ${f(10 * Math.ceil(s.test / 10), 0)} g, ${SERVO}. Measure both first (${servoTest}). The air’s share is by thin-airfoil theory, an upper bound. The free play of the pushrods, ${f(s.play, 1)}° of the ruddervator, rests on holes drilled to their wire (judged).</li>` : ''}
      ${openBottom ? '<li><b>The drag of the open bottom.</b> The air separates behind the spar, under the wing. Its drag is an estimate, and so is the shape the air sees there. What it does to the lift, the pitching moment, and the stall was not looked at: NeuralFoil sees a smooth airfoil, behind the spar only as thick as the film, and no step.</li>' : ''}
      <li><b>Gusts</b> in pitch and roll, and how it feels to steer with the rudders alone.</li>
      <li><b>Damp and heat:</b> warping of thin balsa, slack film.</li>
      <li><b>The build sequence,</b> which has been read through and never carried out.</li>
      <li><b>The masses</b> of the parts to be built, which are computed. Those of the bought parts are measured or published.</li></ul>`);
    const webShare = dc('web_shear_strength');
    const T_ = pk.build_twist, I = pk.more_current, w = d.power;
    const mms = x => (Math.abs(1e3 * x) < 0.05 ? 'changes nothing' : `${x > 0 ? 'costs' : 'gains'} ${f(Math.abs(1e3 * x), 1)} mm/s`);
    const what = [
      ['The airfoils’ polars come from NeuralFoil, a fit to XFoil', `Its error is not known at Reynolds numbers so low: ${REYNOLDS}. NeuralFoil’s own “confidence” says how familiar a case is to it, and nothing of how large the error is. It is ${f(Math.min(...conf), 2)} to ${f(Math.max(...conf), 2)} at the speeds designed for (1 is best)${doubt}${lastGlide[0] ? `. At ${f(lastGlide[0], 1)} m/s, the fastest glide computed, it is ${f(lastGlide[1], 2)}; nothing at all was computed of a glide between there and the dive speed` : ''}`, ok(sm) ? `Least sink ${f(base_, 3)} m/s in ordinary air, ${f(sm, 3)} in very smooth air: ${sm > base_ ? 'smoother air is not better for this wing' : 'the smoother, the better'}. The next two rows show what an error of the model would do` : 'As the next two rows', `Time glides in calm air, early in the morning.${ok(sm) ? ` If that air is very smooth, the prediction to test is ${f(sm, 3)} m/s` : ''}`],
      ...pk.what_if.map(([name, value, sink, stall, turn]) => [name.replace(/ -(\d)/, ' −$1'), value,
        `Least sink ${f(sink, 3)} m/s, ${sink >= base_ ? '+' : '−'}${f(Math.abs(1e3 * (sink - base_)), 0)} mm/s${Math.abs(stall - K.stall) > 0.015 ? `. Stall at ${f(stall, 2)} m/s, not ${f(K.stall, 2)}` : ''}${turn && turnStall ? `; in the ${f(L.turn_bank_angle, 0)}° turn, which flies at ${f(p.turn_speed, 2)} m/s, it begins at ${f(turn, 2)} m/s, not ${f(turnStall.speed, 2)}` : ''}${name.startsWith('A wing twice') ? '. So the +10 g above is no upper bound' : name.startsWith('Drag of the open') ? '. Only the step’s drag was varied, not what it does to the lift' : name.startsWith('More drag') ? '. This is the bad case, not any row alone' : ''}`,
        name.startsWith('Drag of the open') ? 'Glide one wing with the bottom open, then faired' : name.startsWith('More drag') ? 'Time glides, and weigh the airplane' : name.startsWith('Drag') ? 'Time glides: more sink at every speed' : name.startsWith('Maximum lift') ? 'Slow it down high up, straight and then in a turn, and see where it drops' : 'Weigh each part as it is made, against the CAD’s mass']),
      ...(pk.soft_balsa && ok(ae.divergence_speed) ? [['The balsa’s stiffness in the D-box', `${f(pk.soft_balsa.modulus / 1e6, 0)} MPa in shear, for sheet of 6 lb/ft³: a handbook’s ratios, scaled to this density`, `The wing twists off in a dive at a lower speed. With ${f(100 * (1 - pk.soft_balsa.share), 0)}% less, that is ${f(pk.soft_balsa.divergence_speed, 1)} m/s, not ${f(ae.divergence_speed, 1)}: ${pk.soft_balsa.divergence_speed < required ? `short of the ${f(required, 1)} m/s required` : 'still enough'}. ${ok(pk.soft_balsa.at_dive_speed) ? `With ${f(100 * (1 - pk.soft_balsa.at_dive_speed), 0)}% less it is the dive speed itself, ${f(p.dive_speed, 1)} m/s` : ''}`, `Twist the closed D-box with a known weight (${boxTest}), and lower the speed never to exceed if it is soft`]] : []),
      ...(pk.lift_ahead && ok(ae.divergence_speed) ? [['Where the wing’s lift acts', `As the vortex lattice has it, about a quarter of the chord behind the leading edge: only ${pct(pk.lift_ahead.arm)}% of the chord ahead of the spar, about which it twists the wing`, `If it acts ${pct(pk.lift_ahead.by, 0)}% of the chord farther forward (judged), the wing twists off at ${falls(pk.lift_ahead.divergence_speed)}, not ${f(ae.divergence_speed, 1)}`, 'Not before the first dives: go up in small steps of speed, and no faster once the wing is seen to twist']] : []),
      ...(ok(webShare) ? [['The balsa’s strength in the spar’s web', 'A handbook’s shear strength, scaled to sheet of 6 lb/ft³', `With 25% less, the web is at ${f(100 * webShare / 0.75, 0)}% of its limit: at the ${f(L.n_limit, 1)} g that the wing is sized for, its factor of safety is ${f(1.5 * 0.75 / webShare, 2)} and not ${f(1.5 / webShare, 2)}`, 'Weigh the sheet that the webs are cut from: light wood is weaker, nearly in proportion. Keep the heaviest for them']] : []),
      ...(film() ? [film()] : []),
      ...(j ? [['Strength of the glue in the root joint', `${f(j.bond_strength / 1e6, 0)} MPa over ${f(j.bond_area, 0)} mm² (judged)`, `It needs ${f(j.bond_strength / 1e6 / j.bond_margin, 1)} MPa at the ultimate load times ${f(j.fitting_factor, 2)}, the factor for a fitting; ${f(j.bond_strength / 1e6, 0)} is assumed. Weaker than it needs, the wing folds before that load`, 'Load a trial joint to failure'],
        ['Strength of the carbon plate in the root joint', `${f(j.plate_strength / 1e6, 0)} MPa in bending (judged)`, `It needs ${f(j.plate_strength / 1e6 / j.plate_margin, 0)} MPa at that load; ${f(j.plate_strength / 1e6, 0)} is assumed`, 'The same trial joint']] : []),
      ...(T_ ? [['The wing’s twist as built', 'Exactly as drawn', `${T_.one_half}° at the tip of one half only asks for about ${f(T_.rudder, 1)}° of rudder, and ${f(T_.sideslip, 1)}° of sideslip, to fly straight at least sink. ${f(T_.both, 0)}° more washout at both tips ${mms(T_.sink_more)}; ${f(T_.both, 0)}° less ${mms(T_.sink_more_up)}, and brings the tips nearer to their stall`, 'The incidence gauges on the jig; then the rudder trim of the first hand glides']] : []),
      ...(w ? [['The propeller’s data and the motor', P.folding_propeller ? 'No data were found for the 5.5 × 3.3 in folding blades. Theirs are those that UIUC measured of two 9 in carbon folding propellers, brought to this pitch and size. The motor, with its ESC and leads, is a resistance fitted to one published static test, with another propeller' : 'UIUC’s data of this propeller; the motor, with its ESC and leads, is a resistance fitted to one published static test', `10% less thrust costs about ${f(0.1 * w.fastest.thrust * w.fastest.airspeed / (d.mass.total * 9.81), 2)} of the ${f(w.fastest.climb_rate, 2)} m/s of climb, and the height per charge nearly in proportion`, 'Pull and current at full throttle, held against a kitchen scale']] : []),
      ...(I ? [['The current that the servos draw in the glide', `None: the ${f(1e3 * I.idle, 0)} mA assumed is for the receiver and idle servos (judged)`, `Each ${f(1e3 * I.extra, 0)} mA more costs ${f(I.minutes, 1)} min of the time per charge and ${f(I.height, 0)} m of the height`, 'Measure the battery’s current with the ruddervators at the glide’s trim']] : []),
      ['The sharpest leading edge that can be built', `${f(1e3 * L.leading_edge_radius_min, 1)} mm radius (judged)`, active.some(q => q[0] === 'leading_edge_radius') ? 'The airfoil is at this limit: a blunter nose costs sink' : 'The airfoil’s nose is blunter than this', 'Sand a trial piece, and measure it'],
      ['The thinnest rib tail that can be cut', `${f(1e3 * L.rib_tail_depth_min, 1)} mm of balsa (judged)`, dc('rib_tail_depth') === undefined ? 'Every rib is this deep at its rear end, and deeper from there to the spar: a deeper end costs next to nothing' : dc('rib_tail_depth') > 0.95 ? 'The ribs are at this limit: thicker tails cost sink' : 'The ribs are thicker than this', 'Cut a tapered trial strip'],
      ['Hours', `About ${f(allHours, 0)} h for the wing, from judged minutes per task`, 'The choice of rib and riblet spacing rests on them', 'Time the first half'],
    ];
    block(el, `<h2>The assumptions that matter</h2>${table(['Assumption', 'Value', 'If it is wrong', 'How to find out'], what.map(q => row([q[0], ...q.slice(1).map(x => words(x))])))}<p class="meta">Each “if” flies the finished design as it is, trimmed again at its new speed of least sink. The design rests on many more judged numbers, mostly small sizes and clearances. These are the ones found to matter most.</p>`);
    block(el, `<h2>How the numbers were made</h2><p>The airplane was optimized as a whole for least sink, half in a straight glide and half in the turn, with the wing’s shape, structure, mass, and hours in one model. The aerodynamics are AeroSandbox’s AeroBuildup with NeuralFoil, and a lifting line for the wing’s induced drag, on the wing as it bends and twists in flight. The glides, turns, climbs, and structure on this page were computed again from the finished design, by the same models (the charts of the climb by a simpler one). That checks the optimizer’s arithmetic. It does not test the models against a real airplane.</p>`);
    const site = (url, text) => `<a href="${url}">${text}</a>`;
    block(el, `<h2>Tools, data, and names</h2><p>The model is built on ${site('https://github.com/peterdsharpe/AeroSandbox', 'AeroSandbox')} and ${site('https://github.com/peterdsharpe/NeuralFoil', 'NeuralFoil')}, which was fitted to Mark Drela’s ${site('https://web.mit.edu/drela/Public/web/xfoil/', 'XFoil')}. The propeller’s data come from the ${site('https://m-selig.ae.illinois.edu/props/propDB.html', 'UIUC Propeller Data Site')}, and the thermals from Michael Allen’s updraft model (NASA, 2006). The CAD is made with ${site('https://github.com/CadQuery/cadquery', 'CadQuery')}, the charts with ${site('https://plotly.com/javascript/', 'Plotly.js')}, and the 3D view with ${site('https://threejs.org', 'three.js')}. ${site(`${REPOSITORY}/blob/master/feather/hardware.py`, 'The code')} cites the source of each part’s mass and size. Makers and products are named only to say which part was used.</p>`);
  };
})();
