// The tab Design (feather/review/decisions.py): what was asked of the airplane, what each limit costs, and why each part is as it is. The cards' titles, values and
// first sentences are Python's (`short`), which the drawings have too; what a card holds when it is opened is here.
(function () {
  'use strict';
  const { add, TABS, kit, d, P, p, pk, L, K, R, table, num, words, facts, link, href, tabLink, atLink, more, bars, minus, list, sheet, LIMIT, air, extra } = window.Review;
  const { f, pct, get, ok, block, row, chart, plotDiv, line, mark, label, hline, vline, theme, rgba, narrow, range, minOf, maxOf } = kit;
  const D = R.decisions;
  if (!D) return;
  const mm = x => 1e3 * x, deg = Math.PI / 180, G = 9.81, runs = D.runs, held = D.requirements, O = D.objective, built = D.built, V0 = 'V<sub>0</sub>', s = D.solved;
  const nowrap = q => `<span style="white-space:nowrap">${q}</span>`;
  const signed = (x, n = 1) => `${x > 0 ? '+' : ''}${minus(x, n)}`;
  const EARLIER = 'on an earlier version of the design';
  const SINCE = O.earlier ? '' : ` This is of an earlier version of the design.`; // The solves of `RUNS` that are of the optimum itself, until there is another
  const price = k => `${f(held[k].price, held[k].price < 1 ? 2 : 1)} mm/s for ${held[k].eased}`, span_ = (a, n = 0) => `${f(a[0], n)} to ${f(a[1], n)}`;
  const sheetLink = title => { const n = sheet(title); return n ? link(pk.sheets[n - 1][0], `sheet ${n}, ${pk.sheets[n - 1][1].replace(/^Detail: /, '')}`) : ''; };
  // What a gram costs, by the page's own run with more mass (make_package.what_if)
  const heavier = pk.what_if.find(q => /mass \+5 g/.test(q[0])), perGram = heavier ? 1e3 * (heavier[2] - d.polar.min_sink.sink_rate) / 5 : null;

  ///// Diagrams: to scale, one unit of the drawing a pixel of the page, so that their words stay legible on a phone

  const wide = () => (narrow() ? 350 : 720);
  function drawing(w, h, alt) {
    const out = [], n = x => x.toFixed(1), style = (o, c = 'var(--ink2)') => `stroke="${o.c || c}" stroke-width="${o.w || 1.4}"${o.dash ? ` stroke-dasharray="${o.dash}"` : ''}`;
    const q = {
      line: (a, b, o = {}) => { out.push(`<line x1="${n(a[0])}" y1="${n(a[1])}" x2="${n(b[0])}" y2="${n(b[1])}" ${style(o)}/>`); return q; },
      poly: (pts, o = {}) => { out.push(`<polygon points="${pts.map(v => v.map(n).join(',')).join(' ')}" fill="${o.fill || 'none'}" fill-opacity="${o.a ?? 0.18}" ${style(o)}/>`); return q; },
      path: (pts, o = {}) => { out.push(`<polyline points="${pts.map(v => v.map(n).join(',')).join(' ')}" fill="none" ${style(o)}/>`); return q; },
      dot: (a, r = 4, c = 'var(--b)') => { out.push(`<circle cx="${n(a[0])}" cy="${n(a[1])}" r="${r}" fill="${c}"/>`); return q; },
      text: (a, words_, o = {}) => { out.push(`<text x="${n(a[0])}" y="${n(a[1])}" text-anchor="${o.at || 'start'}" style="fill:${o.c || 'var(--ink2)'}${o.bold ? ';font-weight:600' : ''}">${words_}</text>`); return q; },
      arrow: (a, b, o = {}) => {
        const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, u = [(b[0] - a[0]) / l, (b[1] - a[1]) / l], k = o.head || 7, e = [b[0] - k * u[0], b[1] - k * u[1]];
        q.line(a, e, o);
        out.push(`<polygon points="${[b, [e[0] - 0.42 * k * u[1], e[1] + 0.42 * k * u[0]], [e[0] + 0.42 * k * u[1], e[1] - 0.42 * k * u[0]]].map(v => v.map(n).join(',')).join(' ')}" fill="${o.c || 'var(--ink2)'}"/>`);
        return q;
      },
      dim: (a, b, words_, o = {}) => { q.arrow([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], a, { c: 'var(--ink3)', w: 1, ...o }); q.arrow([(a[0] + b[0]) / 2, (a[1] + b[1]) / 2], b, { c: 'var(--ink3)', w: 1, ...o }); return words_ ? q.text([(a[0] + b[0]) / 2 + (o.dx || 0), (a[1] + b[1]) / 2 - 6 + (o.dy || 0)], words_, { at: 'middle', c: o.c, ...o.text }) : q; },
      arc: (c, r, a0, a1, o = {}) => q.path([...Array(25).keys()].map(i => { const t = (a0 + (a1 - a0) * i / 24) * deg; return [c[0] + r * Math.cos(t), c[1] - r * Math.sin(t)]; }), { w: 1, ...o }),
      html: () => `<svg class="dg" viewBox="0 0 ${n(w)} ${n(h)}" style="max-width:${n(w)}px" role="img" aria-label="${alt}">${out.join('')}</svg>`,
    };
    return q;
  }
  const figure = (title, svg, caption = '') => `<figure><p class="dgt">${title}</p>${svg}${caption ? `<figcaption>${caption}</figcaption>` : ''}</figure>`;
  const g = d.geometry, root = g.wing[0], halfTip = g.wing[g.wing.length - 1].le[1], tailIn = g.vtail[0], tailOut = g.vtail[g.vtail.length - 1], cg = K.xcg;
  const ahead = D.forward; // [m] The optimum's body stands this much farther aft than the design's

  // From the left, x to the right [m] and z up: the pod and boom, the wing's root and the tail; `shift` [m] moves the body aft
  function sideView(q, X, Z, o = {}) {
    const { c = 'var(--ink2)', dash, shift = 0, wing = true } = o, body = g.body;
    const outline = [...body.map(b => [X(b.xyz[0] + shift), Z(b.xyz[2] + b.height / 2)]), ...[...body].reverse().map(b => [X(b.xyz[0] + shift), Z(b.xyz[2] - b.height / 2)])];
    q.poly(outline, { c, fill: o.ghost ? undefined : 'var(--context)', w: 1, dash });
    if (!o.noTail) q.poly([...g.vtail.map(v => [X(v.le[0] + shift), Z(v.le[2])]), ...[...g.vtail].reverse().map(v => [X(v.te[0] + shift), Z(v.te[2])])], { c, fill: o.ghost ? undefined : 'var(--a)', w: 1, dash });
    if (wing) { const a = g.wing_airfoil; q.poly(a.map(([x, z]) => [X(x * root.chord), Z(z * root.chord)]), { c: 'var(--a)', fill: 'var(--a)', a: 0.3 }); }
    return q;
  }

  ///// The problem that was solved

  // A number as short as it is: 5, 0.7, 0.005
  const short = x => minus(x, [0, 1, 2, 3, 4].find(n => Math.abs(x - +x.toFixed(n)) < 1e-9) ?? 4);
  const signedPoints = x => (Math.abs(x) < 0.005 ? '0.00' : signed(x, 2));
  const weightOf = (() => {
    const w = O.weights, [straight, turn, height] = O.references, half = a => f(100 * a, 0);
    return {
      straight: `${half(1 - O.turn_weight)} ln(s̄ / ${short(straight)} m/s)`, turn: `${half(O.turn_weight)} ln(s<sub>turn</sub> / ${short(turn)} m/s)`, height: `−${short(w.height)} ln(h / ${short(height)} m)`, hours: `${short(w.hours)} for each hour`, span: `${short(w.span)} for each m`,
      divergence: `−${short(w.divergence)} for each factor e, at first`, trim: `${short(w.trim)} for each deg²`, ballast: `${short(w.ballast)} for each g`, smoothing: 'small',
    };
  })();
  const problem = el => {
    const o = O, w = o.weights, [straight, turn, height] = o.references;
    block(el, `<h2 id="problem">The problem that was solved</h2>
      <p>The optimizer sizes the whole airplane at once. It makes one number <i>J</i> as small as it can, and keeps every limit <a href="#tab=design&at=requirements">below</a>. <i>J</i> is counted in points, and fewer are better. In one line, with <i>s̄</i> and <i>s</i><sub>turn</sub> in m/s, <i>h</i> and <i>b</i> in m, <i>H</i> in hours, Δ<i>δ</i> in degrees and <i>m</i><sub>ballast</sub> in g:</p>
      <p class="equation"><i>J</i> = ${[`${f(100 * (1 - o.turn_weight), 0)} ln(<i>s̄</i> / ${short(straight)})`, `+ ${f(100 * o.turn_weight, 0)} ln(<i>s</i><sub>turn</sub> / ${short(turn)})`, `− ${short(w.height)} ln(<i>h</i> / ${short(height)})`, `+ ${short(w.hours)} <i>H</i>`, `+ ${short(w.span)} <i>b</i>`,
        '− <i>D</i>(<i>V</i><sub>div</sub>)', `+ ${short(w.trim)} Δ<i>δ</i>²`, `+ ${w.ballast === 1 ? '' : `${short(w.ballast)} `}<i>m</i><sub>ballast</sub>`, '+ smoothing'].map(nowrap).join(' ')}</p>
      <p><b>One point is 1% of sink</b>, straight and circling alike. At this airplane that is ${f(o.point, 1)} mm/s of each. The weights are choices: they say what the designer would trade for what, and with others the airplane would be another one. The limits are not choices of that kind: each comes from physics, a rule, the stock that is sold, or a wish stated as a limit.</p>
      ${o.earlier ? `<p id="earlier"><b>This airplane was solved for an earlier objective</b>, a sink rate in mm/s. What stands here is the objective that the optimizer has now, with what its terms cost at this airplane. The prices of the limits further down are of the earlier one.</p>` : ''}
      ${table(['Term', 'Weight [points]', ...(o.earlier ? [] : [num('At this airplane [points]')]), num('One unit costs [points]'), num('The same as sink [mm/s]')], o.terms.map(q => row([`${q.name}<div class="meta" style="font-weight:400;white-space:normal;max-width:24em;margin:0">${q.what}</div>`, { text: `${weightOf[q.key]}<div class="meta" style="font-weight:400;white-space:normal;max-width:24em;margin:0">${q.basis}</div>`, cls: 'left' }, ...(o.earlier ? [] : [signedPoints(q.points)]),
        ok(q.costs) ? `${q.unit}: ${f(q.costs, 2)}` : '', ok(q.costs) ? f(q.costs * o.point, 1) : ''])))}
      <p class="meta">${o.earlier ? '' : `At this airplane they add up to ${signedPoints(o.total)}. `}Only differences count: a logarithm is zero at the value it is divided by, which is no target. “The same as sink” is the sink, straight and circling alike, that costs as many points.</p>`);
    block(el, '<h3 id="airspeeds">How often it flies at each speed</h3>', div => {
      const t = theme(), n = narrow(), q = d.polar, sm = d.polar_smooth, G_ = o.speeds, x = G_.map(v => v.speed), ms = a => a.map(v => (ok(v) ? 1e3 * v : null)), share = a => a.map(v => 100 * v), c = o.spread;
      const sizes = G_.map(v => 44 * Math.sqrt(v.calm / 2 + v.windy)), smooth = G_.map(v => 44 * Math.sqrt(v.calm / 2)), dots = (y, size, color, name) => ({ x, y, type: 'scatter', mode: 'markers', name, marker: { size, color, line: { color: t.bg, width: 1.5 } }, hovertemplate: `${name}: %{y:.0f} mm/s at %{x:.2f} m/s<extra></extra>` });
      const bar = (y, color, name) => ({ x, y: share(y), type: 'bar', width: 0.1, name, marker: { color }, hovertemplate: `${name}: %{y:.0f}% at %{x:.2f} m/s<extra></extra>` }), sunk = G_.flatMap(v => [v.sink, v.smooth]).filter(ok), last = G_[G_.length - 1].speed;
      div.insertAdjacentHTML('beforeend', `<p>The straight sink s̄ is a mean over airspeeds, because a pilot, and more so the wind, does not hold one. Half of the flying counts as calm air, at ${f(c.calm[0], 2)} ${V0} on average with a spread of ${f(c.calm[1], 2)}, half as wind, at ${f(c.windy[0], 2)} with a spread of ${f(c.windy[1], 2)}. ${V0}, ${f(p.speed, 2)} m/s, is the speed of least sink.</p>`);
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', gap: 58, mr: n ? 12 : 130, x: { range: [0.84 * p.speed, last + 0.12] }, layout: { barmode: 'stack', bargap: 0 }, panels: [
        { title: 'Share of the flying [%]', h: 0.62, traces: [bar(G_.map(v => v.calm / 2), t.b, 'calm, very smooth air'), bar(G_.map(v => v.calm / 2), rgba(t.a, 0.45), 'calm, ordinary air'), bar(G_.map(v => v.windy), t.a, 'wind')], ann: G_.map(v => ({ x: v.speed, y: 100 * (v.calm + v.windy), text: n ? f(v.ratio, 2).replace(/0$/, '') : `${f(v.ratio, 2).replace(/0$/, '')} V₀`, showarrow: false, yanchor: 'bottom', font: { color: t.ink2, size: n ? 10.5 : 12 } })).concat([[`wind: ${f(100 * c.windy[2], 0)}%`, t.a], [`calm, ordinary air: ${f(50 * c.calm[2], 0)}%`, rgba(t.a, 0.75)], [`calm, very smooth air: ${f(50 * c.calm[2], 0)}%`, t.b]].map(([text, color], k) => ({ x: 1, xref: 'domain', y: 1 - 0.19 * k, yref: 'domain', text, showarrow: false, xanchor: 'right', yanchor: 'top', font: { color, size: n ? 11.5 : 13 } }))),
          y: { range: [0, 120 * maxOf(G_.map(v => v.calm + v.windy))] } },
        { title: n ? 'Sink rate [mm/s]; area of a dot: its weight' : 'Sink rate of this airplane [mm/s]; the area of a dot is its weight', h: 1.1, y: { range: [0.85e3 * minOf(sunk), 1.06e3 * maxOf(sunk)] },
          traces: [line(q.speed, ms(q.sink_rate), t.a, { hoverinfo: 'skip' }), line(sm.speed, ms(sm.sink_rate), t.b, { line: { color: t.b, width: 2, dash: 'dash' }, hoverinfo: 'skip' }), dots(ms(G_.map(v => v.sink)), sizes, t.a, 'ordinary air'), dots(ms(G_.map(v => v.smooth)), smooth, t.b, 'very smooth air'),
            { ...mark(p.turn_speed, 1e3 * p.turn_sink_rate, t.ink2, 'the turn'), marker: { symbol: 'diamond', size: 12, color: t.ink2 } }],
          ann: [label(p.turn_speed, 1e3 * p.turn_sink_rate, `the ${f(o.bank, 0)}° turn`, t.ink2, { xanchor: 'right', xshift: -9, yshift: 8 })] }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta"><b class="a">Solid: ordinary air</b> (n<sub>crit</sub> ${f(o.air[0], 0)}), <b class="b">dashed: very smooth air</b> (${list(o.air.slice(1).map(v => f(v, 0)))}). Calm air is taken as half the one and half the other, wind as ordinary. That the airspeed wanders in wind was asked to count. How much calm and how much wind was judged; how far the wind spreads the airspeed is the simulator’s. A single speed would give an airfoil that is good only there.</p>`);
    });
    more(el, 'Why each weight is what it is', box => block(box, `${table(['Term', 'Whose it is', 'Why'], o.terms.map(q => row([q.name, { text: q.basis, cls: 'left' }, words(q.why)])))}
      <p><i>D</i> = ${short(w.divergence)} · ${short(w.enough)} · [1 − (<i>V</i><sub>div</sub> / <i>V</i><sub>required</sub>)<sup>−1/${short(w.enough)}</sup>]. Its slope is ${short(w.divergence)} points for each factor e at the speed required, and it never gives more than ${f(w.divergence * w.enough, 2)} in all. Handling has no term: it has limits, as its worth to the pilot is that it is there.</p>`), 'weights');
    more(el, `The ${f(o.count, 0)} numbers that the optimizer could choose, and what it was given`, box => block(box, `${table(['Of', num('Free numbers'), 'Which'], o.free.map(([what, n, which]) => row([kit.esc(what).replace(/^./, c => c.toUpperCase()), f(n, 0), words(kit.esc(which.join(', ')))])))}
      <p>${built ? `With the trims of ${f(1 + p.envelope_speeds.length + p.polar_speeds.length + p.robust_sinks.length, 0)} glides, the turn and the climb, and the wing’s bend and twist in each, it solves for ${f(built.unknowns, 0)} unknowns under ${f(built.constraints, 0)} equations and limits. ` : ''}Given, and not free: ${list(o.held)}. Those are bought or counted, so each was set to a size that is sold, and the rest was solved again.</p>`), 'variables');
  };

  ///// The requirements

  const apart = Math.abs(ahead) > 5e-5; // The design to build is not the optimum itself
  const KINDS = { rule: 'a rule', asked: 'asked', physics: 'physics', stock: 'stock', judged: 'judged' };
  const requirementRows = keys => {
    const out = [];
    let group = '';
    for (const k of keys) {
      const q = held[k];
      if (q.group !== group) { group = q.group; out.push(`<tr class="group"><th colspan="6">${group}</th></tr>`); }
      out.push(row([q.name, { text: q.asked, cls: 'left' }, { text: q.missed ? `<span class="bad">${q.reached}: missed</span>` : q.reached, cls: 'left' }, words(`${q.source}${q.source.toLowerCase().includes(KINDS[q.kind]) || q.kind === 'physics' ? '' : ` (${KINDS[q.kind]})`}`), q.acts ? (ok(q.price) ? `${f(q.points, 2)} (${f(q.price, q.price < 1 ? 2 : 1)})` : 'yes') : 'no', words(q.acts && ok(q.price) ? q.eased : '')]));
    }
    return out;
  };
  const HEAD = ['Requirement', 'Asked', 'The airplane as built', 'Where it comes from', num('Its price: points (mm/s)'), 'for'];
  const TOLD = ['climb_rate', 'total_ascent', 'dutch_roll', 'stall_progression', 'turn_sideslip', 'wing_divergence', 'root_joint', 'horizontal_tail_volume']; // Shown though they cost little
  const requirements = el => {
    const keys = Object.keys(held), shown = keys.filter(k => held[k].price >= 0.2 || held[k].missed || TOLD.includes(k)), rest = keys.filter(k => !shown.includes(k));
    block(el, `<h2 id="requirements">What was asked, and what was reached</h2><p>The optimizer may not trade these for anything. The price of a limit is what the objective would gain if it were eased by the step in the last column, and all else solved again: in points, and as sink, straight and circling alike. “No” means that the optimum does not touch it.</p>${table(HEAD, requirementRows(shown))}
      <p class="meta">${V0} is the speed of least sink, ${f(p.speed, 2)} m/s, and V<sub>D</sub> the dive speed, ${f(p.dive_speed, 1)} m/s. ${apart ? 'The prices are of the optimum: the built airplane has its body farther forward (<a href="#tab=design&at=built-and-optimum">below</a>). ' : ''}CS-22 is the rule for crewed sailplanes; using it here is a judgment.</p>`);
    more(el, `The ${f(rest.length, 0)} other limits, which cost less than 0.2 mm/s or nothing`, box => block(box, table(HEAD, requirementRows(rest))), 'requirements-slack');
  };

  ///// The price of each limit

  const SHORT = {
    LD: 'Glide ratio at 2 V₀', static_margin: 'Static margin', speed_margin: 'Speed stability', rudder_pitch: 'Pitch from rudder', roll_control: 'Roll by rudder', spiral: 'Spiral', stall_progression: 'Stall begins inboard', turn_deflection: 'Throw in the turn',
    turn_sideslip: 'Sideslip in the turn', confidence: 'NeuralFoil’s confidence', leading_edge_radius: 'Nose radius', pod_clearance: 'Pod ahead of the wing', boom_clearance: 'Trailing edge over the boom', mount_screw: 'Wing over its front screw', boom_length: 'Length of the boom', boom_twist: 'Twist of the boom', vtail_aspect_ratio_max: 'Aspect ratio of the tail', wing_divergence: 'Wing divergence', wing_divergence_bad_case: 'Divergence of a soft wing', wing_caps_fit: 'Spar’s depth at the tip',
  };
  const priced = () => Object.entries(SHORT).map(([k, name]) => ({ k, name, q: held[k] })).filter(x => x.q && ok(x.q.price)).sort((a, b) => b.q.price - a.q.price);
  const lower = x => (/^NeuralFoil/.test(x) ? x : x.replace(/^./, c => c.toLowerCase()));
  const prices = el => block(el, '<h2 id="prices">What sets the airplane</h2>', div => {
    const t = theme(), items = priced();
    const wing = Object.values(held).filter(q => q.group.startsWith('Strength') && q.acts && ok(q.price)).sort((a, b) => b.price - a.price);
    div.insertAdjacentHTML('beforeend', `<p>For the steps drawn here, the dearest limits are those on ${list(items.slice(0, 4).map(x => `<b>${lower(x.name)}</b>`))}. ${wing.length ? `The strength and the stiffness of the wing cost ${f(wing[0].points, 2)} points or less each.` : 'The strength and the stiffness of the wing do not hold it back.'}</p><h3>What the objective gains if one limit is eased by a small step</h3>`);
    const plain = x => x.replace(/<[^>]*>/g, '');
    bars(div, items.map(x => ({ name: narrow() ? x.name : `${x.name}: ${plain(x.q.eased)}`, value: x.q.points, text: narrow() ? `${f(x.q.points, 2)} (${plain(x.q.eased)})` : `${f(x.q.points, 2)}, or ${f(x.q.price, 2)} mm/s`, color: ['LD', 'boom_length', 'boom_twist', 'vtail_aspect_ratio_max', 'pod_clearance'].includes(x.k) ? t.ctx : ['wing_divergence', 'wing_caps_fit', 'leading_edge_radius', 'confidence'].includes(x.k) ? rgba(t.ctx, 0.45) : t.a, hover: `${plain(x.q.name)}: ${x.q.asked}` })), 'Gain in the objective [points]', t, { room: narrow() ? 2.1 : 1.3 });
    const rp = runs.rudder_pitch, slope = held.rudder_pitch.price * (rp[0][0] - rp[1][0]) / 0.1, real = rp[1][5] - rp[0][5];
    div.insertAdjacentHTML('beforeend', `<p class="meta"><b class="a">Blue: limits on how it flies.</b> Gray: stock, geometry, the glide ratio and, lighter, the airfoil model and the wing’s structure. By the optimum’s Lagrange multipliers, which are slopes, so they hold for small steps.${O.earlier ? ` One was checked with a large step: with the pitch from rudder held to ${f(rp[1][0], 1)}° instead of ${f(rp[0][0], 1)}°, the slope predicts ${f(slope, 1)} mm/s more, and the whole airplane solved again gives ${f(real, 1)}.` : ''}</p>
      <p>All handling limits together cost ${f(runs.handling, 1)} mm/s in the mean of the straight and the turning sink, against looser ones that were tried first.${SINCE}</p>`);
  });

  const moved = el => {
    if (!apart) return;
    const b = pk.balance_moved || {}, m = Object.entries(held).filter(([, q]) => q.missed).map(([k]) => k);
    const MISSED = {
      spiral: () => `<b>The spiral at 0.9 ${V0}.</b> Asked: a bank ${held.spiral.asked}. It ${held.spiral.reached.replace(' at 0.9 V₀', '')}, so the pilot has to stop it there. At ${V0} and faster it halves as asked.`,
      confidence: () => `<b>NeuralFoil’s confidence at 0.9 ${V0} in very smooth air.</b> Asked ${held.confidence.asked}; it is ${held.confidence.reached}. That glide lies past the top of the lift curve, so its sink is rough.`,
      roll_control: () => `<b>Roll by rudder.</b> Asked ${held.roll_control.asked}; it is ${held.roll_control.reached}, since the tail’s arm about the balance point is ${f(mm(ahead - (s.x_cg - cg)), 1)} mm shorter, and the wing flies at a slightly higher lift coefficient against the tail’s download.`,
    };
    const svg = (() => {
      const w = wide(), x0 = -0.19, x1 = narrow() ? 0.24 : 0.25, k = w / (x1 - x0), X = x => (x - x0) * k, Z = z => 74 - z * k, q = drawing(w, narrow() ? 176 : 190, 'The body of the design and of the optimum under the same wing, with both balance points');
      sideView(q, X, Z, { ghost: true, shift: ahead, c: 'var(--ink3)', dash: '4 3', wing: false, noTail: true });
      sideView(q, X, Z, { noTail: true });
      const base = narrow() ? 112 : 126, xn = p.x_np;
      for (const [x, text, c, dy, at] of [[cg, `CG ${f(mm(cg), 1)}`, 'var(--b)', 0, 'end'], [s.x_cg, `optimum ${f(mm(s.x_cg), 1)}`, 'var(--ink3)', 18, 'start'], [xn, `neutral point ${f(mm(xn), 0)}`, 'var(--a)', 0, 'start']]) q.line([X(x), Z(0.02)], [X(x), base + dy - 12], { c, w: 1, dash: '3 3' }).dot([X(x), Z(0.02)], 4, c).text([X(x) + (at === 'end' ? 4 : -4), base + dy + 2], text, { c, at });
      q.dim([X(P.x_nose), base + 34], [X(P.x_nose + ahead), base + 34], '').text([X(P.x_nose + ahead) + 8, base + 38], `body ${f(mm(ahead), 1)} mm forward`);
      q.text([X(0.0), base + 58], narrow() ? 'mm behind the root’s leading edge' : 'Distances in mm behind the leading edge of the wing’s root', { c: 'var(--ink3)', at: 'middle' });
      return q.html();
    })();
    block(el, `<h2 id="built-and-optimum">The airplane as built is not the optimum</h2>
      <p>It is the optimum with its pod, boom and tail ${f(mm(ahead), 1)} mm farther forward under the same wing. The balance point went ${f(mm(b.forward ?? s.x_cg - cg), 1)} mm forward with them. By the AeroSandbox that sized it, the optimum has the ${pct(D.asked.static_margin, 0)}% of static margin that was asked; a newer one gives it ${f(100 * runs.newer_margin[0], 0)} to ${f(100 * runs.newer_margin[1], 0)}% between ${f(runs.newer_margin[2], 1)} and ${f(runs.newer_margin[3], 1)} m/s. Moved, it has at least ${pct(b.margin ?? 0.08, 0)}% by that one too.</p>
      <p>It costs ${f(1e3 * (p.sink_rate - s.sink_rate), 1)} mm/s in the straight glide and ${f(1e3 * (p.turn_sink_rate - s.turn_sink_rate), 1)} in the turn, as the tail has to push down harder, ${f(-1e3 * D.tail_lift[1], 0)} mN and not ${f(-1e3 * D.tail_lift[0], 0)} at least sink, of ${f(1e3 * D.weight, 0)} mN of weight, and the wing carries that too. In the simulator, in 4 m/s of wind, the airplane then climbs at 60% throttle by itself in ${runs.moved_climbs[1]} of 24 flights, and before in ${runs.moved_climbs[0]}.</p>
      ${figure('The same wing, the body moved', svg)}
      ${m.length ? `<p id="missed">The airplane as built misses ${m.length === 3 ? 'three' : f(m.length, 0)} of the limits that the optimizer was held to:</p><ul class="plain">${m.map(k => `<li>${MISSED[k] ? MISSED[k]() : `${held[k].name}: asked ${held[k].asked}, reached ${held[k].reached}.`}</li>`).join('')}</ul>` : ''}
      ${L.turn_deflection_max !== D.asked.turn_deflection ? `<p class="meta">The turn may use ${f(L.turn_deflection_max, 0)}° of throw in the built design, where the optimizer was held to ${f(D.asked.turn_deflection, 0)}°; it uses ${f(Math.abs(p.turn_elevator) + Math.abs(p.turn_rudder), 1)}°.</p>` : ''}`);
  };

  ///// The cards: {id: el => what is inside}

  const INSIDE = {}, MEAN = 'Mean of straight and turning sink [mm/s]';
  // The rows that most cards share, those that are given
  const rows = (el, q) => block(el, facts([['What sets it', q.sets], ['Also considered', q.tried], ['If it is changed', q.changed], ['How sure', q.sure], ['See', (q.see || []).filter(Boolean).join(' · ')]].filter(r => r[1])));
  const sweep = (el, name) => { if (window.Review.sweep) window.Review.sweep(el, name); };
  const comparison = (head, list_) => table([head[0], ...head.slice(1).map(h => (typeof h === 'string' ? num(h) : h.wide))], list_.map(r => row(r)));

  INSIDE['vtail-angle'] = el => {
    const t = theme(), G_ = P.vtail_dihedral, area = D.tail ? D.tail.area : g.vtail_area, h = 1e4 * area * Math.cos(G_ * deg) ** 2, v = 1e4 * area * Math.sin(G_ * deg) ** 2;
    const w = narrow() ? 340 : 560, k = (narrow() ? 0.48 : 0.75) * 1e3, cx = narrow() ? 104 : 235, H = k * tailOut.le[2] + (narrow() ? 92 : 96), base = H - 58, q = drawing(w, H, 'The V-tail from behind, with the shadows of its panels on the horizontal and the vertical plane');
    const at = (r, side = 1) => [cx + side * k * r * Math.cos(G_ * deg), base - k * r * Math.sin(G_ * deg)], b = P.vtail_panel_span, wall = cx + k * b * Math.cos(G_ * deg) + 26;
    for (const side of [1, -1]) q.line([cx, base], at(b, side), { c: 'var(--a)', w: 5 });
    q.line([cx - k * b * Math.cos(G_ * deg), base + 24], [cx + k * b * Math.cos(G_ * deg), base + 24], { c: 'var(--a)', w: 4 }).line([wall, base], [wall, at(b)[1]], { c: 'var(--b)', w: 4 });
    for (const side of [1, -1]) q.line(at(b, side), [at(b, side)[0], base + 24], { dash: '3 4', w: 1, c: 'var(--ink3)' });
    q.line(at(b), [wall, at(b)[1]], { dash: '3 4', w: 1, c: 'var(--ink3)' }).line([cx, base], [wall, base], { dash: '3 4', w: 1, c: 'var(--ink3)' });
    q.arc([cx, base], 46, 0, G_, { c: 'var(--ink2)' }).text([cx + 52, base - 14], `${f(G_, 1)}°`, { bold: 1, c: 'var(--ink)' });
    // The force on a panel, square to it, and its two parts
    const c0 = at(0.62 * b, -1), F = narrow() ? 46 : 64, n = [Math.sin(G_ * deg), Math.cos(G_ * deg)];
    q.arrow(c0, [c0[0] + F * n[0], c0[1] - F * n[1]], { w: 2, c: 'var(--ink)' }).arrow(c0, [c0[0], c0[1] - F * n[1]], { w: 2, c: 'var(--a)' }).arrow(c0, [c0[0] + F * n[0], c0[1]], { w: 2, c: 'var(--b)' });
    q.text([cx, base + 44], `pitch: area × cos² = ${f(h, 0)} cm²`, { at: 'middle', c: 'var(--a)' }).text([wall + 8, (base + at(b)[1]) / 2 - 8], 'yaw and roll:', { c: 'var(--b)' }).text([wall + 8, (base + at(b)[1]) / 2 + 9], 'area × sin²', { c: 'var(--b)' }).text([wall + 8, (base + at(b)[1]) / 2 + 26], `= ${f(v, 0)} cm²`, { c: 'var(--b)' });
    block(el, figure('What each panel gives in pitch and in yaw', q.html(), `From behind, to scale. A panel meets a change of angle of attack, or of sideslip, with one factor of cos or sin, and its force tilts with the other. Hence the squares.`));
    const m = D.tail;
    if (m) block(el, '<h3>How much tail each limit asks for, at each angle</h3>', div => {
      // The area at which a limit is just met, between the sizes that were computed
      const areaAt = (key, limit) => m.angles.map((_, i) => { const y = m[key][i]; for (let j = 0; j + 1 < y.length; j++) if ((y[j] - limit) * (y[j + 1] - limit) <= 0) return 1e4 * m.area * (m.sizes[j] + (m.sizes[j + 1] - m.sizes[j]) * (limit - y[j]) / (y[j + 1] - y[j])); return null; });
      const sm = areaAt('static_margin', D.asked.static_margin), rc = areaAt('roll_control', L.roll_control_min), tw = areaAt('boom_twist', L.boom_twist_max), A0 = 1e4 * m.area, y = [0.68 * A0, 1.47 * A0];
      const most = m.angles.map((_, i) => Math.max(sm[i] ?? (m.static_margin[i][0] > D.asked.static_margin ? y[0] : y[1]), rc[i] ?? (m.roll_control[i][0] > L.roll_control_min ? y[0] : y[1])));
      chart(plotDiv(div), { xtitle: 'Angle of the panels to the horizontal [deg]', panelPx: narrow() ? 250 : 300, mr: narrow() ? 12 : 170, x: { range: [m.angles[0], m.angles[m.angles.length - 1]] }, panels: [{
        title: 'Area of both panels [cm²]', y: { range: y },
        traces: [{ x: m.angles, y: most, type: 'scatter', mode: 'lines', line: { width: 0 }, hoverinfo: 'skip' }, { x: m.angles, y: m.angles.map(() => y[1]), type: 'scatter', mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: rgba(t.ctx, 0.13), hoverinfo: 'skip' },
          line(m.angles, sm, t.a, { name: 'static margin' }), line(m.angles, rc, t.b, { name: 'roll control' }), line(m.angles, tw, t.ink2, { name: 'boom twist', line: { color: t.ink2, width: 1.8, dash: 'dash' } }), mark(s.vtail_dihedral, A0, t.ink, 'the optimum')],
        labels: narrow() ? [] : [{ xs: m.angles, ys: sm, text: `static margin ${pct(D.asked.static_margin, 0)}%: at least`, color: t.a }, { xs: m.angles, ys: rc, text: `roll control ${f(L.roll_control_min, 2)}: at least`, color: t.b }, { xs: m.angles, ys: tw, text: `boom twist ${f(L.boom_twist_max, 0)}°: at most`, color: t.ink2 }],
        ann: [label(s.vtail_dihedral, A0, 'the optimum', t.ink, { xanchor: 'center', xshift: 0, yshift: -16 }), label(46, 0.94 * y[1], 'enough tail for both', t.ink2, { xanchor: 'center', xshift: 0 })],
      }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">${narrow() ? `<b class="a">Blue: static margin ${pct(D.asked.static_margin, 0)}%, at least. </b><b class="b">Orange: roll control ${f(L.roll_control_min, 2)}, at least.</b> Dashed: boom twist ${f(L.boom_twist_max, 0)}°, at most. ` : ''}The optimum’s airplane with another tail of the same outline, each glide trimmed again; the balance point and all else held. In the whole problem the balance point and the wing move too.</p>`);
    });
    const a = runs.static_margin;
    block(el, `<h3>The whole airplane solved again with another static margin</h3>${comparison(['Static margin held', 'V-tail angle [deg]', MEAN], a.map(r => [`${pct(r[0], 0)}%`, f(r[1], 1), f(r[2], 1)]))}<p class="meta">Less pitch to hold turns the panels up. All three with the pitch from rudder held to 1.3°.${SINCE}</p>`);
    sweep(el, 'vtail_dihedral');
    rows(el, {
      sets: `Three limits that all act. Static margin (${price('static_margin')}) wants a flat V, roll by rudder (${price('roll_control')}) a steep one, and the least area that meets both is where their lines cross. The boom’s twist caps the area from above, just there.`,
      changed: `The area has to grow, either way, and with it drag, mass at the end of the boom, and the boom’s twist. Of the free bounds, 15° and 60°, neither acts.`,
      sure: 'The trade is computed. Its weakest part is the pair of rules: the methods differ by several points in static margin, and roll control is a rule of thumb.', see: [atLink('design', 'why-vtail-shape', 'tail area'), atLink('design', 'why-boom', 'boom'), sheetLink(/^V-tail panel/), sheetLink(/tail adapter/)],
    });
  };

  INSIDE.span = el => {
    sweep(el, 'span');
    rows(el, {
      sets: `A longer wing sinks slower straight ahead, and faster in the turn, where its inner tip flies slowest. Between the two the objective is nearly flat, so the small weight on span chooses: ${f(0.1 * O.weights.span, 1)} points for each 10 cm, as much as ${f(0.1 * O.weights.span * O.point, 1)} mm/s of sink. No bound on span acts.`,
      tried: 'A fixed 1.50 m was not used: a preference that is held as a limit hides its price.',
      sure: 'Computed. The flatness is the safe part of it; where the bottom lies moves with the models.', see: [sheetLink(/^General/), atLink('design', 'problem', 'the objective')],
    });
  };

  INSIDE['motor'] = el => rows(el, {
    sets: 'The concept. A discus launch gets its height from a hard spin by the wing tip, and the wing has to be built for it. This one is thrown gently and climbs by itself, as often as it likes.',
    tried: 'No hand-launched version was sized. What can be said is the price of the mass.',
    changed: ok(perGram) ? `Each gram costs about ${f(perGram, 1)} mm/s of least sink (computed for 5 g). Motor, bolts and propeller are ${f(1e3 * (p.mass_motor + p.mass_motor_bolts + p.mass_propeller), 1)} g, so about ${f(1e3 * perGram * (p.mass_motor + p.mass_motor_bolts + p.mass_propeller), 0)} mm/s by that slope. They also balance the tail, so the real gain is smaller.` : '',
    sure: 'Judged.', see: [tabLink('propulsion', 'Propulsion')],
  });

  const fullPower = key => { const c = get(d, 'power', 'climb'), x = d.power.fastest; return c ? c.power[key][c.throttle.indexOf(x.throttle)][c.airspeed.indexOf(x.airspeed)] : null; };
  INSIDE['motor-choice'] = el => rows(el, {
    sets: 'It was at hand, weighed, and is sold in one set with the receiver. The climb was then a limit for the airplane, not a reason to look for a motor.',
    tried: 'Bigger motors, other windings and a gear, by the same model, on this airplane as it is. None was sized with the airplane.',
    changed: `At full throttle it turns ${pct(fullPower('motor_efficiency'), 0)}% of its electric power into shaft power, and the propeller was chosen small to let it turn fast. What a gear or a bigger motor would change is on ${atLink('propulsion', 'other-drives', 'Propulsion')}.`,
    sure: 'Mass: weighed. Resistance: fitted to one published static test, with another propeller. Heat in the pod: not computed.', see: [tabLink('propulsion', 'Propulsion'), sheetLink(/propeller/)],
  });

  INSIDE.propeller = el => {
    const A = D.drag_areas, drag = get(d, 'polar', 'min_sink'), q = 0.5 * 1.225 * drag.speed ** 2, sink = a => 1e3 * q * a * 1e-4 * drag.speed / (K.mass * G);
    rows(el, {
      sets: `The drag of a stopped propeller. By its drag area alone, the rigid 5 × 3 in one adds ${f(sink(A.rigid_propeller), 0)} mm/s to the least sink; folded, this one adds ${f(sink(A.folded), 1)}. Its diameter and pitch are for the height per charge. One print is its spinner, yoke and hub, as no folding tractor propeller is sold for a bare 1.5 mm shaft.`,
      tried: `Blades of 4.1 to 5.5 in that are sold, and printed ones: ${atLink('propulsion', 'better-drive', 'climb and height of each')}. Printed ones lose more to drag than a free choice of size gains.`,
      changed: `With twice the drag of all small parts (${f(A.small, 1)} cm² as modeled), the least sink rises by ${f(1e3 * (pk.what_if.find(r => /small parts/.test(r[0]))[2] - drag.sink_rate), 0)} mm/s.`,
      sure: 'The folded drag is an estimate by hand. The thrust is by blade elements fitted to measured small propellers; the bench test checks it.', see: [tabLink('propulsion', 'Propulsion'), sheetLink(/propeller/), tabLink('assumptions', 'Assumptions')],
    });
  };

  INSIDE.battery = el => {
    sweep(el, 'battery_capacity');
    rows(el, {
      sets: `The receiver takes one cell, and ${f(p.battery_capacity / 3.6, 0)} mAh is sold by several makers. It was held, and so the height per charge, ${f(p.total_ascent, 0)} m against ${f(L.total_ascent_min, 0)} m asked, is more than the limit needs. Above the limit height still counts in the objective: ${f(O.weights.height * Math.LN2, 1)} points for each doubling.`,
      changed: ok(perGram) ? `100 mAh weigh ${f(1e3 * D.cell_per_100, 1)} g, so 100 mAh less gains about ${f(1e3 * D.cell_per_100 * perGram, 0)} mm/s of least sink by mass alone, and loses ${f(36000 / p.battery_capacity, 0)}% of the charge.` : '',
      sure: 'The mass is a fit through cells that are sold, within about 0.7 g.', see: [tabLink('performance', 'Performance'), tabLink('propulsion', 'Propulsion')],
    });
  };

  INSIDE.brick = el => rows(el, {
    sets: 'Receiver, 5 A speed controller, two linear servos and a 3-axis gyro on one board of 32 × 24 mm. Separate parts of that kind weigh more with their wires.',
    tried: 'The same board is sold without the 3-axis gyro. The airplane was sized to fly with the stick held without its help: no limit here counts on it. It works against turning alone: it knows no level, and holds no trim or heading.',
    changed: `The servos must each push ${f(pk.linkage.test, 0)} g over ${f(pk.linkage.needed_stroke, 1)} mm, ${f(1.5, 1)} times the computed load. If they do not, the tail’s throw at speed is what gives.`,
    sure: 'Mass: weighed. Force: not published, so it is the first thing to test. Nor is it published how far the gyro moves the surfaces for a rate of turn.', see: [tabLink('build', 'Build'), tabLink('assumptions', 'Assumptions')],
  });

  INSIDE['motor-tilt'] = el => {
    const w = wide(), x0 = -0.2, x1 = narrow() ? 0.2 : 0.25, k = w / (x1 - x0), X = x => (x - x0) * k, Z = z => (narrow() ? 92 : 112) - z * k, H = narrow() ? 138 : 164, q = drawing(w, H, 'The thrust line with and without the motor’s tilt, and the balance point');
    sideView(q, X, Z, { noTail: true });
    const z = x => D.motor_z + (x - P.x_nose) * Math.tan(P.motor_down * deg), at = z(cg) - D.z_cg;
    q.line([X(x0), Z(D.motor_z)], [X(x1), Z(D.motor_z)], { dash: '5 4', c: 'var(--ink3)', w: 1.2 }).line([X(x0 + 0.01), Z(z(x0 + 0.01))], [X(x1 - 0.01), Z(z(x1 - 0.01))], { c: 'var(--b)', w: 1.8 });
    q.dot([X(cg), Z(D.z_cg)], 5, 'var(--ink)').text([X(cg) + 9, Z(D.z_cg) + 15], 'CG', { c: 'var(--ink)', bold: 1 });
    q.text([X(x1) - (narrow() ? 74 : 120), Z(z(x1 - (narrow() ? 0.08 : 0.04))) - 8], `thrust, ${f(P.motor_down, 0)}° down`, { at: 'end', c: 'var(--b)' }).text([X(x1) - 4, Z(D.motor_z) + 20], 'thrust along the boom', { at: 'end', c: 'var(--ink3)' });
    block(el, figure('Where the thrust passes the balance point', q.html(), `To scale. Along the boom it would pass ${f(mm(D.z_cg - D.motor_z), 0)} mm under the CG; tilted, it passes ${f(Math.abs(mm(at)), 0)} mm ${at > 0 ? 'over' : 'under'} it.`));
    rows(el, {
      sets: `The simulator. With the stick held at full power, the nose rose slowest at ${runs.motor_tilt[2]}° of ${runs.motor_tilt[0]} to ${runs.motor_tilt[1]}° that were flown, ${EARLIER}.`,
      tried: 'To the side: 1 to 2° left was the best, by a sum of large parts that cancel, so its sign is not sure. It is left at 0°, with printed shims for 2° either way.',
      changed: 'Between 6 and 12° the elevator that may be mixed in with the throttle hardly changes. No tilt that was tried lets it climb at full throttle with the stick let go.',
      sure: 'Simulated. The effect of the propeller’s stream on the wing’s root and the tail is in the simulator and not in the optimizer.', see: [tabLink('steady', 'Stability'), sheetLink(/propeller/)],
    });
  };

  ///// The wing's shape

  const ribsFigure = () => {
    const w = wide(), k = (w - 30) / halfTip, X = y => 14 + k * y, rib = P.wing_station_eta, x0 = Math.min(...g.wing.map(v => v.le[0])), q = drawing(w, k * 0.24 + 58, 'The right half of the wing from above, with its ribs and chords'), Y = x => 24 + k * (x - x0);
    q.poly([...g.wing.map(v => [X(v.le[1]), Y(v.le[0])]), ...[...g.wing].reverse().map(v => [X(v.te[1]), Y(v.te[0])])], { c: 'var(--a)', fill: 'var(--a)', a: 0.12 });
    q.path(g.wing.map(v => [X(v.le[1]), Y(v.le[0] + P.spar_x_over_c * v.chord)]), { c: 'var(--ink2)', w: 1.6 });
    rib.forEach((e, i) => {
      const v = g.wing.reduce((a, b) => (Math.abs(b.le[1] - e * halfTip) < Math.abs(a.le[1] - e * halfTip) ? b : a));
      q.line([X(v.le[1]), Y(v.le[0])], [X(v.le[1]), Y(v.te[0])], { c: 'var(--ink3)', w: 1 });
      if (!narrow() || i % 2 === 0 || i === rib.length - 1) q.text([X(v.le[1]), Y(v.le[0]) - 7], f(mm(v.chord), 0), { at: i ? (i === rib.length - 1 ? 'end' : 'middle') : 'start', c: 'var(--ink)' });
    });
    q.text([X(0.02), Y(P.spar_x_over_c * root.chord) + 16], 'spar', {});
    return figure('The right half from above: chord at the ribs [mm]', q.html());
  };
  INSIDE.chord = el => {
    block(el, ribsFigure());
    rows(el, {
      sets: `Slow flight wants area. The limit on the other side is the glide ratio of ${f(L.LD_min, 0)} at twice ${V0}, which acts on the whole airplane: ${price('LD')}. The chords fall nearly as two straight tapers, the outer one steeper.`,
      changed: `The wing flies at a lift coefficient of ${f(p.CL, 2)} at least sink and a Reynolds number of ${f(p.reynolds / 1e3, 0)},000 on its mean chord, so both less area and less chord cost section drag at once.`,
      sure: 'Computed. Section drag at so low a Reynolds number is the largest doubt of the design.', see: [sheetLink(/half plan/), tabLink('aerodynamics', 'Aerodynamics'), tabLink('assumptions', 'Assumptions')],
    });
  };
  INSIDE['concave-chord'] = el => rows(el, {
    sets: `A rule of the designer: the chord never grows outward, d²c/dy² ≤ 0, and edges bend only at ribs, so that each bay is a flat panel with straight sticks. It acts at ${D.multipliers.multiplier_wing_chords_concave.filter(x => x > 5e-5).length} of the ${P.wing_chords.length - 1} ribs’ bends.`,
    tried: `Left free, the chord dipped ${span_(runs.dip)} mm at the first rib, and the tip was wider than its bay led to. The optimizer did that to score on the rule for the stall, not for lift.`,
    changed: `Filling the dip cost no sink that could be told from noise. The multipliers say the same: ${price('wing_chords_concave')}.`, sure: 'Computed.', see: [atLink('design', 'why-chord', 'the chords'), sheetLink(/half plan/)],
  });
  INSIDE.sweep = el => { sweep(el, 'wing_sweep'); rows(el, {
    sets: 'Not known. Sweep moves the wing’s lift aft of the root, where the pod and the mount want it, and it changes how the wing twists; the two were not told apart.',
    tried: 'Solutions with slightly different limits came out between ' + span_(runs.sweeps).replace(' to ', ' and ') + '°.', changed: 'No record of a study.', sure: 'The optimizer’s answer, unexplained.', see: [sheetLink(/^General/)],
  }); };
  INSIDE['rib-bays'] = el => {
    const b = D.lines.bays, t = theme();
    block(el, '<h3>Pull of the film that the trailing-edge strip stands</h3>', div => chart(plotDiv(div), { xtitle: 'Bays in each half of the wing', panelPx: narrow() ? 180 : 210, mr: 20, x: { tickvals: b.n, range: [b.n[0] - 0.4, b.n[b.n.length - 1] + 0.4] }, panels: [{ title: `Times the assumed pull${narrow() ? '' : ', before the strip tips over between two ribs'} [–]`, y: { range: [0, 1.05 * maxOf(b.factor)] }, shapes: [hline(b.asked, t.ctx)], traces: [line(b.n, b.factor, t.ctx, { mode: 'lines+markers', marker: { size: 8, color: b.n.map(x => (x === P.wing_station_eta.length - 1 ? t.a : t.ctx)) } })], ann: [label(b.n[0], b.asked, `asked: ${f(b.asked, 1)}`, t.ink2, { yanchor: 'bottom' }), label(P.wing_station_eta.length - 1, b.factor[b.n.indexOf(P.wing_station_eta.length - 1)], 'built', t.a, { xshift: 9 })] }] }));
    sweep(el, 'rib_bays');
    rows(el, { sets: 'The film shrinks, pulls the thin strip forward between the ribs, and past a length the strip tips over and warps. Seven is the first count that stands the factor asked.', tried: `${list(runs.bays.map(x => f(x[0], 0)))} bays, ${EARLIER}: ${list(runs.bays.map(x => f(x[1], 1)))} mm/s, less apart than two starts of the solver.`, changed: 'Hours and strength change, sink does not.', sure: `The tipping is computed; the film’s pull, ${f(pk.film_limits.assumed / 1e6, 0)} MPa, is assumed.`, see: [sheetLink(/edge strips/), tabLink('strength', 'Structure'), tabLink('assumptions', 'Assumptions')] });
  };
  INSIDE.washout = el => {
    const t = theme(), eta = g.stations, y = eta.map(e => e * P.span / 2), twist = e => { const st = P.wing_station_eta, i = Math.min(st.length - 2, st.filter(x => x <= e + 1e-9).length - 1); return P.wing_twists[i] + (P.wing_twists[i + 1] - P.wing_twists[i]) * (e - st[i]) / (st[i + 1] - st[i]); };
    const own = eta.map(twist), fast = p.envelope_twists.flat().slice(-eta.length), st = d.stall, used = (q, side) => q.strips[side].cl_stall.map((c, i) => 100 * c / q.strips[side].cl_max[i]);
    const lab = (xs, ys, text, color) => ({ xs, ys, text, color }), T = [['as built', own, t.ctx], [`at ${f(p.speed, 1)} m/s`, own.map((v, i) => v + p.twist[i]), t.a], [`at ${f(maxOf(p.envelope_speeds), 1)} m/s`, own.map((v, i) => v + fast[i]), t.b]];
    const sy = st.straight.eta.map(e => e * P.span / 2), S = [['straight', used(st.straight, 'right'), t.a], ['turn, inner half', used(st.turn, 'right'), t.b]];
    block(el, '<h3>Twist, and where the stall begins</h3>', div => {
      chart(plotDiv(div), { xtitle: 'Distance from the root along the span [m]', panelPx: narrow() ? 170 : 190, mr: narrow() ? 74 : 130, panels: [
        { title: 'Twist, nose up [deg]', traces: T.map(([n, v, c]) => line(y, v, c, { name: n })), labels: T.map(([n, v, c]) => lab(y, v, n, c)) },
        { title: narrow() ? 'Lift used as the stall begins [% of most]' : 'Lift of each section as the first one stalls [% of the most it can give]', y: { range: [60, 103] }, traces: S.map(([n, v, c]) => line(sy, v, c, { name: n })), labels: S.map(([n, v, c]) => lab(sy, v, n, c)), shapes: [hline(100, t.ctx)] }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">In straight flight the stall begins ${f(100 * st.straight.eta_stall, 0)}% of the way out, and the outer wing still has lift to hold the wings level. In the ${f(L.turn_bank_angle, 0)}° turn the inner wing stalls first, ${f(100 * st.turn.eta_stall, 0)}% of the way out.</p>`);
    });
    const b = pk.build_twist;
    rows(el, { sets: `The rule for the stall, NACA TN 713’s with a margin: ${price('stall_progression')}. Against it stands the drag of a twisted wing.`, tried: `A weight on the twist’s smoothness ten times the default. Without it the first rib stood ${span_(runs.proud, 1)}° proud of its neighbors for a gain within the solver’s scatter.`,
      changed: b ? `1° more at both tips costs ${f(1e3 * b.sink_more, 1)} mm/s of least sink; 1° less gains ${f(-1e3 * b.sink_more_up, 1)} and brings the tips nearer their stall.` : '', sure: 'Computed with section data that do not see the step of the open bottom. The air adds its own washout, more the faster it flies.', see: [tabLink('strength', 'Structure'), sheetLink(/board plan/)] });
  };
  INSIDE.dihedral = el => {
    const w = wide(), k = (w - 20) / (2 * halfTip), cx = w / 2, h = g.wing[g.wing.length - 1].le[2], H = k * h + 54, base = H - 24, q = drawing(w, H, 'The wing from ahead, with its dihedral'), near = narrow() ? 0.3 : 0.5;
    for (const side of [1, -1]) q.line([cx, base], [cx + side * k * halfTip, base - k * h], { c: 'var(--a)', w: 4 });
    q.line([cx, base], [cx + k * halfTip, base], { dash: '4 4', c: 'var(--ink3)', w: 1 }).arc([cx, base], near * k * halfTip, 0, P.wing_dihedral, {}).text([cx + near * k * halfTip + 6, base - (narrow() ? 3 : 8)], `${f(P.wing_dihedral, 1)}°`, { bold: 1, c: 'var(--ink)' });
    q.dim([cx + k * halfTip, base], [cx + k * halfTip, base - k * h], '').text([cx + k * halfTip - 8, base - k * h * 0.22], `${f(mm(h), 0)} mm`, { at: 'end' }).text([cx, base + 18], `${f(mm(2 * halfTip), 0)} mm from tip to tip`, { at: 'middle' });
    block(el, figure('The wing from ahead, to scale', q.html()));
    const m = D.dihedral, t = theme();
    if (m) block(el, '<h3>What the dihedral does</h3>', div => {
      const limit = Math.LN2 / L.spiral_time_to_double_min, col = [t.b, t.a, t.ctx, t.ctx], name = r => `${f(r, 1)} V₀`, S = m.ratios.map((_, j) => m.spiral.map(r => r[j])), rc = m.angles.map(a => s.roll_control * a / P.wing_dihedral);
      chart(plotDiv(div), { xtitle: 'Dihedral [deg]', panelPx: narrow() ? 170 : 200, mr: narrow() ? 50 : 90, panels: [
        { title: narrow() ? 'Spiral [1/s]: below the line, as asked' : 'Spiral mode [1/s]; dotted: the limit, a bank that halves within 4 s', traces: S.map((v, j) => line(m.angles, v, col[j], { name: name(m.ratios[j]), line: { color: col[j], width: j < 2 ? 2.3 : 1.5 } })), labels: S.map((v, j) => ({ xs: m.angles, ys: v, text: name(m.ratios[j]), color: col[j] })), shapes: [hline(limit, t.ctx), hline(0, t.ctx, 'solid'), vline(P.wing_dihedral, t.ctx)] },
        { title: 'Roll by rudder, V<sub>v</sub> B [–]; dotted: at least 0.15', traces: [line(m.angles, rc, t.a)], shapes: [hline(L.roll_control_min, t.ctx), vline(P.wing_dihedral, t.ctx)], ann: [label(P.wing_dihedral, 0.01, 'the design', t.ink2, { xanchor: 'right', xshift: -5, yanchor: 'bottom' })] }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">The optimum’s airplane with another dihedral, its trims and all else held. At 0.9 ${V0}, next to the stall, the spiral stands on its limit; faster, it has room. The airplane as built, flown nearer to its stall there, misses that limit (<a href="#tab=design&at=missed">above</a>).</p>`);
    });
    sweep(el, 'wing_dihedral');
    const rc = runs.roll_control;
    rows(el, { sets: `Roll by rudder (${price('roll_control')}) and the spiral at 0.9 ${V0} (${price('spiral')}). Roll by rudder is the tail’s volume times <i>B</i> = arm × dihedral / (span × C<sub>L</sub>), so dihedral stands in for tail.`,
      tried: `Polyhedral was not computed. A straight spar of one strip cannot pass a second break, and a second joint of the root’s kind weighs about ${f(D.brace.mass * 1e-9 * pk.joint.thickness * pk.joint.height * 2 * (pk.joint.y1) * 1e3, 1)} g a side in plate alone, besides its work.`,
      changed: `The lift of a wing with dihedral is tilted: at ${f(P.wing_dihedral, 1)}° the span seen from above is ${f(100 * (1 - Math.cos(P.wing_dihedral * deg)), 1)}% shorter than the wing. Raising the roll limit to ${f(rc[0], 2)} cost ${rc[1]} to ${rc[2]} mm/s, ${EARLIER}.`,
      sure: `The value of V<sub>v</sub> B counts the fin by its side force, which a slender panel makes more of: without that factor of ${f(D.fin_effectiveness, 2)} it is ${f(p.roll_control / D.fin_effectiveness, 3)}, near the 0.1 that Drela calls marginal. In the simulator it banks and circles on its rudder.`, see: [tabLink('steady', 'Stability'), sheetLink(/root joint/)] });
  };
  INSIDE.airfoils = el => {
    const w = wide(), k = w - 8, q = drawing(w, narrow() ? 92 : 150, 'The section at the root and at the tip, at the same width'), draw = (a, y, c, text) => { q.poly(a.map(([x, z]) => [4 + k * x, y - k * z]), { c, fill: c }); q.text([w - 6, y - k * 0.03 - (narrow() ? 6 : 10)], text, { at: 'end', c }); }, r = g.wing_airfoil_figures;
    draw(g.wing_airfoil, narrow() ? 32 : 52, 'var(--a)', `root: ${pct(r.root.thickness)}% thick, ${pct(r.root.camber)}% camber`);
    draw(g.wing_tip_airfoil, narrow() ? 82 : 132, 'var(--b)', `tip: ${pct(r.tip.thickness)}%, ${pct(r.tip.camber)}%`);
    block(el, figure('The two sections that the wing is blended from', q.html()));
    const w20 = pk.what_if[0];
    rows(el, {
      sets: `Least drag over the whole band of speeds, both airs and the turn, within four rules. A nose of at least ${f(mm(D.nose_radii[0]), 1)} mm radius acts at the root and the tip (${price('leading_edge_radius')}); so do a top without a hollow, which the film would bridge, and a rib tail of ${f(mm(L.rib_tail_depth_min), 1)} mm at the tip. The fourth makes the nose round: both sides leave it with the same curvature.`,
      tried: 'The AG13, 5.8% thick, on the 2023 airplane. An optimum with a nose of 0.06% of the chord was rejected: it rode a spike 2° wide in NeuralFoil’s polar.',
      changed: `If the real sections have 20% more drag, the least sink rises by ${f(1e3 * (w20[2] - d.polar.min_sink.sink_rate), 0)} mm/s, more than any choice on this tab gains.`,
      sure: 'Behind the spar the lower side is the underside of the film, and the step there is not in the section model, except as an added drag. NeuralFoil’s error at these Reynolds numbers is not known.', see: [tabLink('aerodynamics', 'Aerodynamics'), sheetLink(/Section at the root/), tabLink('assumptions', 'Assumptions')],
    });
  };

  ///// The wing's structure

  // The section at the root: what is closed, open, and carries; `tail`: the ribs' own edge named
  const section = (which = 'root', o = {}) => {
    const c = get(d, 'construction', 'sections', which);
    if (!c) return '';
    const w = wide(), k = (w - 16) / c.chord, X = x => 8 + k * x, base = narrow() ? 74 : 92, Z = z => base - k * z, H = base + (narrow() ? 74 : 84), q = drawing(w, H, `The wing’s section at the ${which}, to scale`), xs = c.x_spar, n = (c.rib.length - 1) / 2;
    const top = c.rib.slice(0, n + 1).reverse(), low = c.rib.slice(n), nose = pts => pts.filter(v => v[0] <= xs), aft = pts => pts.filter(v => v[0] >= xs), P2 = pts => pts.map(([x, z]) => [X(x), Z(z)]);
    q.poly(P2([...nose(top), ...nose(low).reverse()]), { c: 'var(--a)', fill: 'var(--a)', a: 0.28, w: 2 });
    q.poly(P2([...aft(top), ...aft(low).reverse()]), { c: 'var(--ink3)', fill: 'var(--context)', a: 0.14, w: 0.8 });
    q.path(P2(aft(top)), { c: 'var(--a)', w: 2 });
    for (const z of [c.z_cap_top, c.z_cap_bottom]) q.line([X(xs - c.cap_width / 2), Z(z)], [X(xs + c.cap_width / 2), Z(z)], { c: 'var(--ink)', w: 3 });
    q.line([X(xs), Z(c.z_cap_top)], [X(xs), Z(c.z_cap_bottom)], { c: 'var(--ink)', w: 1.5 });
    const qx = 0.25 * c.chord, foot = base + 20;
    q.arrow([X(qx), Z(c.z_cap_top) - 4], [X(qx), Z(c.z_cap_top) - 46], { c: 'var(--b)', w: 2 }).text([X(qx) - 7, Z(c.z_cap_top) - 34], 'lift', { at: 'end', c: 'var(--b)' });
    q.text([X(xs) + 8, Z(c.z_cap_top) - 16], narrow() ? `spar, ${pct(P.spar_x_over_c, 0)}%` : `spar, ${pct(P.spar_x_over_c, 0)}% of the chord`, { c: 'var(--ink)' });
    q.dim([X(qx), foot - 2], [X(xs), foot - 2], '').text([X(xs) + 6, foot + 2], `arm ${f(mm(xs - qx), 0)} mm`);
    q.text([X(0.04 * c.chord), foot + 24], narrow() ? 'D-box: closed' : 'D-box: closed balsa, stiff in twist', { c: 'var(--a)' }).text([X(0.97 * c.chord), foot + 24], narrow() ? 'film on top, open below' : 'film on top, open below: the ribs’ tails stand in the air', { at: 'end' });
    if (o.tail) { const m = low.filter(v => v[0] > 0.9 * c.chord)[0]; q.text([X(0.97 * c.chord), foot + 42], `rib’s depth falls evenly to ${f(mm(L.rib_tail_depth_min), 0)} mm`, { at: 'end', c: 'var(--ink3)' }); if (!m) return ''; }
    return figure(`The section at the ${which}, ${f(mm(c.chord), 0)} mm long, to scale`, q.html());
  };
  INSIDE['open-bottom'] = el => {
    block(el, section());
    block(el, `<h3>Three wings, each solved with its whole airplane</h3>${comparison(['Wing', 'Least sink [mm/s]', 'Sink in the turn [mm/s]', 'All-up mass [g]', 'Hours for the wing'], runs.constructions.map(r => [r[0], f(r[1], 0), f(r[2], 0), f(r[3], 1), f(r[4], 1)]))}<p class="meta">On an earlier version of the design, before the flow behind the step was taken as turbulent; the differences are what counts.</p>`);
    const step = k => pk.what_if.find(r => r[0].includes(k))[2];
    rows(el, { sets: 'Hours and repair. Sink does not tell the three apart. One film less saves mass and work, and a broken rib can be reached from below.',
      tried: 'Cast foam, a hot-wired core, and molded skins. The molded ones weigh about twice as much at this size, as the thinnest skins are already too strong.',
      changed: `Covering the bottom adds ${f(runs.constructions[1][3] - runs.constructions[0][3], 0)} g. The step’s own drag is uncertain by a factor of three either way: that moves the least sink between ${signed(1e3 * (step('low end') - d.polar.min_sink.sink_rate), 0)} and ${signed(1e3 * (step('high end') - d.polar.min_sink.sink_rate), 0)} mm/s.`,
      sure: 'The drag of the step is an estimate from a shear balance; no measurement of one like it was found. What the open bottom does to lift, pitching moment and stall is not modeled.', see: [sheetLink(/Section at the root/), tabLink('assumptions', 'Assumptions'), atLink('design', 'why-film', 'the film')] });
  };
  INSIDE.dbox = el => {
    const q = D.lines.sheet, t = theme();
    block(el, '<h3>Divergence speed with each balsa sheet that is sold, all else held</h3>', div => bars(div, q.t.map((x, i) => ({ name: `${f(mm(x), 2)} mm (1/${f(0.0254 / x, 0)} in)`.replace('1/21', '3/64'), value: q.speed[i], text: `${f(q.speed[i], 1)} m/s, ${f(1e3 * q.mass[i], 1)} g`, color: i ? t.ctx : t.a })), 'Divergence speed [m/s]', t, { room: narrow() ? 2 : 1.3, shapes: [{ type: 'line', x0: D.lines.required, x1: D.lines.required, y0: 0, y1: 1, yref: 'paper', line: { color: t.b, width: 1.2 } }] }));
    rows(el, { sets: `The stock: no thinner balsa sheet is sold. It makes the closed nose, which alone holds the wing in twist. The line is the ${f(D.lines.required, 1)} m/s required, 1.2 times the dive speed.`, tried: `The next sheet would put divergence far off, for ${f(1e3 * (q.mass[1] - q.mass[0]), 0)} g, about ${f(1e3 * (q.mass[1] - q.mass[0]) * perGram, 0)} mm/s by mass alone. The whole airplane was not solved with it.`,
      changed: `The margin is thin: with balsa ${f(100 * (1 - pk.soft_balsa.share), 0)}% softer the vortex lattice gives ${f(pk.soft_balsa.divergence_speed, 1)} m/s. So the pilot’s limit is ${f(pk.never.speed, 1)} m/s until the finished nose has been measured in twist.`, sure: `Stiffness from a handbook’s ratios. In a pull-up the sheet buckles at about ${f((1 + 1) / 2 / ((1 - Math.min(...p.wing_dbox_buckling_1g)) / (1 + Math.min(...p.wing_dbox_buckling_1g))), 1)} g; what the wing does in twist after that is not known.`, see: [tabLink('strength', 'Structure'), sheetLink(/Section at the root/)] });
  };
  INSIDE.spar = el => rows(el, { sets: 'The smallest strip of carbon and the riblets’ own sheet. One layer runs the whole span.', tried: 'Two layers inboard, and two everywhere, were solved and not taken up. Thin rods would stand higher stress than the strip, which is not needed.',
    changed: `Nothing asks for more cap. The web is the part near its limit: with balsa 25% weaker its factor of safety at ${f(L.n_limit, 1)} g falls from ${f(1.5 / ((1 - Math.min(...p.wing_web_shear_strength)) / (1 + Math.min(...p.wing_web_shear_strength))), 2)} to ${f(0.75 * 1.5 / ((1 - Math.min(...p.wing_web_shear_strength)) / (1 + Math.min(...p.wing_web_shear_strength))), 2)}.`,
    sure: 'Computed along the span, each way to fail on its own. The caps end at the centerline, and there the plate of the root joint takes over.', see: [sheetLink(/Spar schedule/), tabLink('strength', 'Structure'), atLink('design', 'why-brace', 'the root joint')] });
  INSIDE['spar-position'] = el => {
    block(el, section());
    const q = D.lines.place, t = theme(), x = q.x.map(v => 100 * v), here = 100 * P.spar_x_over_c;
    block(el, '<h3>What moving the spar does, all else held</h3>', div => { chart(plotDiv(div), { xtitle: 'Spar position [% of the chord]', panelPx: narrow() ? 160 : 180, mr: 24, panels: [
      { title: `Divergence speed [m/s]; dotted: the ${f(D.lines.required, 1)} required`, y: { range: [0, 26] }, traces: [line(x, q.speed, t.a, { mode: 'lines+markers' })], shapes: [hline(D.lines.required, t.ctx), vline(here, t.ctx)], ann: [label(here, 24, 'the design', t.ink2)] },
      { title: 'Change of the least sink, by drag alone [mm/s]', traces: [line(x, q.sink.map(v => 1e3 * v), t.b, { mode: 'lines+markers' })], shapes: [hline(0, t.ctx), vline(here, t.ctx)] }] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">By the optimizer’s strip theory. The lift acts at 25%. What it twists the wing about is not the spar itself (${atLink('strength', 'loads-along', 'the axis of twist')}), but moves with it.</p>`); });
    sweep(el, 'spar_x_over_c');
    rows(el, { sets: 'Drag pulls the spar aft: ahead of it the lower side is closed and its flow can stay laminar, behind it the step makes it turbulent. Divergence, and the depth left for the web at the tip, hold it forward.', changed: 'Aft of about a third of the chord it would need a thicker nose sheet.', sure: 'Where the lift acts is the weak number: 3% of the chord farther forward takes the vortex lattice’s divergence to ' + f(pk.lift_ahead.divergence_speed, 1) + ' m/s.', see: [atLink('design', 'why-dbox', 'the D-box'), tabLink('strength', 'Structure')] });
  };
  INSIDE.ribs = el => {
    block(el, section('root', { tail: true }));
    const h = pk.handling;
    rows(el, { sets: `A thumb, stiff grass, a sleeve. As built, a push of ${f(h.rib_down[0], 0)} to ${f(h.rib_down[1], 0)} g down on the trailing edge at a rib breaks it. Only the top edge of a rib’s tail is in the air’s way, so its depth was free to follow the bending: it falls in a straight line from the spar to ${f(mm(L.rib_tail_depth_min), 0)} mm.`,
      tried: 'Sheet of 3/32 in: no gain at the tip, where the depth is the limit. Of 1/32 in: too weak to handle.', changed: `Going from 1/32 to 1/16 in cost ${f(runs.thicker_ribs[0], 1)} g and ${f(runs.thicker_ribs[1], 1)} mm/s, ${EARLIER}.`, sure: 'The loads are computed, not tested. The thinnest tail that the knife cuts is judged.', see: [sheetLink(/^Ribs, full size/), tabLink('repairs', 'Repairs')] });
  };
  INSIDE['trailing-edge'] = el => rows(el, { sets: 'The strip of the spar caps, used again. It is stiff in the chord’s plane, against the film, and only 0.3 mm thick in the air.', tried: 'A balsa edge was not compared on this wing.', changed: `It keeps its factor of ${f(D.lines.bays.asked, 1)} up to ${f((pk.film_limits.limits.find(r => r[0] === 'te_strip_tipping') || [0, 0])[1] / 1e6, 1)} MPa in the film, where ${f(pk.film_limits.assumed / 1e6, 0)} is assumed.`, sure: 'Computed on an assumed pull: shrink a trial frame first.', see: [sheetLink(/edge strips/), atLink('design', 'why-rib-bays', 'rib spacing'), tabLink('assumptions', 'Assumptions')] });
  INSIDE.film = el => {
    const a = D.films[0];
    rows(el, { sets: `A thickness that is sold, and easy to handle; no record of a study. Its stiffness is used ${f(100 * (1 - Math.min(...p.wing_covering_taut_1g)) / (1 + Math.min(...p.wing_covering_taut_1g)), 0)}% in staying taut at 1 g, so strength does not ask for it.`, changed: `${f(1e6 * a.t, 0)} µm film would save ${f(1e3 * a.saved, 1)} g, about ${f(1e3 * a.saved * perGram, 1)} mm/s, pull less on the ribs, and tear sooner.`, sure: 'Judged. The tension after shrinking is assumed.', see: [tabLink('build', 'Build'), tabLink('repairs', 'Repairs')] });
  };
  INSIDE.brace = el => {
    const j = pk.joint, n = narrow(), w = n ? 350 : 640, k = (w / 2 - 10) / 17, H = n ? 130 : 180, cx = w / 2, cy = H - (n ? 44 : 50), a = P.wing_dihedral * deg, q = drawing(w, H, 'The root joint from ahead: a flat plate in a shallow V between the spar caps'), cap = 0.3, gap = j.height / 2 + 0.05;
    const at = (y, z, side) => [cx + side * k * (y * Math.cos(a) - z * Math.sin(a)), cy - k * (y * Math.sin(a) + z * Math.cos(a))], bar = (y0, y1, z0, z1, side, o) => q.poly([at(y0, z0, side), at(y1, z0, side), at(y1, z1, side), at(y0, z1, side)], o);
    for (const side of [1, -1]) { bar(0, 16.5, gap, gap + cap, side, { c: 'var(--ink)', fill: 'var(--ink)', a: 1, w: 0.5 }); bar(0, 16.5, -gap - cap, -gap, side, { c: 'var(--ink)', fill: 'var(--ink)', a: 1, w: 0.5 }); bar(0, j.y1, -j.height / 2, j.height / 2, side, { c: 'var(--a)', fill: 'var(--a)', a: 0.4, w: 1 }); }
    q.line([cx, 8], [cx, H - 26], { dash: '4 4', c: 'var(--ink3)', w: 1 }).text([cx, H - 8], n ? `plate ${f(j.y1, 0)} mm into each half; caps stop` : `the caps stop here; the plate runs ${f(j.y1, 1)} mm into each half`, { at: 'middle' });
    q.text([cx, cy - k * 3.4 - 2], `plate, ${f(j.height, 2)} mm deep`, { at: 'middle', c: 'var(--a)' }).text(n ? [w - 4, 14] : [w - 8, 16], 'spar cap', { at: 'end', c: 'var(--ink)' });
    block(el, figure('The joint from ahead, to scale', q.html()));
    rows(el, { sets: `The ultimate load. It carries ${f(j.moment, 2)} N·m across the break. The glue on the caps uses ${f(100 * j.bond_asked / j.bond_margin, 0)}% of what is allowed and the plate ${f(100 * j.plate_asked / j.plate_margin, 0)}%, with margins of ${f(j.bond_asked, 1)} and ${f(j.plate_asked, 2)} and CS-22’s fitting factor of ${f(j.fitting_factor, 2)} on top of the ultimate load. A ply of thin glass in the glue keeps the plate off the caps: aluminium on carbon corrodes where it gets damp.`,
      tried: `Plywood is too weak. Carbon plate loses strength where the arms run across its fibers, ${f(P.wing_dihedral, 0)}° off: about 320 of 500 MPa (judged). Aluminium 6061 has little more than half the strength of 7075-T6.`,
      changed: `The depth between the caps was made a limit of the optimizer: ${price('root_joint')}.`, sure: `The glue’s ${f(j.bond_strength / 1e6, 0)} MPa is judged. Break a trial joint before the wing is joined.`, see: [sheetLink(/root joint/), tabLink('strength', 'Structure'), tabLink('assumptions', 'Assumptions')] });
  };
  // The pylon behind the wing's seat, in two shapes: each from the left, and from behind
  const pylonTails = el => {
    const t = D.pylon_tails, n = narrow(), w = n ? 350 : 720, x0 = t.x_nose - 5, x1 = t.x_tail + (n ? 30 : 36), k = w / (x1 - x0), H = (t.top - t.boom[0] + 14) * k;
    const view = (v, name) => {
      const q = drawing(w, H, `The pylon from the left and from behind: ${name}`), X = x => (x - x0) * k, Z = z => (t.top + 9 - z) * k, yc = X(t.x_tail + (n ? 17 : 20)), rear = v.rear, blunt = v.blunt > 0;
      q.poly([[X(x0), Z(t.boom[0] + 0.8)], [X(x1 - (n ? 27 : 30)), Z(t.boom[0] + 0.8)], [X(x1 - (n ? 27 : 30)), Z(t.boom[1] - 0.8)], [X(x0), Z(t.boom[1] - 0.8)]], { c: 'var(--ink3)', fill: 'var(--ink3)', w: 0.8 });
      q.poly([[X(t.x_nose), Z(t.boom[0])], [X(t.x_tail), Z(t.boom[0])], ...v.end.map(([x, z]) => [X(x), Z(z)]), ...[...t.seat].reverse().map(([x, z]) => [X(x), Z(z)])], { c: 'var(--a)', fill: 'var(--a)', a: 0.25 });
      q.path(t.seat.map(([x, z]) => [X(x), Z(z) - 1.5]), { c: 'var(--ink)', w: 2 }).text([X(t.x_nose) + 4, Z(t.seat[0][1]) - 21], 'the wing’s underside');
      q.poly([...rear.map(([y, z]) => [yc + k * y, Z(z)]), ...[...rear].reverse().map(([y, z]) => [yc - k * y, Z(z)])], blunt ? { c: 'var(--b)', fill: 'var(--b)', a: 0.5 } : { c: 'var(--a)', fill: 'var(--a)', a: 0.5 });
      q.path([...Array(25).keys()].map(i => { const a = i / 12 * Math.PI, r = (t.boom[1] - t.boom[0]) / 2; return [yc + k * r * Math.cos(a), Z((t.boom[0] + t.boom[1]) / 2 + r * Math.sin(a))]; }), { w: 1 });
      return q.text([yc, 14], n ? 'rear' : blunt ? `${f(v.blunt, 1)} cm² face the rear` : 'from behind', { at: 'middle', c: blunt ? 'var(--b)' : undefined }).html();
    };
    const u = t.upright, o = t.sloping, more = [v => v.glide, v => v.hoerner].map(x => (x(u) - x(o)) * t.sink_per_area[0] + (ok(perGram) ? perGram * (u.mass - o.mass) : 0)).sort((a, b) => a - b);
    block(el, `<h3>Its tail: upright, or sloping down to the boom</h3>${figure('As built: as high as the ribs allow, closing to an edge', view(u, 'upright'))}${figure('Cut by a slope from the seat’s end to the boom', view(o, 'sloping'))}
      ${table(['Pylon', num('Drag area in the glide, NeuralFoil [cm²]'), num('by Hoerner’s data [cm²]'), num(`Turn, ${f(t.sideslip, 0)}° of sideslip, NeuralFoil [cm²]`), num('Mass behind the seat [g]')], [['Upright', u], ['Sloping', o]].map(([name, v]) => row([name, f(v.glide, 2), f(v.hoerner, 2), f(v.turn, 2), f(v.mass, 2)])))}
      <p>In the glide the two sink alike: the upright tail by ${signed(more[0], 2)} to ${signed(more[1], 2)} mm/s against the sloping one, its mass counted. The methods differ on the slope: NeuralFoil lets the flow close behind a blunt end, and Hoerner’s measured base drag does not. What decides is strength. A wing tip pushed up or down twists the pylon on the boom. Upright sides and roof take ${f(t.rear[0], 0)} N·mm of that to the rear ring of glue; behind a slope the sleeve alone takes ${f(t.rear[1], 0)}.</p>
      <p>Sides, roof and sleeve are two printed lines thick. A sleeve of one line between its two rings of glue would save at most ${f(t.thinner, 1)} g${ok(perGram) ? `, or ${f(t.thinner * perGram, 1)} mm/s` : ''}, but the margin in twist would fall from ${f(t.twisted[0], 1)} to ${f(t.twisted[1], 1)}, and a finger would dent it onto the boom. So it stays.</p>
      <p class="meta">Both are sums over level slices of the strut between boom and wing, each as a section of its own, as if it were endless. For the two shapes side by side that will do. But the strut is ten times as long as it is high, so at a sideslip the air goes under it, and the sections’ stall does not come: the model of the airplane counts ${f(t.modeled, 1)} cm² in the turn, by the drag of very low wings. Left out: the flow down the slope, the corners with boom and ribs, and the open bottom of the wing above. The ribs’ tails do not touch the pylon, so it cannot push on them.</p>`);
  };
  INSIDE['wing-mount'] = el => {
    block(el, `${comparison(['Mount', 'Mass [g]', 'Drag area [cm²]', { wide: 'What a crash breaks first' }], runs.mounts.map(r => [r[0], f(r[1], 1), f(r[2], 1), words(r[3])]))}<p class="meta">Drawn and weighed in CAD for an earlier wing of 1.43 m. The chosen one, as built here, has ${f(D.pylon_tails.built[0], 1)} g and ${f(D.pylon_tails.built[1], 1)} cm².</p>`);
    pylonTails(el);
    rows(el, { sets: 'The load goes into the plate at the spar, and nothing crosses the thin trailing edge. The M2 screw in front is meant to break before the wing. The pylon is also what the hand holds.', changed: 'It slides 10 mm either way on the boom, so the balance is set with no ballast, and is glued last.', sure: 'Crash and handling loads are judged; so are most of its sizes.', see: [sheetLink(/wing mount/), tabLink('repairs', 'Repairs')] });
  };

  ///// The tail

  INSIDE.vtail = el => {
    block(el, `<h3>Five tails, each sized to the same rules</h3>${comparison(['Tail', 'Sink against the V [mm/s]', 'Tail’s mass with its mount [g]', { wide: 'In grass' }], runs.tails.map(r => [r[0], r[2] ? `${r[1] > 0 ? '+' : ''}${r[1]} ± ${r[2]}` : '0', f(r[3], 1), words(r[4])]))}<p class="meta">On an earlier version of the design, whose tail was larger and less slender; the mean of straight glide and turn, by four ways of counting, whose spread is the ±. Not repeated with today’s tail.</p>`);
    rows(el, { sets: 'The ground. No layout gains more sink than the methods can tell apart, and the V has nothing low but its roots.', tried: 'Two fins on a stabilizer, and a stabilizer that moves as a whole: not computed.', changed: 'A T-tail needs a crank and a second joint in the air, at the far end of the boom.', sure: 'That they come out even is a sound result, as the areas are nearly equal. The order among them is not.', see: [atLink('design', 'why-vtail-angle', 'the angle'), sheetLink(/^V-tail panel/)] });
  };

  INSIDE['tail-arm'] = el => {
    const w = wide(), x0 = -0.2, x1 = 0.73, k = w / (x1 - x0), X = x => (x - x0) * k, Z = z => 10 + k * (tailOut.le[2] + 0.01) - z * k, xt = cg + D.tail_arm, H = (narrow() ? 160 : 240), q = drawing(w, H, 'The airplane from the left with the tail’s arm'), y = H - 30;
    sideView(q, X, Z);
    q.dot([X(cg), Z(D.z_cg)], 4.5).text([X(cg) + 4, Z(D.z_cg) - 9], 'CG', { c: 'var(--b)' }).dot([X(xt), Z((tailIn.le[2] + tailOut.le[2]) / 2)], 4, 'var(--a)');
    for (const [x, z] of [[cg, D.z_cg], [xt, (tailIn.le[2] + tailOut.le[2]) / 2]]) q.line([X(x), Z(z) + 6], [X(x), y + 4], { dash: '3 3', w: 1, c: 'var(--ink3)' });
    q.dim([X(cg), y], [X(xt), y], `arm ${f(mm(D.tail_arm), 0)} mm`).text([X(x0) + 2, H - 4], `wing: area ${f(1e2 * p.wing_area, 1)} dm², mean chord ${f(mm(p.wing_mac), 0)} mm`, {});
    const A = 1e4 * g.vtail_area;
    block(el, figure('The tail’s arm, to scale', q.html(), `V<sub>h</sub> = area × cos² × arm / (wing area × mean chord) = ${f(p.horizontal_tail_volume, 3)}. V<sub>v</sub> = area × sin² × arm / (wing area × span) = ${f(p.vertical_tail_volume, 4)}. The area is ${f(A, 0)} cm², along the panels; the span, along the wing.`));
    rows(el, { sets: `The boom’s length, the pod that has to end ahead of the wing’s mount (${price('pod_clearance')}), static margin and roll by rudder.`, tried: `A floor of ${f(runs.tail_floor[0], 2)} on the horizontal volume, where sailplanes have 0.3 to 0.6, cost ${runs.tail_floor[1]} to ${runs.tail_floor[2]} mm/s ${EARLIER}. It was not adopted: the static margin is held directly.`,
      changed: 'A low horizontal volume leaves less damping in pitch and less room for an error of the neutral point. The short period stays overdamped, as the airplane is light for its wing.', sure: 'Pitching by gusts is not modeled in the optimizer. The simulator has it, and its flights chose among the candidates.', see: [tabLink('steady', 'Stability'), atLink('design', 'why-vtail-angle', 'the V-tail angle')] });
  };
  INSIDE.boom = el => {
    sweep(el, 'boom_length');
    const b = D.boom_twist;
    rows(el, { sets: `Two limits. Length: ${price('boom_length')}. Twist under ${f(b.rudder, 0)}° of rudder at 2 ${V0}: ${price('boom_twist')}. It was at hand, and it is used uncut.`,
      tried: `Both ${EARLIER}: a free length ran to ${span_(runs.free_boom, 2)} m, and a free diameter without the limit on twist gained ${runs.free_boom[2]} to ${runs.free_boom[3]} mm/s with a boom that rudder twisted by ${runs.free_boom[4]}°.`,
      changed: `Twisted by 5°, the tail turns ${f(100 * D.tail_moment_of_twist, 0)}% of the rudder’s side force into pitch. The limit is held at ${f(b.rudder, 0)}° of rudder, where the built airplane has ${f(b.twist, 1)}°. At the full travel of ${f(b.travel, 0)}° it is <b>${f(b.at_travel, 1)}°, over the ${f(L.boom_twist_max, 0)}°</b>.`,
      sure: `The twist is likely too high: the shear modulus is that of fibers along the tube alone, and a rolled tube with crossed plies is stiffer. Twist the real tube with a known weight. In strength it uses ${f(100 * b.strength, 0)}% with full throw at 2 ${V0}, which is what was checked. With the tail stalled at the dive speed, the load that the wing’s mount is sized for, it would be about ${f(100 * b.stalled_strength, 0)}%. Why the thick end stands in front is not on record; it is stiffest where it is clamped.`, see: [tabLink('strength', 'Structure'), sheetLink(/tail adapter/), atLink('design', 'why-tail-arm', 'the tail’s arm')] });
  };
  INSIDE['vtail-shape'] = el => {
    sweep(el, 'vtail_aspect_ratio');
    rows(el, { sets: `Roll by rudder sets the area. A slender panel makes more side force from the same area, so the aspect ratio goes to its cap, twice the 2023 tail’s: ${price('vtail_aspect_ratio_max')}. The cap is a judgment that stands in for flutter.`,
      tried: `The slender tail gained ${f(runs.slender, 1)} mm/s over one of the old aspect ratio, ${EARLIER}. Taper is worth 0 to 0.2 mm/s.`, changed: 'More slender is softer and, at the tip, hard to build: the ruddervator there is 17 mm wide.'.replace('17', f(mm((1 - [P.vtail_hinge_fraction].flat().at(-1)) * tailOut.chord), 0)),
      sure: 'The cap rests on no flutter calculation in the optimizer.', see: [tabLink('strength', 'Structure'), sheetLink(/^V-tail panel/)] });
  };
  INSIDE['vtail-panels'] = el => {
    const c = runs.core;
    sweep(el, 'vtail_core');
    rows(el, { sets: `A hand at the tip. A push of ${f(pk.handling.tail_tip, 0)} g breaks the 3 mm panel; ${c[1]} g broke one of 2 mm, ${EARLIER}. In flight, stalled at the dive speed, the glass uses ${f(100 * Math.max(...p.vtail_sheet_loads), 0)}% of its strength.`, tried: `${EARLIER.replace('on', 'On')}, balsa under glass and Rohacell under carbon came out as good as this; bare balsa sank ${runs.balsa_tail} mm/s more.`,
      changed: `2 mm would sink ${f(-c[0], 1)} mm/s less. Each gram back there needs more than two in the nose.`, sure: 'The foam’s strength is from memory of its data sheet and is to be checked.', see: [sheetLink(/^V-tail panel/), tabLink('repairs', 'Repairs')] });
  };
  INSIDE.hinge = el => { const h = runs.hinge, own = [P.vtail_hinge_fraction].flat().length > 1; rows(el, { sets: (own ? 'The optimizer: the fixed part and the ruddervator have their own chords at the root and at the tip.' : 'An older tail’s value.') + ' The line is straight and square to the boom, so one strip of tape is the whole hinge, and the horns stand along the flow.', tried: `Freed on the older, rectangular tail it went to about ${pct(h[0], 0)}% and gained ${h[1]} to ${h[2]} mm/s, for a third to two thirds more hinge moment.`, changed: 'More ruddervator gives more force for a degree, and loads the servos more.', sure: own ? 'The servos’ force, which bounds their load, is judged. NeuralFoil gives a narrow ruddervator less force than thin-airfoil theory does.' : 'Not optimized for this airplane.', see: [sheetLink(/^V-tail panel/)] }); };
  ///// The tail's small parts (feather/review/tail.py)

  const T = R.tail, perTailGram = T && perGram ? perGram * (1 + T.mount.ballast) : null;
  INSIDE['tail-cut'] = el => {
    if (!T) return;
    const c = T.cut, fore = minOf(c.pieces.fixed.map(v => v[0])), w = narrow() ? 340 : 420, k = (w - 4) / (c.chord - fore + 3), plan = drawing(w, k * (c.reach + 1) + 22, 'The right panel’s root from above, in its own plane');
    // Plan: across the page the chord, up the span
    const at = v => [2 + k * (v[0] - fore + 1), k * (c.reach + 1 - v[1])], fixed = c.pieces.fixed, moving = c.pieces.ruddervator, H = k * (c.reach + 1);
    plan.poly(fixed.map(at), { c: 'var(--ink2)', fill: 'var(--context)' }).poly(moving.map(at), { c: 'var(--a)', fill: 'var(--a)' });
    const edge = moving[moving.length - 1];
    plan.poly(c.horn.map(at), { c: 'var(--b)', fill: 'var(--b)', a: 0.3 });
    plan.line(at([0, edge[1]]), at(edge), { dash: '5 4', c: 'var(--b)' }).line([0, H], [w, H], { c: 'var(--ink3)', w: 1, dash: '10 4 2 4' }).text([4, H + 15], 'boom’s axis', { c: 'var(--ink3)' });
    plan.line(at([fore, c.sockets]), at([0, c.sockets]), { c: 'var(--ink3)', w: 1, dash: '3 3' }).text([at([fore + 1, 0])[0], at([0, c.sockets])[1] + 15], 'in its socket', { c: 'var(--ink3)' });
    plan.text(at([0.7 * fore, 32]), 'fixed part').text(at([4, 32]), 'ruddervator', { c: 'var(--a)' }).text(at([2, Math.max(...c.horn.map(v => v[1])) + 1.5]), 'horn’s foot', { c: 'var(--b)' });
    // From behind, both up
    const w2 = narrow() ? 340 : 300, k2 = narrow() ? 5.6 : 5, cx = w2 / 2, back = drawing(w2, k2 * 47 + 6, 'Both ruddervators from behind, at full throw into the V'), Y = v => 22 + k2 * (42 - v);
    back.line([cx, 20], [cx, k2 * 47 + 4], { c: 'var(--ink3)', w: 1, dash: '10 4 2 4' });
    for (const side of [1, -1]) {
      const pt = v => [cx + side * k2 * v[0], Y(v[1])];
      back.poly(c.behind.straight.sheet.map(pt), { c: 'var(--ink3)', fill: 'none', w: 0.8, dash: '3 3' }).poly(c.behind.up.sheet.map(pt), { c: 'var(--a)', fill: 'var(--a)' }).poly(c.behind.up.face.map(pt), { c: 'var(--a)', fill: 'var(--a)', a: 0.5 });
    }
    back.text([cx, 13], `${f(c.gap, 1)} mm between them`, { c: 'var(--ink)', at: 'middle' });
    block(el, `<div class="two"><div>${figure('The root, in the panel’s plane', plan.html(), `To scale. Dashed in orange: a square cut that clears as well. The toed-in one gives each ruddervator ${f(c.gain, 1)} cm² more, ${f(100 * c.share, 1)}% of it.`)}</div>
      <div>${figure(`From behind, both ${f(c.travel, 0)}° up`, back.html(), 'To scale. Dark: the cut itself. Dotted: both straight.')}</div></div>`);
    rows(el, {
      sets: `The gap with both up. A point of a ruddervator rises out of its panel in proportion to how far it is behind the hinge, and, in a V, comes closer to the other one by as much. At the hinge nothing moves, so there it may run in to the adapter’s sleeve. Both down they part, and with full rudder one goes down as the other goes up.`,
      tried: 'A square cut. It is no easier: either is one cut with a knife, along the template’s line.',
      changed: `A degree more of throw takes ${f(c.per_degree.throw, 1)} mm of the ${f(c.gap, 1)}, and a V that is a degree steeper on both sides ${f(c.per_degree.v, 1)}.${c.touch ? ` They touch at ${f(c.touch, 0)}°.` : ''}`,
      sure: `The corner inboard of the socket has no tape over ${f(c.corner.length, 0)} mm. It is a sandwich as stiff as the rest: the air of the dive bends it by less than a thousandth of a millimeter, and its own frequency is ${f(c.corner.frequency / 1e3, 0)} kHz.`, see: [sheetLink(/^V-tail panel/), atLink('design', 'why-tail-mount', 'the adapter’s rear end')],
    });
  };
  INSIDE['tail-mount'] = el => {
    if (!T) return;
    const m = T.mount, w = narrow() ? 330 : 400, k = w / 31, h = k * (m.high + 7), low = Math.min(...m.outline.map(v => v[1])), at = (v, side = 1) => [w / 2 + side * k * v[0], h - k * (v[1] - low + 1.2)], q = drawing(w, h, 'The adapter’s rear face from behind, with the ruddervators’ front edges that stand behind it');
    q.poly(m.outline.map(v => at(v)), { fill: 'var(--b)', c: 'var(--b)' });
    for (const side of [1, -1]) q.poly(m.sheets[0].map(v => at(v, side)), { c: 'var(--a)', fill: 'var(--a)', a: 0.75 });
    const [cx, cy] = at([0, 0]), R_ = k * m.boom[0];
    q.path([...Array(41).keys()].map(i => [cx + R_ * Math.cos(Math.PI * i / 20), cy + R_ * Math.sin(Math.PI * i / 20)]), { w: 1 }).text([cx, cy + 4], 'boom', { at: 'middle' });
    q.text([4, 16], 'blue: covered by the ruddervators', { c: 'var(--a)' });
    const NAMES = { toed: 'Flat, as built', square: 'Flat, with ruddervators cut square', cone: `A cone of ${f(m.slope, 0)}° behind the boom, between the ruddervators`, boat_tail: `A boat-tail of ${f(m.slope, 0)}° over the whole face, and shorter ruddervators` };
    const sink = a => 1e3 * m.sink_per_area * a, cost = x => (perTailGram && x.mass ? perTailGram * x.mass : 0);
    block(el, `${figure('The rear face, from behind', q.html(), `To scale. ${f(m.face, 0)} mm² in all, of which the ruddervators’ front edges, half a millimeter behind it, cover ${f(m.face - m.ways.toed.base, 0)}.`)}
      <h3>What a fairing would save, and cost</h3>${comparison(['Rear end', 'Face left [mm²]', 'Its drag area [cm²], and at most', 'Sink from that [mm/s]', 'It weighs [g]', 'Sink from that [mm/s]'],
      Object.entries(m.ways).map(([id, x]) => [NAMES[id], f(x.base, 0), `${f(x.drag, 2)}, ${f(x.most, 2)}`, `${f(sink(x.drag), 2)}, ${f(sink(x.most), 2)}`, x.mass ? f(x.mass, 2) : '', x.mass && perTailGram ? f(cost(x), 2) : '']))}
      <p class="meta">Drag: Hoerner’s base drag of a body, 0.029 / √(C<sub>f</sub>A/S), with the friction’s drag area ahead of it, C<sub>f</sub>A = ${f(m.friction, 1)} cm². It is small as the boom’s laminar boundary layer, some ${f(m.boundary, 0)} mm thick here by a flat plate’s rule, is as thick as the face is high. “At most” has no boundary layer, and a pressure 0.2 of the dynamic pressure below the air’s all over the face. Mass: one printed line thick${perTailGram ? `; a gram at the tail asks for ${f(m.ballast, 1)} more in the nose, and costs ${f(perTailGram, 1)} mm/s in all` : ''}.</p>`);
    rows(el, {
      sets: `The face costs ${f(sink(m.ways.toed.drag), 2)} mm/s of sink by Hoerner’s rule and ${f(sink(m.ways.toed.most), 2)} at most.${perTailGram ? ` A boat-tail costs ${f(cost(m.ways.boat_tail), 2)} by its weight, a cone behind the boom ${f(cost(m.ways.cone), 2)} for the ${f(sink(m.ways.toed.drag - m.ways.cone.drag), 2)} to ${f(sink(m.ways.toed.most - m.ways.cone.most), 2)} that it saves.` : ''} So nothing is added.`, tried: 'Closing the wake with what is there: the ruddervators run in behind the face.',
      changed: 'A flat end is also what the part stands on when it is printed, without supports.', sure: 'The base drag is uncertain by a factor of several, but even the most that it can be is too little to matter.', see: [sheetLink(/tail adapter/), atLink('design', 'why-tail-cut', 'the ruddervators’ roots')],
    });
  };
  INSIDE.horns = el => {
    const h = T && T.horns;
    if (!h) return;
    const ids = Object.keys(h.ways), least = x => Object.entries(x).reduce((a, b) => (b[1] < a[1] ? b : a)), most = 0.16, grams = n => `${f(Math.round(1000 * n / G / 10) * 10, 0)} g`;
    const picture = id => {
      const s_ = h.ways[id].section, w = narrow() ? 165 : 226, k = w / 14, top = 6.2, out = [];
      s_.cells.forEach(([y, z, dy, dz], i) => {
        if (z + dz / 2 > top) return;
        const m = s_.material[i], c = m === 1 ? `color-mix(in srgb, var(--b) ${f(100 * Math.min(1, s_.tension[i] / most), 0)}%, var(--rule2))` : m === 2 ? 'var(--a)' : 'var(--context)';
        out.push(`<rect x="${f(k * (y - dy / 2 + 7), 2)}" y="${f(k * (top - z - dz / 2), 2)}" width="${f(k * dy + 0.3, 2)}" height="${f(k * dz + 0.3, 2)}" fill="${c}"/>`);
      });
      const H = k * (top + 0.9);
      return `<figure style="margin:0;max-width:${w}px"><p class="dgt" style="min-height:4.1em;display:flex;align-items:flex-end">${h.names[id].name}</p><svg class="dg" viewBox="0 0 ${f(w, 0)} ${f(H, 0)}" style="max-width:${f(w, 0)}px" role="img" aria-label="Section: ${h.names[id].name}">${out.join('')}</svg></figure>`;
    };
    block(el, `<h3>What a knock from the side does to the foam</h3><div style="display:grid;grid-template-columns:repeat(${narrow() ? 2 : 3},minmax(0,1fr));gap:10px 14px;max-width:760px">${ids.map(picture).join('')}</div>
      <p class="meta">Sections across the span, 1.4 mm behind the front of the foot, 14 mm wide; the force is at the hole, to the right, ${f(h.arm, 0)} mm over the panel’s outer face. Gray: the printed horn. Blue: epoxy. Orange: the foam’s tension, full at ${f(most, 2)} MPa for each newton.</p>
      ${comparison(['How the horn is held', 'A knock tears the foam at [N]', 'the skin at [N]', 'breaks the fin at [N]', 'Pulled straight off at [N]', 'The rod tears it off at [N]', 'Adds, a side [g]', 'Work for both [min]'],
        ids.map(id => { const q = h.ways[id].fails, rod = Math.min(...Object.entries(q).filter(([c]) => /^rod/.test(c)).map(([, v]) => Math.min(v.foam, v.skin))), b = least(q.knock)[0], n = key => (b === key ? `<b>${f(q.knock[key], 1)}</b>` : f(q.knock[key], 1)); return [h.names[id].name, n('foam'), n('skin'), n('fin'), f(Math.min(q.off.foam, q.off.skin), 1), f(rod, 1), h.ways[id].adds ? f(h.ways[id].adds, 3) : '', h.names[id].minutes ? f(h.names[id].minutes, 0) : '']; }))}
      <p class="meta">Linear finite elements of foam, both skins, glue, foot and fin (feather/analysis/horn.py). The foam tears where its tension, averaged over ${f(h.reach, 1)} mm, reaches ${f(h.strength.foam, 1)} MPa; that length follows from a toughness of ${f(h.toughness, 2)} MPa√m (judged). The skin holds ${f(h.strength.skin, 0)} MPa, the fin ${f(h.strength.fin, 0)} between its printed layers (judged). In bold: what gives way first.</p>`);
    const q = h.ways.foot.fails, n = h.ways.narrow.fails, rod = Math.min(...Object.entries(q).filter(([c]) => /^rod/.test(c)).map(([, v]) => v.foam));
    rows(el, {
      sets: `Hands, not the air. At full throw at the dive speed the rod pulls with ${f(h.air, 1)} N; a stalled servo with some ${f(h.stall, 0)} N (judged); pushed, the rod buckles at ${f(h.buckling, 1)}. It takes ${f(rod, 0)} N along the rod to tear the foot off. A knock from the side bends the horn over its narrow side, and there a foot 5 mm wide tears the foam at about the load that breaks the fin. With the wide one the fin goes first, at ${f(q.knock.fin, 1)} N (${grams(q.knock.fin)}), and the skin stays whole.`,
      tried: `The other ways in the table. The fin through a slot, as discus-launched gliders have it, holds the foam best, but the slot weakens the skin round it, and it is a cut that can go through the outer skin.`,
      changed: `A strip of the foot’s edge 1 mm wide that never took the glue starts to run at ${f(h.unbonded.foot, 0)} N; on the narrow foot at ${f(h.unbonded.narrow, 0)}.`,
      sure: `The foam’s strength is from memory of its data sheet, and the toughness is judged from like foams. So each horn is pulled before it flies: ${h.test.rod} g along its rod, both ways, and ${h.test.side} g from either side. The sun does not load it: the rods hold no spring force, so nothing creeps.`, see: [sheetLink(/tail adapter/), tabLink('repairs', 'Repairs')],
    });
  };
  INSIDE.throws = el => rows(el, { sets: `Judged. The ${f(L.turn_bank_angle, 0)}° turn takes ${f(Math.abs(p.turn_elevator), 1)}° up and ${f(Math.abs(p.turn_rudder), 1)}° of rudder, which add up on one side to ${f(Math.abs(p.turn_elevator) + Math.abs(p.turn_rudder), 1)}° and leave ${f(L.ruddervator_travel - Math.abs(p.turn_elevator) - Math.abs(p.turn_rudder), 1)}°.`,
    changed: `More throw would allow steeper turns, in which the model has the flow behind the hinge separate. It would also raise what full up elevator can do to the wing: above ${f(get(pk, 'pull_up', 'speed'), 1)} m/s that already overloads it.`, sure: 'Not studied.', see: [tabLink('steady', 'Stability'), tabLink('strength', 'Structure')] });
  INSIDE['tail-incidence'] = el => {
    const r = runs.rudder_pitch;
    block(el, `<h3>The whole airplane solved again with less pitch from rudder allowed</h3>${comparison(['Pitch from 10° of rudder, as elevator [deg]', 'Tail incidence [deg]', MEAN, 'Least sink [mm/s]', 'Sink in the turn [mm/s]'], r.map(x => [f(x[0], 1), minus(x[1], 1), f(x[2], 1), f(x[3], 0), f(x[4], 0)]))}${SINCE ? `<p class="meta">${SINCE}</p>` : ''}`);
    rows(el, { sets: `The limit on pitch from rudder, at 1.4 ${V0}: ${price('rudder_pitch')}. With both ruddervators well down in trim they stand on the bend of their lift curve. Then one side loses more than the other gains, and the nose rises with each rudder input. The designer found that in the simulator.`,
      changed: `At least sink the built airplane trims with ${minus(p.elevator, 1)}° of elevator, at ${f(p.envelope_speeds[1], 1)} m/s with ${f(p.envelope_elevators[1], 1)}°. Held to 1.0°, the airplane circled worse, as the turn’s up elevator then starts from higher.`, sure: 'The design’s trims and the simulator’s differ by about 2°.', see: [tabLink('steady', 'Stability'), sheetLink(/tail adapter/)] });
  };
  INSIDE.pushrods = el => rows(el, { sets: 'A rod in a guide pushes and pulls, so the servos rest at trim. The guides stand at most 95 mm apart, as the thin rod buckles between them.', tried: `Lines with return springs: the servo would hold ${runs.spectra[0]} g all through the glide, and 30 K of warming would move the ruddervator ${runs.spectra[1]}°. Rods inside the boom: asked for, no result on record.`, changed: 'Rods and guides add 0.5 cm² of drag area.', sure: `The play left, ${f(pk.linkage.play, 1)}° at the ruddervator, is computed from the fits.`, see: [sheetLink(/tail adapter/), tabLink('build', 'Build')] });

  ///// Balance, handling, loads

  INSIDE.cg = el => {
    const t = theme(), c = get(d, 'stability', 'cg_range');
    if (c) block(el, '<h3>What moving the balance point does</h3>', div => chart(plotDiv(div), { xtitle: narrow() ? 'Balance point, x [mm]' : 'Balance point behind the root’s leading edge [mm]', panelPx: narrow() ? 160 : 180, mr: 24, panels: [
      { title: `Static margin at least sink [%]; dotted: the ${pct(L.static_margin_min, 0)}% asked`, traces: [line(c.x_cg.map(mm), c.static_margin.map(v => 100 * v), t.a, { mode: 'lines+markers' })], shapes: [hline(100 * L.static_margin_min, t.ctx), vline(mm(cg), t.ctx), vline(mm(s.x_cg), t.ctx, 'dash')], ann: [label(mm(cg), 2, 'built', t.ink2, { xanchor: 'right', xshift: -4 }), label(mm(s.x_cg), 2, 'optimum', t.ink2)], y: { range: [0, 30] } },
      { title: `Sink at ${f(c.speed, 2)} m/s [mm/s]`, traces: [line(c.x_cg.map(mm), c.sink_rate.map(v => 1e3 * v), t.b, { mode: 'lines+markers' })], shapes: [vline(mm(cg), t.ctx), vline(mm(s.x_cg), t.ctx, 'dash')] }] }));
    const n = get(d, 'stability', 'neutral_points');
    rows(el, { sets: `Doubt about the neutral point. At least sink AeroBuildup gives ${pct(n.AeroBuildup.static_margin, 0)}% of margin, a lifting line ${pct(n.LiftingLine.static_margin, 0)}%, a vortex lattice ${pct(n.VortexLatticeMethod.static_margin, 0)}%. In very smooth air AeroBuildup itself falls to ${pct(Math.min(...d.stability_over_speed.polar_smooth.static_margin.filter(ok)), 1)}% at one speed.`, tried: 'Ballast in the nose: the optimizer was free to add it at a price, and never did.', changed: `Each millimeter aft takes about ${f(100 / mm(p.wing_mac), 1)} points of margin and gives back about ${f(1e3 * (p.sink_rate - s.sink_rate) / mm(s.x_cg - cg), 1)} mm/s of least sink. It is the cheapest thing to change after the first flights: fly it here, then move it aft in small steps.`, sure: 'Three methods give three answers; flights will settle it.', see: [atLink('design', 'built-and-optimum', 'the built airplane and the optimum'), tabLink('steady', 'Stability'), sheetLink(/Mass and CG/)] });
  };
  INSIDE.handling = el => {
    const a = runs.static_margin, b = runs.speed_margin;
    ['static_margin_min', 'speed_margin_min', 'roll_control_min'].forEach(k => sweep(el, k));
    block(el, `<h3>The whole airplane solved again with one limit changed</h3>${comparison(['Limits', MEAN], [...a.map(r => [`Static margin ${pct(r[0], 0)}%, speed stability 8%`, f(r[2], 1)]), ...b.map(r => [`Speed stability ${pct(r[0], 0)}%, static margin 16%`, f(r[1], 1)])])}<p class="meta">All with the pitch from rudder held to 1.3°.${O.earlier ? ` The optimum, held to ${f(runs.rudder_pitch[0][0], 1)}°, has ${f(1e3 * s.mean_sink, 1)} mm/s.` : SINCE}</p>`);
    rows(el, { sets: `The pilot’s attention: it is meant to hold a glide, a turn and a climb with the stick held. Together these limits cost ${f(runs.handling, 1)} mm/s of the mean sink; 5 to 10 had been allowed for them. Of 18 designs that differed in them, this one was chosen by its flights in the simulator with the stick held.`, tried: 'A limit on the spiral in the climb: it cost nothing and was left out.', changed: 'The table and the multipliers give the prices. The phugoid is not limited.', sure: 'The limits act on derivatives of a model that differs by several points of static margin from others. The simulator shares part of that model.', see: [tabLink('steady', 'Stability'), atLink('design', 'requirements', 'the limits')] });
  };
  INSIDE.turn = el => {
    sweep(el, 'turn_bank_angle');
    const th = ['early_morning', 'midday'].map(k => get(d, 'circling', k, 'best')).filter(Boolean);
    rows(el, { sets: 'The 2023 airplane climbed best at ' + runs.old_turn[0] + '° in a modeled morning thermal. Past about ' + runs.old_turn[1] + '° the flow behind its hinges separated.', changed: th.length === 2 ? `In the two thermals of ${tabLink('performance', 'Performance')}, this airplane climbs best at ${f(th[0].bank_angle, 0)} and ${f(th[1].bank_angle, 0)}°, flatter than the turn it was sized for.` : '', tried: window.Review.sweep ? '' : 'No other bank was solved for.', sure: `Judged. ${f(100 * O.turn_weight, 0)} of each 100 points for sink rest on it.`, see: [tabLink('performance', 'Performance'), atLink('design', 'problem', 'the objective')] });
    sweep(el, 'turn_weight');
  };
  INSIDE['load-factor'] = el => rows(el, { sets: 'CS 22.337 asks 5.3 g of a utility sailplane and CS 22.303 a factor of 1.5. At the top of its tested speeds, and in a 3 m/s gust there, the wing stalls at ' + f(get(d, 'structure', 'load_factor', 'n_stall'), 1) + ' g, so the limit just covers it.', tried: 'None.', changed: `It sizes the root joint, and nothing else of the spar: ${price('root_joint')}. Faster, full up elevator can pass it: ${f(get(pk, 'pull_up', 'speed'), 1)} m/s is the limit for that.`, sure: 'A rule for crewed sailplanes, by analogy. Landings are not in it.', see: [tabLink('strength', 'Structure')] });
  INSIDE['dive-speed'] = el => rows(el, { sets: `CS 22.335(f): 18 ∛(W/S) ∛(1/C<sub>D,min</sub>) in km/h, W/S in daN/m². Wing divergence, the tail’s panels and the D-box are sized by it, divergence up to ${f(L.aeroelastic_margin, 1)} times it.`, changed: `Only the wing’s divergence acts: ${price('wing_divergence')}. In a steep dive the airplane can pass the ${f(pk.never.speed, 1)} m/s that the pilot is given; nothing on board measures speed.`, sure: 'The formula was made for far larger airplanes.', see: [tabLink('strength', 'Structure')] });
  INSIDE.glue = el => { const w2 = pk.what_if.find(r => /twice as heavy/.test(r[0])); rows(el, { sets: 'Counted joints: about 10 mg of glue each, 8% of the wing’s parts; 1 g for the center joint and the tips; 1.1 g of small parts of the pod and tail; wear tape.', tried: 'Drela’s Bubble Dancer carries 4% of glue on a panel with three times the chord.', changed: `Each gram more costs about ${f(perGram, 1)} mm/s. One weighed wing of this size came out twice as heavy as its parts’ sum; that would cost ${f(1e3 * (w2[2] - d.polar.min_sink.sink_rate), 0)}.`, sure: 'All of it is estimated. Weigh each part as it is made.', see: [tabLink('masshours', 'Mass'), sheetLink(/Mass and CG/)] }); };
  INSIDE.jig = el => { const b = pk.build_twist; rows(el, { sets: `The designer ruled out a twist error of 1 to 2°; the aim is 0.25°. ${b ? `An error of ${f(b.one_half, 1)}° at one tip alone asks for ${f(b.rudder, 1)}° of rudder to fly straight.` : ''}`, tried: 'Foam cradles and V-blocks, for foam wings that were not chosen.', sure: 'The fits are judged, and the prints’ heights, which set the ribs’ angles, are to be measured with calipers before they are used.', see: [sheetLink(/section through the jig/), sheetLink(/board plan/), tabLink('build', 'Build')] }); };

  const card = (el, c) => {
    const box = document.createElement('details');
    box.className = 'why';
    box.id = `why-${c.id}`;
    box.innerHTML = `<summary><span class="what">${c.title}</span><span><b>${c.value}.</b> ${c.sentence}</span></summary><div></div>`;
    el.appendChild(box);
    box.ontoggle = () => { if (box.open && !box.dataset.drawn) { box.dataset.drawn = 1; INSIDE[c.id](box.lastElementChild); } };
  };
  const cards = el => {
    block(el, '<h2 id="decisions">Why it is as it is</h2><p>Each row is one decision, with its reason. Open it for what else was considered, what a change would do, and how sure it is. Where no study was made, it says so.</p>');
    for (const [group, list_] of Object.entries(D.cards)) {
      el.insertAdjacentHTML('beforeend', `<h3 class="whys">${group}</h3>`);
      list_.forEach(c => card(el, c));
    }
  };

  TABS.design = el => {
    const early = get(d, 'circling', 'early_morning', 'thermal', 'w_peak'), ms = d.polar.min_sink, bg = d.polar.best_glide;
    block(el, `${facts([
      ['Asked', `the least sink in still air, ${f(100 * (1 - O.turn_weight), 0)}% of it straight and ${f(100 * O.turn_weight, 0)}% in a ${f(O.bank, 0)}° turn, from an airplane that flies with the stick held, climbs on its own motor, and can be built at home`],
      ['Reached', `${f(ms.sink_rate, 2)} m/s at ${f(ms.speed, 1)} m/s, ${f(p.turn_sink_rate, 2)} m/s in the turn, best glide ${f(bg.LD, 0)} : 1, ${f(1e3 * K.mass, 0)} g with ${f(1e2 * p.wing_area, 0)} dm² of wing`],
      ['What limits it', `most of all the limits on ${list(priced().slice(0, 5).map(x => lower(x.name)))} (<a href="#tab=design&at=prices">what each costs</a>)`],
    ])}<p>It is for calm mornings, when thermals are weak${ok(early) ? ` (about ${f(early, 1)} m/s at their core in the model used here)` : ''} and start close to the ground. It climbs to ${f(d.power.mission_cheapest.heights[1], 0)} m or so on its motor, folds the propeller, and looks for lift. Sink decides whether it stays up, so sink is nearly all of the objective; height per charge, work and span are small terms in it, and the rest is held by limits.</p>`);
    problem(el);
    requirements(el);
    prices(el);
    moved(el);
    cards(el);
    extra(el, 'design', 'after-decisions');
  };
})();
