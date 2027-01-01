// What the airplane may do: the ladder of its critical speeds, its flight envelope of load factor and speed, and how near the wing is to twisting off (feather/review/envelope.py).
(function () {
  'use strict';
  const { add, kit, d, p, pk, L, R, air, table, num, words, facts, atLink, more, list, minus, upper } = window.Review;
  const { ok, f, maxOf, narrow, theme, rgba, block, row, label, hline, vline, chart, plotDiv, line } = kit;
  const E = R.envelope;
  const at = Object.fromEntries((E ? E.speeds : []).map(q => [q.key, q]));
  // For any chart over airspeed: {shapes, ann} for a panel of `kit.chart`, a vertical line with its short name at each of `keys` (feather/review/envelope.py, `_speeds`)
  window.Review.speeds = (keys, o = {}) => {
    const t = theme(), have = keys.map(k => at[k]).filter(Boolean), color = q => (q.kind === 'flight' ? t.ink2 : q.kind === 'limit' ? t.b : t.ink2);
    return {
      shapes: have.map(q => vline(q.speed, color(q), q.kind === 'limit' ? 'solid' : 'dot')),
      ann: o.label === false ? [] : have.map(q => label(q.speed, o.top ?? 1, q.short, color(q), { yref: 'domain', textangle: -90, xanchor: 'right', yanchor: o.from || 'top', xshift: -1, font: { color: color(q), size: 11 } })),
    };
  };
  if (!E) return;
  const COLOR = { flight: 'var(--a)', limit: 'var(--b)', requirement: 'var(--ink2)', aeroelastic: 'var(--ink2)' };
  const V = k => f(at[k].speed, 1);

  // The ladder: one axis, each speed's line with its name as a flag on it, in the first row where neither flag nor line touches another's
  function ladder(div) {
    const draw = () => {
      const W = Math.max(300, Math.min(1180, div.clientWidth || 800)), fs = W < 640 ? 12 : 13.5, rowH = fs + 7, left = 12, right = 14;
      const far = E.speeds.filter(q => q.speed > 15), shown = E.speeds.filter(q => q.speed <= 15), top = Math.ceil(maxOf(shown.map(q => q.speed))) + 0.5;
      const name = q => `${f(q.speed, q.kind === 'flight' ? 2 : 1)} ${q.short}`;
      const X = v => left + (v / top) * (W - left - right), band = 16;
      const wide = q => 0.56 * fs * name(q).length + 9;
      // Each in a row: below (nearer the axis than) it stands every flag whose line its own flag would cover. Of all the ways to turn the flags, right of their lines or, for `both`, left, the lowest
      const place = (items, both) => {
        let best = null;
        for (let turned = 0; turned < (both ? 2 ** items.length : 1); turned++) {
          const g = items.map((q, i) => { const x = X(q.speed), w = wide(q), flip = !!(turned >> i & 1); return { q, x, flip, a: flip ? x - w : x, b: flip ? x : x + w, r: null }; });
          if (g.some(o => o.a < 0 || o.b > W)) continue;
          for (let left = g.length, moved = true; left && moved;) {
            moved = false;
            for (const o of g.filter(q => q.r === null)) {
              const covered = g.filter(q => q !== o && q.x > o.a - 3 && q.x < o.b + 3);
              if (covered.some(q => q.r === null)) continue;
              o.r = 1 + Math.max(-1, ...covered.map(q => q.r));
              while (g.some(q => q !== o && q.r === o.r && q.a < o.b + 4 && q.b > o.a - 4)) o.r++;
              left--; moved = true;
            }
          }
          const cost = g.some(o => o.r === null) ? Infinity : 100 * Math.max(...g.map(o => o.r)) + g.reduce((s, o) => s + o.r, 0);
          if (cost < (best ? best.cost : Infinity)) best = { g, cost };
        }
        // On a phone there is no such way: a row each, the lines behind the flags they cross
        const order = [...items.filter(q => X(q.speed) < W / 2).reverse(), ...items.filter(q => X(q.speed) >= W / 2)];
        return best ? best.g : order.map((q, r) => ({ q, r, x: X(q.speed), flip: X(q.speed) >= W / 2 }));
      };
      const over = place(shown.filter(q => q.kind === 'flight'), false), under = place(shown.filter(q => q.kind !== 'flight'), true);
      const rows = g => 1 + Math.max(...g.map(q => q.r)), y0 = rows(over) * rowH + 8, y1 = y0 + band, H = y1 + 20 + rows(under) * rowH + 10;
      const end = (g, up) => (up ? y0 - 8 - g.r * rowH - rowH / 2 : y1 + 24 + g.r * rowH + rowH / 2);
      const stem = (g, up) => `<line x1="${g.x}" x2="${g.x}" y1="${up ? y0 : y1}" y2="${end(g, up) + (up ? -fs / 2 : fs / 2)}" stroke="${COLOR[g.q.kind]}" stroke-width="1.3"/>`;
      const flag = (g, up) => `<text x="${g.x + (g.flip ? -5 : 5)}" y="${end(g, up) + fs * 0.35}" text-anchor="${g.flip ? 'end' : 'start'}" style="fill:${COLOR[g.q.kind]};font-size:${fs}px;paint-order:stroke;stroke:var(--bg);stroke-width:5px">${name(g.q).replace(/^\S+/, '<tspan font-weight="650">$&</tspan>')}</text>`;
      const bar = (a, b, c, o) => `<rect x="${X(a)}" y="${y0}" width="${X(b) - X(a)}" height="${band}" fill="${c}" fill-opacity="${o}"/>`;
      const ticks = Array.from({ length: Math.floor(top / 2) + 1 }, (_, k) => 2 * k);
      div.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" style="max-width:100%;display:block" role="img" aria-label="Critical speeds on one axis in m/s: ${shown.map(q => `${q.short} ${f(q.speed, 1)}`).join(', ')}">
        ${[stem, flag].map(part => over.map(g => part(g, true)).join('') + under.map(g => part(g, false)).join('')).join('')}
        <rect x="${X(0)}" y="${y0}" width="${X(top) - X(0)}" height="${band}" fill="var(--panel)" stroke="var(--rule)"/>${bar(at.stall.speed, at.never.speed, 'var(--a)', 0.22)}${bar(Math.min(p.speed, ...p.envelope_speeds), maxOf(p.envelope_speeds), 'var(--a)', 0.5)}
        ${ticks.map(v => `<text x="${X(v)}" y="${y1 + 13}" text-anchor="middle" style="fill:var(--ink3);font-size:${fs - 1.5}px;paint-order:stroke;stroke:var(--bg);stroke-width:4px">${v}</text>`).join('')}</svg>
        <p class="meta">Airspeed [m/s]. Dark bar: the glides the airplane was designed at. Light bar: what the pilot may fly before the D-box has been tested. <span class="a">Above it, where it flies</span>; below, <span class="b">limits for the pilot</span> and what the wing was sized for.${far.length ? ` Off the axis: ${far.map(q => `${q.short}, ${f(q.speed, 0)} m/s`).join('; ')}.` : ''}</p>`;
    };
    draw();
  }

  add('performance', 'first', el => {
    block(el, '<h2 id="speeds">Critical speeds</h2>', div => {
      ladder(div.appendChild(document.createElement('div')));
      div.insertAdjacentHTML('beforeend', `<p>No glide reaches the dive speed of ${V('dive')} m/s. Straight down, with the drag of the trimmed glides, the airplane stops gaining speed at about ${f(E.straight_down, 1)} m/s. The dive speed comes from a rule for sailplanes, by wing loading and drag, and is only what stiffness and tail were sized for. The <b>never-exceed speed</b> is lower, because the wing would twist off at ${V('bad')} m/s if its balsa were softer and its lift farther forward than assumed. Structure has ${atLink('strength', 'vn', 'the loads at each speed')}.</p>`);
    });
    more(el, 'More: what each speed is, and how it was found', box => {
      box.innerHTML = table(['Speed', num('[m/s]'), 'What it is', 'How it was found'], E.speeds.map(q => row([q.name, f(q.speed, q.kind === 'flight' ? 2 : 1), words(q.what), words(q.how)])));
    }, 'speed-list');
  });

  // Faster than the glides it was designed at
  add('performance', 'after-glides', el => block(el, '<h2 id="fast-glides">Faster, up to the dive speed</h2>', div => {
    const t = theme(), q = d.polar, last = q.gamma.reduce((a, x, i) => (ok(x) ? i : a), 0), W = 9.81 * p.mass, drag = q.gamma.map(g => (ok(g) ? 1e3 * W * Math.sin(-g * Math.PI / 180) : null));
    const on = Array.from({ length: 30 }, (_, i) => q.speed[last] + (at.dive.speed - q.speed[last]) * i / 29), D = on.map(v => drag[last] * (v / q.speed[last]) ** 2);
    const first = q.confidence.findIndex((x, i) => ok(x) && x < L.confidence_min && q.speed[i] > p.speed), half = q.confidence.findIndex((x, i) => ok(x) && x < 0.5 && q.speed[i] > p.speed);
    const lines = window.Review.speeds(['sink', 'maneuvering', 'never', 'dive']), x = { range: [1.8, 1.04 * at.dive.speed] };
    const unsure = first < 0 ? [] : [{ type: 'rect', x0: q.speed[first], x1: x.range[1], y0: 0, y1: 1, yref: 'domain', fillcolor: rgba(t.ctx, 0.14), line: { width: 0 }, layer: 'below' }];
    div.insertAdjacentHTML('beforeend', `<p>At the never-exceed speed of ${V('never')} m/s the steady glide points ${f(E.steady_path, 0)}° down: the wing twists nose-down toward its tips, and its drag grows faster than the square of the speed. In level flight, full power would carry the airplane to about ${f(E.level_full_power, 1)} m/s.</p>`);
    chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', x, mr: 16, panelPx: narrow() ? 190 : 220, panels: [
      { title: 'Drag in a trimmed glide [mN]', h: 1.2, traces: [line(q.speed, drag, t.a, { line: { color: t.a, width: 2.3 } }), line(on, D, t.a, { line: { color: t.a, width: 1.6, dash: 'dash' } })], shapes: [...unsure, ...lines.shapes, hline(1e3 * W, t.ctx)],
        ann: [...lines.ann, label(5.5, 1e3 * W, 'the weight', t.ink2, { xanchor: 'left', yanchor: 'bottom' })], y: { range: [0, 1150 * W] } },
      { title: 'NeuralFoil’s confidence, the worst section’s [–]', h: 0.7, traces: [line(q.speed, q.confidence, t.a, { line: { color: t.a, width: 2.3 } })], shapes: [...unsure, ...lines.shapes, hline(L.confidence_min, t.ctx)], y: { range: [0, 1.02] } },
    ] });
    div.insertAdjacentHTML('beforeend', `<p class="meta">Ordinary air, the wing in the shape it takes at each speed. Shaded: the airfoil model’s confidence is under ${f(L.confidence_min, 1)}${half > 0 ? `; over ${f(q.speed[half], 1)} m/s it is under 0.5, and the drag is a rough guess` : ''}. Dashed: no glide was found to trim past ${f(q.speed[last], 1)} m/s, and the last drag coefficient is kept. At no lift in a vertical dive the drag would differ.</p>`);
  }));

  // Load factor against speed
  add('strength', 'first', el => {
    const spar = E.gives.find(q => /web/.test(q.name)), sheet = E.gives[0], sudden = maxOf(E.sudden.n), tested = E.measured.find(q => q[0] === 1);
    const interp = (xs, ys, x) => { const i = xs.findIndex((v, k) => k && v >= x && ok(ys[k]) && ok(ys[k - 1])); return i < 0 ? null : ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1]); };
    const reach = n => { const i = E.pull.findIndex(x => ok(x) && x >= n); return i < 1 ? null : E.speed[i - 1] + (E.speed[i] - E.speed[i - 1]) * (n - E.pull[i - 1]) / (E.pull[i] - E.pull[i - 1]); };
    const k = E.push.findIndex(x => ok(x) && x <= -E.sheet_below), pushes = k < 1 ? null : E.speed[k - 1] + (E.speed[k] - E.speed[k - 1]) * (-E.sheet_below - E.push[k - 1]) / (E.push[k] - E.push[k - 1]);
    const byHand = 1 + at.never.speed ** 2 * E.hand.effectiveness * (E.hand.travel + E.sudden.trim) * Math.PI / 180 / (9.81 * E.hand.arm);
    block(el, facts([
      ['Asked', `${f(E.limit, 1)} g at the limit and ${f(E.ultimate, 2)} at the ultimate load; no twisting off, flutter or reversal below ${f(at.required.speed, 1)} m/s`],
      ['Reached', `The first part of the spar breaks at ${f(spar.load_factor, 1)} g, by the numbers assumed. The wing twists off at ${V('divergence')} m/s`],
      ['What limits it', `Before the D-box is tested: its balsa’s stiffness, and ${f(sheet.load_factor, 1)} g, where its sheet buckles`],
    ]));
    block(el, '<h2 id="vn">Load factor and speed</h2>', div => {
      const t = theme(), n = narrow(), top = 13, low = -6.5, xs = Array.from({ length: 111 }, (_, i) => i / 10), Vs = E.stall_speed;
      const up = v => (v / Vs) ** 2, down = v => (v <= E.speed[0] ? E.least[0] * (v / E.speed[0]) ** 2 : interp(E.speed, E.least, v) ?? -99);
      const region = (V1, hi, lo) => { const g = xs.filter(v => v <= V1 + 1e-9); return [[...g, ...[...g].reverse()], [...g.map(v => Math.min(up(v), hi)), ...[...g].reverse().map(v => Math.max(down(v), lo))]]; };
      const area = ([x, y], color, a, name) => ({ type: 'scatter', x, y, mode: 'lines', fill: 'toself', fillcolor: rgba(color, a), line: { width: 0 }, hoverinfo: 'skip', name });
      const gust = s => xs.filter(v => v >= Vs).map(v => [v, Math.min(up(v), 1 + s * E.gust.relief * E.gusts[2].slope * v)]);
      const gustDown = xs.filter(v => v >= Vs).map(v => [v, Math.max(down(v), 1 - E.gust.relief * E.gusts[2].slope * v)]);
      const speeds = window.Review.speeds(['gentle', 'maneuvering', 'never', 'dive'], { top: 0.03, from: 'bottom' });
      const level = (y, text, color, o) => label(at.dive.speed - 0.12, y, text, color, { xanchor: 'right', yanchor: 'bottom', xshift: 0, ...o });
      div.insertAdjacentHTML('beforeend', `<p>A sudden full up elevator at the never-exceed speed of ${V('never')} m/s makes about <b>${f(sudden, 1)} g</b>, if nothing else pitches the airplane. It cannot reach the wing’s stall, at ${f(interp(E.full.speed, E.full.load_factor, at.never.speed), 0)} g: as it pitches up its tail swings down, and meets the air from below. The limits for the pilot leave this relief out, until flights have shown it.</p>`);
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', x: { range: [0, 11.1] }, mr: 14, panels: [{
        title: 'Load factor n [g]', traces: [
          area(region(tested ? tested[1] : at.never.speed, E.limit, E.negative), t.a, 0.13, 'after'), area(region(at.never.speed, sheet.load_factor, -E.sheet_below), t.a, 0.25, 'before'),
          line(xs, xs.map(up), t.ink, { name: 'stall', hovertemplate: 'the wing stalls: %{y:.1f} g at %{x:.1f} m/s<extra></extra>' }), line(xs.filter(v => down(v) > -90), xs.map(down).filter(y => y > -90), t.ink, { hovertemplate: 'the wing stalls upside down: %{y:.1f} g at %{x:.1f} m/s<extra></extra>' }),
          line(gust(1).map(q => q[0]), gust(1).map(q => q[1]), t.ctx, { line: { color: t.ctx, width: 1.5, dash: 'dot' }, hovertemplate: `a gust of ${E.gusts[2].speed} m/s: %{y:.1f} g<extra></extra>` }), line(gustDown.map(q => q[0]), gustDown.map(q => q[1]), t.ctx, { line: { color: t.ctx, width: 1.5, dash: 'dot' }, hovertemplate: 'the same, down: %{y:.1f} g<extra></extra>' }),
          line(E.speed, E.pull, t.a, { line: { color: t.a, width: 2.6 }, hovertemplate: 'full up elevator: %{y:.1f} g at %{x:.1f} m/s<extra></extra>' }), line(E.speed, E.push, t.a, { line: { color: t.a, width: 2.6 }, hovertemplate: 'full down elevator: %{y:.1f} g at %{x:.1f} m/s<extra></extra>' }),
        ],
        shapes: [hline(0, t.rule, 'solid'), hline(E.limit, t.b, 'solid'), hline(E.negative, t.b, 'solid'), hline(E.ultimate, t.b, 'dash'), hline(sheet.load_factor, t.ctx, 'dash'), hline(spar.load_factor, t.ctx, 'dash'), ...speeds.shapes],
        ann: [...speeds.ann, level(E.limit, `limit ${f(E.limit, 1)}`, t.b), level(E.ultimate, `ultimate ${f(E.ultimate, 2)}`, t.b), level(E.negative, `limit ${minus(E.negative, 2)} ${n ? '' : ' (ribs alone checked)'}`, t.b, { yanchor: 'top' }), level(sheet.load_factor, `${f(sheet.load_factor, 1)}: the D-box’s sheet buckles`, t.ink2, { yanchor: 'top' }), level(spar.load_factor, `${f(spar.load_factor, 1)}: the spar’s web breaks`, t.ink2),
          label(6, 8.7, 'the wing stalls', t.ink, { xanchor: 'right', xshift: -4 }), label(6.3, interp(E.speed, E.pull, 6.3), 'full up elevator', t.a, { xanchor: 'right', yanchor: 'bottom', xshift: 0 }),
          label(8.45, interp(E.speed, E.push, 8.45), 'full down elevator', t.a, { xanchor: 'center', yanchor: 'bottom', xshift: 0, yshift: 2 }), ...(n ? [] : [label(7.1, 1 + E.gust.relief * E.gusts[2].slope * 7.1, `a gust of ${E.gusts[2].speed} m/s`, t.ink2, { yanchor: 'top', xshift: 4 })])],
        y: { range: [low, top], dtick: 2 } }], panelPx: n ? 400 : 480 });
      const dive = E.dives.map(q => row([`${q.angle}°`, ...q.starts.map(s => (s.height == null ? 'never gets there' : `${f(s.height, 1)} m, in ${f(s.time, 1)} s`))]));
      div.insertAdjacentHTML('beforeend', `<p class="meta">Dark area: what the pilot may use before the wing has flown and the D-box has been tested; light area: after, if the sheet is as stiff as assumed (${tested ? `never faster than ${f(tested[1], 1)} m/s` : ''}). Load factors are about the whole airplane. Full elevator: the steady loop it holds, by AeroBuildup on the undeformed wing with the pitch rate of that loop; the motion into it, integrated with ${f(1e3 * E.apparent_mass, 0)} g of the air’s apparent mass, tops out at the same ${f(sudden, 1)} g. By hand, with no stability to help: 1 + V² τ Δδ / (g l) = ${f(byHand, 1)} g at ${V('never')} m/s, with τ = ${f(E.hand.effectiveness, 2)}, Δδ = ${f(E.hand.travel + E.sudden.trim, 0)}° and l = ${f(1e3 * E.hand.arm, 0)} mm.</p>
        <p><b>What protects the wing.</b> Nothing on board limits the throw or measures the speed. Full up elevator passes the limit of ${f(E.limit, 1)} g from about ${f(reach(E.limit), 1)} m/s on, and the ${f(sheet.load_factor, 1)} g at which the D-box’s sheet buckles from ${f(reach(sheet.load_factor), 1)}. Anything else that brings the wing to its stall at ${V('never')} m/s, such as rotor air or a hit, still breaks the spar. Downward the sheet buckles sooner, at ${f(E.sheet_below, 1)} g by the same formula, because the lower one is nearly flat; full down elevator gets there only ${ok(pushes) ? `from about ${f(pushes, 1)} m/s on` : 'past the speeds shown'}.</p>
        <p><b>Gusts.</b> At the never-exceed speed a gust of ${E.gusts[2].speed} m/s adds ${f(E.gust.relief * E.gusts[2].slope * at.never.speed, 1)} g. A wing that stays where it is would feel ρ U V a / (2 W/S), ${f(1 / E.gust.relief, 0)} times as much. But this airplane weighs so little that it rises with the gust within about ${f(1e3 * E.gust.follows, 0)} mm of flight, half a chord, while its lift still builds up (Küssner’s and Wagner’s functions, heave alone). CS 22.341’s formula, made for heavier airplanes, would leave ${f(100 * E.gust.alleviation, 0)}% of it, not ${f(100 * E.gust.relief, 0)}%.</p>
        <h3 style="margin-top:22px" id="dive-height">Height to reach ${V('never')} m/s</h3>${table(['Path below the horizon', ...E.dives[0].starts.map(s => num(`From ${f(s.start, 1)} m/s`))], dive)}<p class="meta">With the drag of the trimmed glides, on a straight path; bending the path down costs a little more. So ${f(E.dives[3].starts[0].height, 1)} m is enough: a stall that is not caught can use it.</p>`);
    });
    more(el, 'More: what gives way first in a pull-up', box => {
      box.innerHTML = `${table(['What', num('At [g]'), num('Over the limit load')], E.gives.map(q => row([upper(q.name), f(q.load_factor, 1), f(q.load_factor / E.limit, 1)])))}<p class="meta">No factor of safety in these: the load factor at which the stress is the strength assumed (the joint’s glue: 10 MPa, judged). The sheet’s buckling does not break the wing. ${atLink('strength', 'sizing', 'Every part, with the factors asked')}.</p>`;
    }, 'gives-way');
  });

  add('strength', 'before-more', el => block(el, '<h2 id="near-divergence">How near to twisting off</h2>', div => {
    const t = theme(), q = E.twist, lines = window.Review.speeds(['maneuvering', 'never', 'dive']), a = E.at, over = (x, y) => (x < 1 ? `${f(1 / (1 - x), 1)} times` : 'twists off');
    div.insertAdjacentHTML('beforeend', `<p>The lift twists the wing nose-up, and that twist makes more lift. What the same load twists it is 1 / (1 − q/q<sub>D</sub>) times the twist of a wing at a standstill, with q the dynamic pressure and q<sub>D</sub> that of the divergence speed. At the dive speed q/q<sub>D</sub> is ${f(a[2].nominal, 2)}: twist is already ${f(1 / (1 - a[2].nominal), 1)} times as large. At the never-exceed speed it is ${f(1 / (1 - a[1].nominal), 1)} times, and ${f(1 / (1 - a[1].bad), 1)} in the bad case.</p>`);
    chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', x: { range: [0, 11] }, mr: narrow() ? 20 : 120, panelPx: narrow() ? 200 : 230, panels: [{ title: 'Twist, over that of the same load without feedback [–]',
      traces: [line(q.speed, q.nominal, t.a, { line: { color: t.a, width: 2.3 } }), line(q.speed, q.bad, t.b, { line: { color: t.b, width: 2.3, dash: 'dash' } })],
      labels: [{ xs: q.speed, ys: q.nominal, text: 'nominal', color: t.a }, { xs: q.speed.filter(v => v < 7.3), ys: q.bad, text: 'bad case', color: t.b }], shapes: lines.shapes, ann: lines.ann, y: { range: [0, 6] } }] });
    div.insertAdjacentHTML('beforeend', table(['At', num('[m/s]'), num('q/q<sub>D</sub>, nominal'), num('Twist'), num('q/q<sub>D</sub>, bad case'), num('Twist')], a.map(x => row([upper(at[x.name].short), f(x.speed, 1), f(x.nominal, 2), over(x.nominal), f(x.bad, 2), over(x.bad)]))) +
      `<p class="meta">One mode of twist, with the two divergence speeds of the vortex lattice. Bad case: balsa ${f(100 * E.bad_case.softer, 0)}% softer and the lift ${f(100 * E.bad_case.ahead, 0)}% of the chord farther forward. It takes the wing to twist about the spar; ${atLink('strength', 'loads-along', 'the sheet’s bending puts the axis farther forward')}, which makes the real feedback smaller as long as the sheet has not buckled.</p>`);
  }));
})();
