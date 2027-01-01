// The eigenmodes over the airspeed, what they are computed from, which static margin to believe, and the control that is left (feather/review/modes.py)
(function () {
  'use strict';
  const { add, kit, d, p, pk, S, R, L, table, num, words, facts, atLink, more, upper, minus, files, link, air, fastest } = window.Review;
  const { f, ok, get, narrow, theme, rgba, block, row, axis, base, label, vline, hline, chart, plotDiv, line, mark, CONFIG, maxOf } = kit;
  const M = R.modes;
  if (!M || !M.glides) return;
  const MODES = [['phugoid', 'Phugoid'], ['short_period', 'Short period'], ['dutch_roll', 'Dutch roll'], ['spiral', 'Spiral'], ['roll_subsidence', 'Roll']];
  const sub = (a, b) => `${a}<sub>${b}</sub>`;
  const ms = d.polar.min_sink, bg = d.polar.best_glide, checked = maxOf(p.envelope_speeds), least = M.glides.reduce((a, q) => (Math.abs(q.speed - p.speed) < Math.abs(a.speed - p.speed) ? q : a));
  const fast = M.glides[M.glides.length - 1], slow = M.glides[0], mid = M.glides.reduce((a, q) => (Math.abs(q.speed - 3.3) < Math.abs(a.speed - 3.3) ? q : a));
  const other = M.glides.map(q => q.other), leastOther = least.other;
  // A pair of roots as one reads it: -3.2 ± 2.8i, or two real ones
  const n1 = x => minus(x, Math.abs(x) < 1 ? 2 : Math.abs(x) < 10 ? 1 : 0);
  const root = q => (q.length < 2 ? n1(q[0][0]) : Math.abs(q[0][1]) > 1e-6 ? `${n1(q[0][0])} ± ${n1(Math.abs(q[0][1]))}i` : `${n1(q[0][0])}, ${n1(q[1][0])}`);
  const slower = q => Math.max(...q.map(r => r[0]));
  const ratio = q => { const w = q[0][0] * q[1][0] - q[0][1] * q[1][1]; return w > 0 ? -(q[0][0] + q[1][0]) / 2 / Math.sqrt(w) : null; };
  const halves = x => { const t = Math.LN2 / Math.abs(x); return `${x > 0 ? '<span class="bad">doubles</span>' : 'halves'} in ${f(t, t < 1 ? 2 : 1)} s`; };

  ///// The root loci

  // The branches of a mode in the upper half plane: [[x], [y], [speed]]
  const branches = (q, mode) => {
    const r = q[mode], speeds = q.speed;
    return (r[0].length < 2 ? [0] : [0, 1]).map(j => {
      const x = [], y = [], V = [];
      r.forEach((v, i) => { if (ok(v[j][0]) && v[j][1] >= -1e-9) { x.push(v[j][0]); y.push(Math.abs(v[j][1])); V.push(speeds[i]); } });
      return [x, y, V];
    }).filter(q => q[0].length);
  };
  function locus(div, spec) {
    const t = theme(), n = narrow(), traces = [], ann = [], height = n ? 300 : 380;
    const [x0, x1] = spec.x, [y0, y1] = spec.y, shapes = [{ type: 'rect', x0: 0, x1, y0, y1, fillcolor: rgba(t.b, 0.07), line: { width: 0 }, layer: 'below' },
      { type: 'line', x0: 0, x1: 0, y0, y1, line: { color: t.ink2, width: 1.2 } }, { type: 'line', x0, x1, y0: 0, y1: 0, line: { color: t.rule, width: 1 } }];
    spec.zeta.forEach(z => {
      const s = Math.sqrt(1 - z * z) / z, x = Math.max(x0, -y1 / s), y = -x * s; // As far as the plot goes
      shapes.push({ type: 'line', x0: 0, y0: 0, x1: x, y1: y, line: { color: t.ctx, width: 1, dash: 'dot' } });
      ann.push(label(0.9 * x, 0.9 * y, `ζ ${z}`, t.ink3, { xanchor: 'center', xshift: 0 }));
    });
    spec.lines.forEach(([q, mode, color, width, dash, name, dots]) => branches(q, mode).forEach(([x, y, V]) => {
      const keep = V.map(v => v <= 7.05);
      traces.push({ type: 'scatter', mode: 'lines+markers', x: x.filter((_, i) => keep[i]), y: y.filter((_, i) => keep[i]), customdata: V.filter((_, i) => keep[i]), line: { color, width, dash }, marker: { size: dots, color },
        hovertemplate: `${name}, %{customdata:.2f} m/s: %{x:.2f} ± %{y:.2f}i<extra></extra>` });
    }));
    // The speeds along the branches of ordinary air: larger marks, with their speed where there is room
    spec.marks.forEach(([mode, speeds, place]) => branches(S.polar.roots_at, mode).forEach(([x, y, V], j) => {
      if (place.only !== undefined && place.only !== j) return;
      speeds.forEach(v => {
        const i = V.reduce((a, u, k) => (Math.abs(u - v) < Math.abs(V[a] - v) ? k : a), 0);
        if (Math.abs(V[i] - v) > 0.2) return;
        traces.push(mark(x[i], y[i], t.a, '', { hovertemplate: `%{x:.2f} ± %{y:.2f}i at ${f(V[i], 2)} m/s<extra></extra>` }));
        ann.push(label(x[i], y[i], f(V[i], 1), t.a, { xanchor: 'center', xshift: place.dx || 0, yshift: place.dy ?? 13 }));
      });
    }));
    spec.names.forEach(([x, y, text, color]) => ann.push(label(x, y, text, color || t.ink, { xanchor: 'center', xshift: 0, font: { size: n ? 12 : 13.5, color: color || t.ink } })));
    div.insertAdjacentHTML('beforeend', `<h3>${spec.title}</h3>`);
    const box = plotDiv(div);
    Plotly.react(box, traces, base(t, { height, margin: { l: n ? 40 : 52, r: 12, t: 8, b: 44 }, shapes, annotations: ann,
      xaxis: axis(t, 'Real part [1/s]', { range: [x0, x1], zeroline: false }), yaxis: axis(t, 'Imaginary part [rad/s]', { range: [y0, y1], zeroline: false }) }), CONFIG);
  }

  function loci(div) {
    const t = theme(), q = S.polar, smooth = S.polar_smooth, n = narrow();
    q.roots_at = { ...q.roots, speed: q.speed };
    const bare = { ...q.roots_without_air, speed: q.speed }, calm = smooth && { ...smooth.roots, speed: smooth.speed };
    const own = mode => [q.roots_at, mode, t.a, 2.4, 'solid', 'ordinary air', 4], light = mode => calm && [calm, mode, t.b, 1.6, 'dash', 'very smooth air', 3], ghost = mode => [bare, mode, t.ctx, 1.4, 'solid', 'without the air’s mass', 4];
    const speeds = [q.speed[0], ms.speed, bg.speed, checked, 7].filter(v => ok(v));
    const box = document.createElement('div');
    box.className = 'two';
    div.appendChild(box);
    const cell = () => box.appendChild(document.createElement('div'));
    const few = n ? [speeds[0], checked, 7] : speeds;
    locus(cell(), { title: 'Longitudinal: the phugoid, and the short period far to its left', x: [-54, 6], y: [-0.9, 5.4], zeta: [0.9], lines: [ghost('short_period'), own('short_period'), own('phugoid')],
      marks: [['short_period', [speeds[0], 7], { only: 0 }], ['short_period', [7], { only: 1 }]], names: [[-33, 1.5, 'Short period'], [-3, 4.3, 'Phugoid'], [-14, 4.9, 'without the air’s mass', t.ink3]] });
    locus(cell(), { title: 'Longitudinal, closer: the phugoid', x: [-1.65, 1.05], y: [-0.25, 3.5], zeta: [0.1, 0.3, 0.5], lines: [light('phugoid'), own('phugoid')].filter(Boolean),
      marks: [['phugoid', few, { dx: 20, dy: 0 }]], names: [[0.52, 0.5, 'grows', t.b]] });
    locus(cell(), { title: 'Lateral: the roll mode, far to the left of the others', x: [-212, 14], y: [-1.3, 9], zeta: [], lines: [ghost('roll_subsidence'), own('roll_subsidence'), own('dutch_roll'), own('spiral')],
      marks: [['roll_subsidence', n ? [7] : [speeds[0], ms.speed, checked], {}]], names: [[-52, 2, 'Roll'], [-150, 1.2, 'Roll, without the air’s mass', t.ink3], [-26, 6, 'Dutch roll'], [-6, -0.8, 'Spiral']] });
    locus(cell(), { title: 'Lateral, closer: Dutch roll and spiral', x: [-8.6, 1.2], y: [-0.6, 7.6], zeta: [0.3, 0.5, 0.7], lines: [light('dutch_roll'), own('dutch_roll'), light('spiral'), own('spiral')].filter(Boolean),
      marks: [['dutch_roll', few, { dx: 20, dy: -4 }], ['spiral', [speeds[0]], {}], ['spiral', [7], {}]], names: [[-5.4, 6.9, 'Dutch roll'], [-0.6, 1.3, 'Spiral'], [0.62, 2.6, 'grows', t.b]] });
  }

  function overSpeed(div) {
    const t = theme(), q = S.polar, smooth = S.polar_smooth, n = narrow();
    const of = (o, mode, j, k) => o.roots[mode].map((v, i) => (o.speed[i] <= 7.05 && ok(v[j][k]) ? (k ? Math.abs(v[j][k]) || null : v[j][k]) : null));
    const one = (o, mode, j, k, color, dash, text) => ({ tr: line(o.speed, of(o, mode, j, k), color, { line: { color, width: dash === 'solid' ? 2.2 : 1.5, dash }, hovertemplate: `${text}: %{y:.2f} at %{x:.2f} m/s<extra></extra>` }), lb: { xs: o.speed, ys: of(o, mode, j, k), text, color } });
    const panel = (title, curves, extra) => ({ title, traces: curves.map(c => c.tr), labels: curves.filter(c => c.lb.text && !c.quiet).map(c => c.lb), ...extra });
    const both = (mode, j, k, text) => [one(q, mode, j, k, t.a, 'solid', text), ...(smooth ? [{ ...one(smooth, mode, j, k, t.b, 'dash', text), quiet: true }] : [])];
    const at = [vline(slow.speed, t.ctx), vline(ms.speed, t.ctx), vline(checked, t.ctx)];
    div.insertAdjacentHTML('beforeend', `<p class="meta"><b class="a">solid: ordinary air</b>${smooth ? ', <b class="b">dashed: very smooth air</b>' : ''}; dotted verticals: the slowest speed designed for, least sink, and the fastest at which the optimizer held limits</p>`);
    const zero = hline(0, t.ctx, 'solid');
    chart(plotDiv(div), { xtitle: 'Airspeed of the trimmed glide [m/s]', panelPx: n ? 140 : 150, x: { range: [2, 7.05] }, mr: n ? 74 : 110, panels: [
      panel('Slow motions, real part [1/s]: above zero they grow', [...both('phugoid', 0, 0, 'phugoid'), ...both('phugoid', 1, 0, ''), ...both('spiral', 0, 0, 'spiral')], { h: 1.2, y: { range: [-1.7, 1] }, shapes: [zero, ...at] }),
      panel('Fast motions, real part [1/s]', [...both('dutch_roll', 0, 0, 'Dutch roll'), ...both('short_period', 0, 0, 'short period'), ...both('short_period', 1, 0, ''), ...both('roll_subsidence', 0, 0, 'roll')], { h: 1.5, y: { range: [-82, 4] }, shapes: [zero, ...at] }),
      panel(`Imaginary part [rad/s]${n ? '' : ': none where a motion does not swing'}`, [...both('phugoid', 0, 1, 'phugoid'), ...both('dutch_roll', 0, 1, 'Dutch roll')], { y: { range: [0, 7.6] }, shapes: at }),
      panel('Elevator that trims the glide, trailing edge down [deg]', [{ tr: line(d.polar.speed, d.polar.elevator, t.a), lb: { xs: [], ys: [], text: '' } }, ...(smooth ? [{ tr: line(d.polar_smooth.speed, d.polar_smooth.elevator, t.b, { line: { color: t.b, width: 1.5, dash: 'dash' } }), lb: { text: '' } }] : [])], { shapes: [zero, ...at] }),
    ] });
  }

  add('steady', 'after-speeds', el => {
    const a = M.air, m = M.mass, r = least.roll_time, page = least.poles.page, before = least.poles.without_air;
    const k = x => Math.abs(x) * M.reference.chord / (2 * least.speed);
    const swell = Object.entries({ spiral: 'a bank', phugoid: 'a slow swoop' }).filter(([mode]) => slower(slow.poles.page[mode]) > 0).map(([mode, what]) => `${what} ${halves(slower(slow.poles.page[mode]))}`);
    block(el, `<h2 id="modes">How the motions change with airspeed</h2>${facts([
      ['Asked', `damping ratio of at least ${L.short_period_damping_min} for the short period and ${L.dutch_roll_damping_min} for the Dutch roll; ${L.spiral_time_to_double_min < 0 ? 'a bank left alone to halve' : 'a bank left alone not to double'} within ${f(Math.abs(L.spiral_time_to_double_min), 0)} s, from ${f(slow.speed, 1)} m/s on`],
      ['Reached', `from least sink (${f(ms.speed, 1)} m/s) to ${f(checked, 1)} m/s every motion dies out, and all limits hold. ${swell.length ? `At ${f(slow.speed, 1)} m/s they do not: ${swell.join(', and ')}` : `At ${f(slow.speed, 1)} m/s too`}`],
      ['What limits it', `the wing’s lift curve, which bends near the stall: ${f(slow.speed, 1)} m/s is ${f(100 * (slow.speed / d.polar.stall.speed - 1), 0)}% above it. ${swell.length && pk.balance_moved ? 'The CG was moved forward after the optimization, which asks for more up elevator there and a higher angle of attack; before, the bank righted itself' : ''}`]])}
      <p>Each curve is one motion of the airplane, its root of the linear equations of motion, as the trimmed glide goes from ${f(S.polar.speed[0], 1)} to 7 m/s. Left of the vertical axis a motion dies out, right of it, it grows. A root with an imaginary part swings; the lower half, its mirror image, is left out. Dotted rays: constant damping ratio ζ. <b class="a">Blue: ordinary air</b>, with the speeds in m/s beside it; <b class="b">dashed: very smooth air</b>; <span style="color:var(--ink3)">gray: without the mass of the air that moves along</span>. Beyond ${f(checked, 1)} m/s the airfoil model is unsure.</p>`, loci);
    block(el, `<p>${[
      `<b>Phugoid.</b> It grows near the stall, dies out from ${f(firstStable('phugoid'), 1)} m/s on, and stops swinging at about ${f(stops('phugoid'), 1)} m/s, where it splits into two slow real roots.`,
      `<b>Short period.</b> Two real roots from least sink on: a disturbed angle of attack returns without a swing, within a tenth of a second.`,
      `<b>Dutch roll.</b> Damped everywhere, with ζ of ${f(ratio(slow.poles.page.dutch_roll), 2)} to ${f(Math.max(...M.glides.map(q => ratio(q.poles.page.dutch_roll))), 2)} in ordinary air, and ${f(Math.min(...S.polar_smooth.dutch_roll_damping.filter(ok)), 2)} or more in very smooth air.`,
      `<b>Spiral.</b> A bank rights itself from ${f(firstStable('spiral'), 1)} m/s on. The descent of the glide helps: in level flight the root at least sink would be ${n1(slower(least.poles.level.spiral))} instead of ${n1(slower(page.spiral))} 1/s.${M.climb ? ` A climb does the opposite. At full power, ${f(M.climb.gamma, 0)}° up at ${f(M.climb.speed, 1)} m/s, the yaw rate too banks the airplane, and a bank left alone ${halves(M.climb.spiral)}${M.climb.spiral > 0 && M.climb.spiral_level < 0 ? `, where level flight’s equations have one that ${halves(M.climb.spiral_level)}: the pilot has to hold the bank` : ''}.` : ''}`,
      `<b>Roll.</b> The fastest motion: ${n1(page.roll_subsidence[0][0])} 1/s at least sink.`].join('</p><p>')}</p>`, overSpeed);
    block(el, `<h3 id="apparent-mass">The air that moves with the airplane</h3><p>A wing that speeds up or down in heave takes air along: a cylinder as wide as the chord, π c²/4 per span, times the air’s density. That is <b>${f(1e3 * a.heave, 0)} g of air with ${f(1e3 * m.mass, 0)} g of airplane</b> in heave, and ${f(1e3 * a.Ixx, 1)} g·m² with ${f(1e3 * m.Ixx, 1)} g·m² in roll. The poles on this page have it (strips of wing and V-tail, each with the share that a plate of that aspect ratio takes, and the body by its cross-sections). At least sink it brings the roll root from ${n1(before.roll_subsidence[0][0])} to ${n1(page.roll_subsidence[0][0])} 1/s, and the short period from ${root(before.short_period)} to ${root(page.short_period)}. It hardly changes the slow motions. The optimizer held its limits without it; the limits on damping hold with it too.</p>
      <p>The roll root is also too fast for steady aerodynamics. Its reduced frequency |λ| c/2V is ${f(k(before.roll_subsidence[0][0]), 2)} without the air’s mass and ${f(k(page.roll_subsidence[0][0]), 2)} with it; above about 0.1 the wing’s lift comes noticeably late. With that delay too (R. T. Jones’s fit of Wagner’s function), a roll rate falls to 1/e in ${f(1e3 * r.late, 0)} ms, against ${f(1e3 * r.air, 0)} ms from the root and ${f(1e3 * r.without_air, 0)} ms without the air’s mass. For the pilot all three are at once.</p>`);
    more(el, 'The roots at four speeds: time to halve, period, and damping ratio', polesTable, 'modes-table');
    more(el, 'What changes the poles: the glide’s path, steps of the derivatives, the wing’s shape, the tail’s delay, AVL’s derivatives', variantsTable, 'modes-variants');
    more(el, 'The derivatives, by AeroBuildup and by AVL', derivatives, 'derivatives');
    more(el, 'Mass, inertia, and the equations: what it takes to compute the same poles', equations, 'inertias');
    block(el, `<p class="meta">What linear modes leave out: the stall and its hysteresis, large angles, gusts, the delay of the lift and of the downwash, the boom’s and the wing’s own vibration, the motor, and the pilot. They say whether a small disturbance dies out, at once after it. ${atLink('steady', 'hands-off', 'The simulator’s flights')} have most of the rest.</p>`);
  });

  const crossing = (mode, test) => { const q = S.polar; const i = q.speed.findIndex((V, k) => q.roots[mode].slice(k).every((v, j) => q.speed[k + j] > 7.05 || !ok(v[0][0]) || test(v))); return q.speed[i]; };
  const firstStable = mode => crossing(mode, v => slower(v) < 0);
  const stops = mode => crossing(mode, v => Math.abs(v[0][1]) < 1e-6);

  function polesTable(div) {
    const chosen = [slow, least, mid, fast], rows = MODES.map(([k, name]) => row([name, ...chosen.map(q => {
      const r = q.poles.page[k], swings = Math.abs(r[0][1]) > 1e-6, z = r.length > 1 ? ratio(r) : null;
      return words(`${root(r)}<br><span class="meta">${halves(slower(r))}${swings ? `, period ${f(2 * Math.PI / Math.abs(r[0][1]), 1)} s` : ''}${z !== null ? `, ζ&nbsp;${minus(z, 2)}` : ''}</span>`);
    })]));
    div.insertAdjacentHTML('beforeend', `${table(['Root [1/s]', ...chosen.map(q => words(`${f(q.speed, 2)} m/s${q === least ? ' (least sink)' : ''}`))], rows)}<p class="meta">Ordinary air, trimmed glides at which the optimizer held its limits. Of two real roots, the slower gives the time. ${files('analysis').includes('analysis/modes_ordinary_air.csv') ? `All speeds: ${link('analysis/modes_ordinary_air.csv')}, ${link('analysis/modes_very_smooth_air.csv')}.` : ''}</p>`);
  }

  function variantsTable(div) {
    const chosen = [least, M.glides[4] || fast];
    const WHAT = [['page', 'As on this page'], ['without_air', 'Without the air’s mass'], ['level', 'Level flight, not the glide’s path'], ['at_a_point', 'Derivatives at the point, not over steps'], ['free_shape', 'The wing free to twist with angle of attack and speed'],
      ['downwash_late', 'The downwash reaches the tail late (first order)'], ['downwash_never', 'The tail feels no change of the downwash'], ['avl', 'AVL’s derivatives in the same equations']];
    chosen.forEach(q => div.insertAdjacentHTML('beforeend', `<h3>${f(q.speed, 2)} m/s${q === least ? ', least sink' : ''}</h3>${table(['', ...MODES.map(([, n]) => num(n))], WHAT.filter(([k]) => q.poles[k]).map(([k, n]) => row([n, ...MODES.map(([m]) => (k !== 'page' && root(q.poles[k][m]) === root(q.poles.page[m]) ? '<span class="meta">same</span>' : root(q.poles[k][m])))])))}`));
    const own = get(leastOther, 'avl', 'own_modes');
    div.insertAdjacentHTML('beforeend', `<p>The wing takes a new shape within its own vibration period, much faster than a phugoid. So for the phugoid the free wing is the better model, and its damping at least sink is less than the curves above show. The downwash takes ${f(least.tail.delay, 2)} s to reach the tail at least sink. That adds damping to the slow motions. The short period is over before it arrives, so for it the last-but-one row is the better one; there the first-order row means nothing. Poles with AVL’s derivatives show how much rests on the aerodynamic method: the roll and one root of the short period are a third slower, and no motion changes from dying out to growing.</p>${own ? `<p class="meta">AVL’s own eigenvalues at least sink, trimmed to the same lift in level flight, with its own apparent mass, no profile drag: ${own.filter(q => q[1] >= 0).map(q => (q[1] > 1e-6 ? `${n1(q[0])} ± ${n1(q[1])}i` : n1(q[0]))).join('; ')}. AVL takes the air’s inertia about the origin of the axes, not about the CG.</p>` : ''}`);
  }

  function derivatives(div) {
    const chosen = [slow, least, mid, fast], ctl = V => M.control.glides.find(q => Math.abs(q.speed - V) < 1e-6) || {}, cell = (q, k) => num(f(q.aero[k], 3).replace('-', '−'));
    const KEYS = [['CL', 'L', ''], ['CD', 'D', ''], ['CLa', 'L', 'α'], ['CDa', 'D', 'α'], ['Cma', 'm', 'α'], ['CLq', 'L', 'q'], ['CDq', 'D', 'q'], ['Cmq', 'm', 'q'], ['CYb', 'Y', 'β'], ['Clb', 'l', 'β'], ['Cnb', 'n', 'β'], ['CYp', 'Y', 'p'], ['Clp', 'l', 'p'], ['Cnp', 'n', 'p'], ['CYr', 'Y', 'r'], ['Clr', 'l', 'r'], ['Cnr', 'n', 'r']];
    const CTL = [['CLde', 'L', 'δe'], ['Cmde', 'm', 'δe'], ['CYdr', 'Y', 'δr'], ['Cldr', 'l', 'δr'], ['Cndr', 'n', 'δr']];
    const rows = [...KEYS.map(([k, c, x]) => row([sub('C', c + x), ...chosen.map(q => cell(q, k)), leastOther.avl && ok(leastOther.avl[k]) ? num(f(leastOther.avl[k], 3).replace('-', '−')) : num('')])), ...CTL.map(([k, c, x]) => row([sub('C', c + x), ...chosen.map(q => num(minus(ctl(q.speed)[k], 3))), num('')]))];
    const g = M.reference, s = g.steps;
    div.insertAdjacentHTML('beforeend', `${table(['', ...chosen.map(q => num(`${f(q.speed, 2)} m/s`)), num(`AVL, ${f(least.speed, 2)} m/s`)], rows, 'narrow')}
      <p class="meta">Per radian; rates as p b/2V, q c/2V, r b/2V. Reference: S ${f(g.area, 4)} m², c ${f(g.chord, 4)} m, b ${f(g.span, 4)} m (along the wing’s surface), moments about the CG. ${sub('C', 'L')}, ${sub('C', 'D')} and ${sub('C', 'Y')} in wind axes; moments, p and r in body axes, x forward, y right, z down. Elevator δ<sub>e</sub>: both ruddervators trailing edge down. Rudder δ<sub>r</sub>: positive turns the nose to the ${ctl(least.speed).Cndr > 0 ? 'right' : 'left'}. ${sub('C', 'D')} is the whole airplane’s, from the glide’s path.</p>
      <p>Each derivative is a secant over a step that changes the local angle of attack by about a degree: α ±${s.alpha_deg}°, β ${s.beta_deg}°, p b/2V ${s.p}, q c/2V ${s.q}, r b/2V ${s.r}. The derivative at a point jumps from one speed to the next, as the airfoil model’s lift curve has kinks where the laminar bubble moves. At ${f(least.speed, 2)} m/s, ${sub('C', 'nβ')} is ${f(least.Cnb_at_the_point, 3)} at the point and ${f(least.aero.Cnb, 3)} over ${s.beta_deg}°. Over the step, ${sub('C', 'lp')} is smooth over the speed, but still not constant: ${minus(least.aero.Clp, 2)} at least sink, ${minus(mid.aero.Clp, 2)} at ${f(mid.speed, 1)} m/s, ${minus(fast.aero.Clp, 2)} at ${f(fast.speed, 1)} m/s. The model’s lift slope changes so, as the bubble shortens. An inviscid wing has ${leastOther.avl ? minus(leastOther.avl.Clp, 2) : 'about −0.5'}.</p>
      ${leastOther.avl ? `<p><b>The methods disagree about the yaw stiffness.</b> At least sink ${sub('C', 'nβ')} is ${f(least.aero.Cnb, 3)} by AeroBuildup and ${f(leastOther.avl.Cnb, 3)} by AVL. Both are small differences: the wing with its dihedral turns the nose away from a sideslip’s wind, and the tail turns it back. In AVL the wing’s sidewash also takes from the tail. AeroBuildup’s tail gains, as its thin section has a steeper lift curve at the angle where it trims. Neither is tested at this Reynolds number. A flat turn by rudder, and how it dies out, would tell. The Dutch roll shows it little, as the roll by sideslip, seen along the flight path, adds to the yaw.</p><p class="meta">AVL: version 3.52, at the same angle of attack (so at its own, higher C<sub>L</sub>), wing and tail in the shape of that glide, without the body, inviscid, with the lift slope factor of each section’s thickness (CLAF). Derivatives by its own differentiation, the moments turned to the same axes.</p>` : ''}`);
  }

  function equations(div) {
    const m = M.mass, a = M.air, v = M.volumes, g3 = x => f(1e3 * x, 2).replace('-', '−');
    div.insertAdjacentHTML('beforeend', `${table(['', num('Airplane'), num('Air that moves with it')], [
      row(['Mass [g]', f(1e3 * m.mass, 1), `heave ${f(1e3 * a.heave, 1)}, sideways ${f(1e3 * a.side, 1)}`]), ...['Ixx', 'Iyy', 'Izz', 'Ixz'].map(k => row([`${k.replace('I', 'I<sub>')}</sub> [g·m²]`, num(g3(m[k])), num(g3(a[k]))]))], 'narrow')}
      <p class="meta">About the CG, ${f(1e3 * M.reference.cg[0], 1)} mm behind the root’s leading edge and ${f(1e3 * M.reference.cg[2], 1)} mm above it, in body axes. I<sub>xz</sub> is the entry of the inertia tensor, −∫xz dm. Air density ${f(M.reference.density, 3)} kg/m³. At least sink; the air’s part changes little with the wing’s twist.</p>
      <p>The equations are the usual eight of small disturbances, whole: [u, w, q, θ] and [v, p, r, φ] in stability axes (Etkin and Reid, 1996, eq. 4.9,18 and 4.9,19), about the glide’s descending path, with the product of inertia. No mode is approximated. The air adds to the mass matrix, its coupling of heave with pitch and of roll with sideslip too. What the air’s momentum does as the airplane turns is taken to be in the derivatives. Left out: the derivatives by speed at constant angle of attack (Reynolds number, twist), and those by the rate of the angle of attack. ${atLink('steady', 'modes-variants', 'The block above')} shows both.</p>
      <p>Tail: ${f(1e4 * v.tail_area, 0)} cm² in its own planes, ${f(1e3 * v.arm, 0)} mm behind the CG. Tail volumes ${f(v.horizontal, 3)} horizontal and ${f(v.vertical, 4)} vertical.</p>`);
  }

  ///// The neutral point

  function neutral(div) {
    const t = theme(), q = S.polar, smooth = S.polar_smooth, n = narrow(), c = M.reference.chord, cg = 1e3 * M.reference.cg[0], place = s => cg + 1e3 * c * s;
    const upTo = (o, k) => o[k].map((v, i) => (o.speed[i] <= fastest && ok(v) ? place(v) : null)), xs = other.map(r => r.speed);
    const by = (name, s, color, dash) => ({ tr: line(xs, other.map(r => place(s(r))), color, { mode: 'lines+markers', marker: { size: 5, color }, line: { color, width: 1.6, dash }, hovertemplate: `${name}: %{y:.0f} mm at %{x:.2f} m/s<extra></extra>` }), lb: { xs, ys: other.map(r => place(s(r))), text: name, color: color === t.ctx ? t.ink2 : color } });
    const curves = [{ tr: line(q.speed, upTo(q, 'static_margin'), t.a, { line: { color: t.a, width: 2.6 } }), lb: { xs: q.speed, ys: upTo(q, 'static_margin'), text: 'AeroBuildup', color: t.a } }];
    if (smooth) curves.push({ tr: line(smooth.speed, upTo(smooth, 'static_margin'), t.b, { line: { color: t.b, width: 1.8, dash: 'dash' } }), lb: { xs: smooth.speed, ys: upTo(smooth, 'static_margin'), text: n ? 'very smooth' : 'the same, very smooth air', color: t.b } });
    {
      const sm = k => r => -r[k].Cma / r[k].CLa;
      curves.push(by('lifting line', sm('lifting_line'), t.ink3, 'solid'), by('vortex lattice', sm('vortex_lattice'), t.ctx, 'solid'));
      if (other.every(r => r.avl)) curves.push(by('AVL', r => (1e3 * r.avl.x_np - cg) / (1e3 * c), t.ink, 'dot'));
    }
    chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panelPx: n ? 260 : 330, x: { range: [2, fastest] }, mr: n ? 78 : 120, panels: [{ title: n ? 'Neutral point [mm]; gray: the CG' : 'Neutral point behind the root’s leading edge [mm]; gray: the CG', traces: curves.map(k => k.tr), labels: curves.map(k => k.lb), y: { range: [cg - 4, 5 + Math.max(...curves.map(k => maxOf(k.tr.y)))] },
      shapes: [{ type: 'rect', xref: 'domain', x0: 0, x1: 1, y0: cg - L.cg_tolerance, y1: cg + L.cg_tolerance, fillcolor: rgba(t.ctx, 0.5), line: { width: 0 }, layer: 'below' }], ann: [label(2.05, cg, `CG ${f(cg, 1)} ± ${f(L.cg_tolerance, 0)}`, t.ink2, { yanchor: 'bottom', yshift: 5 })] }] });
  }

  add('steady', 'after-speeds', el => {
    const T = least.tail, lattice = get(leastOther, 'vortex_lattice', 'tail_ratio'), pc = x => f(100 * x, 0), sm = k => -leastOther[k].Cma / leastOther[k].CLa;
    const avlMargin = q => (q.other.avl.x_np - M.reference.cg[0]) / M.reference.chord, margins = q => [q.static_margin, ...['vortex_lattice', 'lifting_line'].map(k => -q.other[k].Cma / q.other[k].CLa), ...(q.other.avl ? [avlMargin(q)] : [])];
    const leastOfAll = Math.min(...M.glides.flatMap(margins)), calm = S.polar_smooth || S.polar, calmLeast = calm.static_margin.map((v, i) => [v, calm.speed[i]]).filter(q => ok(q[0]) && q[1] <= fastest && q[1] >= slow.speed).reduce((a, q) => (q[0] < a[0] ? q : a));
    const ratios = M.glides.map(q => q.tail.alpha / q.tail.own);
    block(el, `<h2 id="neutral-point">Which static margin to believe</h2><p>At least sink the static margin is ${pc(least.static_margin)}% of the mean chord by AeroBuildup, ${pc(sm('vortex_lattice'))}% by AeroSandbox’s vortex lattice, ${leastOther.avl ? `${pc(avlMargin(least))}% by AVL, ` : ''}and ${pc(sm('lifting_line'))}% by the lifting line, each with the wing in the shape that it takes at that speed. Faster, the two inviscid methods, which agree with each other, fall to ${pc(-fast.other.vortex_lattice.Cma / fast.other.vortex_lattice.CLa)}%, and the other two do not.</p>
      <p><b>The design rests on AeroBuildup</b>: it is the only one of the four with the body and, by strips, the sections’ lift curves with their laminar bubbles. But no test at this Reynolds number says that its strips are right where the lattices differ. So count on the least of the four in ordinary air, ${pc(leastOfAll)}%, or ${f(1e3 * leastOfAll * M.reference.chord, 0)} mm of CG. In very smooth air AeroBuildup itself gives less near ${f(calmLeast[1], 1)} m/s: ${f(100 * calmLeast[0], 1)}%.</p>`, neutral);
    block(el, `<h3 id="tail-efficiency">The tail in the wing’s downwash</h3><p>Turn the tail alone behind the wing, and its lift changes by ${f(T.own, 2)} per radian (on the wing’s area). Pitch the whole airplane, and it changes by ${f(T.alpha, 2)}. The ratio, ${f(T.alpha / T.own, 2)}, is 1 − dε/dα, with ε the angle of the downwash. Over the speeds held it is ${f(Math.min(...ratios), 2)} to ${f(Math.max(...ratios), 2)}${ok(lattice) ? `; the vortex lattice gives ${f(lattice, 2)}` : ''}. So AeroBuildup has the downwash.</p>
      <p>The “tail efficiency” above 1 in the table of the three methods, further down, is another ratio: to the lift slope of the tail without the wing, ${f(T.alone, 2)}. That tail flies at another angle. The flat section at a Reynolds number of ${f(M.volumes.tail_reynolds / 1e3, 0)},000 has a flatter lift curve there, so the ratio says nothing about the downwash.${ok(least.static_margin_lattice_downwash) ? ` With the vortex lattice’s downwash in place of its own, AeroBuildup’s static margin at least sink would be ${f(100 * least.static_margin_lattice_downwash, 0)}%, not ${f(100 * least.static_margin, 0)}%.` : ''} The tail’s own slope is the larger doubt: its thin section has not been measured at this Reynolds number.</p>`);
  });

  ///// Control

  add('steady', 'before-balance', el => {
    const c = M.control, T = c.turn, v = M.volumes, g = c.glides.find(q => Math.abs(q.speed - least.speed) < 1e-6), at3 = c.glides.find(q => Math.abs(q.speed - mid.speed) < 1e-6), raw = v.vertical * v.B, acc = (k, i) => minus(T.left[k].acceleration[i], 0);
    const NAMES = [['nose_up', 'Nose up', 1], ['nose_down', 'Nose down', 1], ['rudder_in', 'More rudder into the turn', 2], ['rudder_out', 'Rudder out of the turn', 2]];
    block(el, `<h2 id="control-left">How much control is left</h2>${facts([
      ['Asked', `V<sub>v</sub>·B of at least ${L.roll_control_min}; at most ${f(L.turn_deflection_max, 0)}° of ruddervator in the turn, of ${f(c.travel, 0)}° that it has`],
      ['Reached', `V<sub>v</sub>·B ${f(v.roll_control, 3)}${v.roll_control < L.roll_control_min ? ', under what was asked: the tail was moved forward with the CG after the optimization' : ''}; ${f(T.used, 1)}° in the ${f(T.bank, 0)}° turn`],
      ['What limits it', 'one ruddervator carries elevator and rudder together; steep turns at low speed use it up']])}
      ${table(['Bank of the turn', num('Speed [m/s]'), num('Elevator [deg]'), num('Rudder [deg]'), num('The more turned ruddervator [deg]'), num(`Left of ${f(c.travel, 0)}°`)], c.turns.filter((q, i) => !i || c.turns[i - 1].used <= c.travel).map(q => row([`${f(q.bank, 0)}°`, f(q.speed, 2), minus(q.elevator, 1), minus(q.rudder, 1), f(q.used, 1), q.used > c.travel ? `<span class="bad">${minus(c.travel - q.used, 1)}</span>` : f(c.travel - q.used, 1)])))}
      <p class="meta">Each turn at its speed of least sink. The last one asks for more than the ruddervators have, and so do all steeper turns: the airplane cannot fly them so.</p>
      <p>In the ${f(T.bank, 0)}° turn (${f(T.speed, 2)} m/s, elevator ${minus(T.elevator, 1)}°, rudder ${f(T.rudder, 1)}°, sideslip ${f(T.sideslip, 1)}°), moving one control to the end of the travel gives at once:</p>
      ${table(['', num('Elevator [deg]'), num('Rudder [deg]'), num('Roll, into the turn [deg/s²]'), num('Pitch, nose up [deg/s²]'), num('Yaw, into the turn [deg/s²]')], NAMES.map(([k, n]) => row([n, minus(T.left[k].elevator, 1), minus(T.left[k].rudder, 1), acc(k, 0), acc(k, 1), acc(k, 2)])))}
      <p>${T.used > c.travel - 5 ? `Up elevator and more rudder are nearly used up; down elevator and opposite rudder, which end the turn, are not. ` : ''}A held rudder asks for a bank, as the bank rights itself: by the linear equations above, full rudder beside the trim (${f(g.full_rudder, 0)}°) at least sink gives a bank of ${f(Math.abs(g.bank_1_s), 0)}° after 1 s, ${f(Math.abs(g.bank_2_s), 0)}° after 2 s, and ${f(Math.abs(g.bank_settled), 0)}° in the end. At ${f(at3.speed, 1)} m/s (${f(at3.full_rudder, 0)}°) it gives ${f(Math.abs(at3.bank_1_s), 0)}°, ${f(Math.abs(at3.bank_2_s), 0)}°, and ${f(Math.abs(at3.bank_settled), 0)}°. The stall, large angles, and the time of the servos are not in this. Each degree of rudder held gives a roll rate of ${f(Math.abs(g.roll_rate_per_deg), 1)}°/s, p b/2V of ${f(Math.abs(g.roll_helix_per_deg), 4)}, before the bank’s own sideslip answers.</p>
      <h3 id="roll-control">Roll control, V<sub>v</sub>·B</h3><p>B is Mark Drela’s spiral parameter: the tail arm over the span, times the dihedral in degrees, over the lift coefficient. V<sub>v</sub> is the fin’s volume, ${f(v.vertical, 4)}. ${table(['', num('B'), num('V<sub>v</sub>·B'), num('with the fin’s shape')], [
        row([`At ${sub('C', 'L')} ${f(v.B_CL, 2)}, the slowest glide held (used by the optimizer)`, f(v.B, 2), f(raw, 3), f(v.roll_control, 3)]),
        row([`At ${sub('C', 'L')} ${f(v.CL, 2)}, least sink`, f(v.B_least_sink, 2), f(v.vertical * v.B_least_sink, 3), f(v.vertical * v.B_least_sink * v.fin, 3)])])}
      His rule calls 0.10 marginal and 0.20 very effective, for the product alone: here ${f(raw, 2)}, at the slow end. The last column multiplies it by ${f(v.fin, 2)}, and the ${L.roll_control_min} asked is for that. The factor is the side force of these longer, thinner tail panels over that of a panel like those on his Allegro, each as a wing of its own aspect ratio A: A/(A + 8). It is this project’s own, not part of his rule.</p>`);
  });
})();
