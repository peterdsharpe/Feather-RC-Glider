// The Aerodynamics tab: where the drag goes (feather/review/aero.py)
(function () {
  'use strict';
  const { TABS, kit, d, p, L, R, table, num, facts, tabLink, atLink, more, minus, list } = window.Review;
  const { f, get, maxOf, narrow, theme, rgba, block, row, label, vline, hline, chart, plotDiv, line } = kit;
  const q = R.aero;
  if (!q) return;
  const D = q.drag, P = D.points, least = P.min_sink, mm = x => minus(1e3 * x, 1);
  const sum = (x, keys = Object.keys(x)) => keys.reduce((s, k) => s + x[k], 0);
  const share = (r, ...keys) => `${f(100 * sum(r.sink, keys) / r.total, 0)}%`;
  // The parts, from the bottom of the stack up: [name, its name on a phone, its keys in the data, color]
  const PARTS = t => [
    ['Wing: friction, pressure', 'Wing: profile', ['wing_profile'], rgba(t.a, 0.85)], ['Wing: induced', 'Wing: induced', ['wing_induced'], rgba(t.a, 0.5)], ['Open bottom: step, ribs', 'Open bottom', ['step', 'ribs'], rgba(t.a, 0.22)],
    ['V-tail', 'V-tail', ['tail_profile', 'tail_induced'], rgba(t.b, 0.75)], ['Pod and boom', 'Pod, boom', ['body'], rgba(t.ctx, 0.85)], ['Small parts', 'Small parts', ['small'], rgba(t.ctx, 0.4)],
  ];
  const PX = () => (narrow() ? 230 : 290); // Height of a stacked panel
  const h3 = (id, text) => `<h3 id="${id}" style="margin-top:30px">${text}</h3>`;
  // Names at the right edge, in the order of their heights `at` from the bottom up, moved apart where they would overlap
  function edgeNames(names, x, at, top, px) {
    const gap = narrow() ? 14 : 17, y = at.map(v => v / top * px);
    for (let k = 1; k < y.length; k++) y[k] = Math.max(y[k], y[k - 1] + gap);
    return names.map((n, k) => label(x, at[k], n, theme().ink, { yshift: y[k] - at[k] / top * px, bgcolor: 'rgba(0,0,0,0)' }));
  }
  // Bands on one another over the speed, each with its name at the right end
  function stack(rows, of, scale, group, t) {
    const V = rows.map(r => r.speed), below = rows.map(() => 0), traces = [], names = [], at = [];
    for (const [name, short, keys, color] of PARTS(t)) {
      const own = rows.map(r => scale * sum(of(r), keys));
      names.push(narrow() ? short : name);
      at.push(below[below.length - 1] + own[own.length - 1] / 2);
      own.forEach((v, i) => { below[i] += v; });
      traces.push({ type: 'scatter', mode: 'lines', x: V, y: own, stackgroup: group, name, fillcolor: color, line: { width: 0.8, color: t.bg }, hovertemplate: `${name}: %{y:.3g} at %{x:.2f} m/s<extra></extra>` });
    }
    const top = 1.04 * maxOf(below);
    return { traces, top, ann: edgeNames(names, V[V.length - 1], at, top, PX()) };
  }

  const drag = el => {
    const t = theme();
    block(el, `<h2 id="drag">Where the drag goes</h2><p>In a steady glide the drag times the speed is the weight times the sink rate. So each part’s drag is a share of the sink rate, and the shares add up. At least sink the friction and pressure drag of the wing’s sections takes ${share(least, 'wing_profile')} of it, the wing’s induced drag ${share(least, 'wing_induced')}, and everything else ${share(least, 'step', 'ribs', 'tail_profile', 'tail_induced', 'body', 'small')}.</p>`, div => {
      const slow = D.rows.filter(r => r.speed <= 4.3), sink = stack(slow, r => r.sink, 1e3, 'sink', t), CD = stack(D.rows, r => r.CD, 1, 'CD', t);
      const points = [[least, 'least sink'], [P.best_glide, 'best L/D']], x0 = D.rows[0].speed;
      const shapes = points.map(([r]) => vline(r.speed, t.ink2)), ann = points.map(([r, n], k) => label(r.speed, 1, n, t.ink, { yref: 'domain', yanchor: 'top', yshift: -2 - 18 * k }));
      const panel = (title, s, rows) => ({ title, free: true, xtitle: 'Airspeed [m/s]', x: { range: [x0, rows[rows.length - 1].speed] }, y: { range: [0, s.top] }, traces: s.traces, shapes, ann: [...ann, ...s.ann] });
      chart(plotDiv(div), { gap: 78, panelPx: PX(), mr: narrow() ? 92 : 180, panels: [panel('Sink rate, by part [mm/s]', sink, slow), panel('Drag coefficient on the wing’s area, by part [–]', CD, D.rows)] });
      const cols = [[least, 'Least sink'], [P.best_glide, 'Best L/D'], [P.turn, `Turn, ${f(L.turn_bank_angle, 0)}°`]];
      const rows = [
        ['Wing: friction and pressure of its sections', 'wing_profile'], ['Wing: induced drag', 'wing_induced'], ['Open bottom: the step behind the spar', 'step'], ['Open bottom: the faces of the ribs', 'ribs'],
        ['V-tail: friction and pressure', 'tail_profile'], ['V-tail: induced drag, its own and with the wing', 'tail_induced'], ['Pod and boom', 'body'], ['Small parts', 'small'],
      ];
      div.insertAdjacentHTML('beforeend', table(['Part', ...cols.map(([r, n]) => num(`${n}, ${f(r.speed, 2)} m/s [mm/s]`)), num('Share at least sink [%]'), num('C<sub>D</sub> at least sink [–]')],
        [...rows.map(([name, k]) => row([name, ...cols.map(([r]) => mm(r.sink[k])), minus(100 * least.sink[k] / least.total, 1), minus(least.CD[k], 4)])),
          row(['<b>Sum</b>', ...cols.map(([r]) => `<b>${mm(r.total)}</b>`), '<b>100</b>', `<b>${f(sum(least.CD), 4)}</b>`])]));
      const all = [...D.rows, ...Object.values(P)], off = maxOf(all.map(r => Math.abs(r.total / r.page - 1)));
      div.insertAdjacentHTML('beforeend', `<p class="meta">Each sum is the sink rate that ${tabLink('performance', 'Performance')} gives there${off < 1e-4 ? '' : `, within ${f(100 * off, 2)}%`}, at all ${all.length} glides and the turn: the airplane, bent and twisted as it flies, was analyzed again at each trimmed point, and its forces split by part. The drag of the wing’s and the tail’s sections is NeuralFoil’s; the wing’s induced drag is the lifting line’s; the pod, the boom, and the tail’s induced drag are AeroBuildup’s; the small parts (${list(['mounts', 'horns', 'pushrods', 'the tail’s blunt edges', 'the folded propeller', 'cooling air'])}) are an estimate by hand, ${f(1e4 * least.drag.small / (0.5 * 1.225 * least.speed ** 2), 1)} cm² of drag area. In the turn a part’s drag is the power that it takes over the airplane’s speed, since the speed differs along the span.</p>
        <p>The V-tail pushes down with ${f(-100 * P.best_glide.tail_lift, 0)}% of the weight at best L/D, and with ${f(-100 * least.tail_lift, 0)}% at least sink. In the wing’s downwash that force leans forward, which gives back ${f(-1e3 * least.mutual, 1)} mm/s at least sink, more than the tail’s own induced drag. The wing pays for it: it has to lift that much more.</p>`);
    });
    block(el, h3('drag-why', `Why induced drag is ${share(least, 'wing_induced')} at least sink, and not 75%`), div => {
      const n = D.powers;
      div.insertAdjacentHTML('beforeend', `<p>If a wing’s other drag coefficient were constant, the sink from that drag would go with the cube of the speed, and the sink from induced drag with its inverse. Least sink is where their slopes cancel, at three parts of induced drag to one of the rest: 75%. This airplane would then fly at C<sub>L</sub> ${f(D.parabola_CL, 1)}. It stalls at ${f(D.CL_max, 2)}.</p>
        <p>As it slows, its sections’ drag coefficient rises, because their lift goes up and their Reynolds number down. At least sink it rises so fast that the sink from the sections goes with the speed to the power ${minus(n.wing_profile, 1)}, not 3: it is at a minimum of its own. What is left balances there: the induced drag (power ${minus(n.wing_induced, 2)}) against the tail, the body, and the small parts. So the sections set the speed of least sink, at the foot of their own drag rise.</p>`);
      more(div, 'The balance at least sink, part by part', box => {
        const s = [['Wing: friction and pressure', 'wing_profile', 'wing_profile'], ['Wing: induced', 'wing_induced', 'wing_induced'], ['Open bottom', 'step', 'step', 'ribs'], ['V-tail', 'tail', 'tail_profile', 'tail_induced'], ['Pod and boom', 'body', 'body'], ['Small parts', 'small', 'small']]
          .map(([name, k, ...keys]) => [name, n[k], sum(least.sink, keys) / least.total]);
        box.insertAdjacentHTML('beforeend', `${table(['Part', num('Share of the sink [%]'), num('Power of the speed [–]'), num('With a constant coefficient [–]'), num('Share × power [%]')], [...s.map(([name, k, x]) => row([name, f(100 * x, 1), minus(k, 2), name === 'Wing: induced' ? '−1' : '3', minus(100 * k * x, 1)])), row(['<b>Sum</b>', '<b>100</b>', '', '', `<b>${minus(100 * s.reduce((a, [, k, x]) => a + k * x, 0), 1)}</b>`])])}<p class="meta">From trimmed glides 1% slower and 1% faster than the one of least sink. At a minimum the last column adds up to zero; what is left is the curve’s bend within that 1%.</p>`);
      });
    });
    block(el, h3('span-definition', 'Which span the induced drag uses'), div => {
      const s = D.span, AR = s.flat ** 2 / s.area;
      div.insertAdjacentHTML('beforeend', `<p>The wing measures ${f(1e3 * s.along, 0)} mm along its two halves and ${f(1e3 * s.flat, 0)} mm from tip to tip. On its area of ${f(1e4 * s.area, 0)} cm² that is an aspect ratio of ${f(s.along ** 2 / s.area, 2)} or ${f(AR, 2)}. The drag model takes neither as an input: the lifting line finds the energy left in the wake of the wing as it stands, with its dihedral. Its result is that of the span from tip to tip: C<sub>Di</sub> = C<sub>L,wing</sub>² / (π · ${f(AR, 2)} · e), with a span efficiency e of ${f(least.e, 2)} at least sink. In the turn e is ${f(P.turn.e, 2)}, as the inner half flies slower and the rudder’s rolling moment has to be balanced. The ${f(D.cl_slope_aspect_ratio, 2)} serves only for the lift slope and the downwash in the wing’s twist.</p>`);
    });
    more(el, 'More: the drag at every speed, in millinewtons', box => {
      const parts = PARTS(t);
      box.insertAdjacentHTML('beforeend', `${table(['Airspeed [m/s]', num('C<sub>L</sub> [–]'), ...parts.map(([name]) => num(name)), num('All [mN]'), num('Sink [m/s]'), num('e of the wing [–]')], D.rows.map(r => row([f(r.speed, 2), f(r.CL, 3), ...parts.map(([, , keys]) => minus(1e3 * sum(r.drag, keys), 1)), f(1e3 * sum(r.drag), 1), f(r.total, 3), f(r.e, 2)])))}
        <p class="meta">e falls in a fast glide, where the wing twists nose-down toward its tips: a wing without lift then still has induced drag. Above ${f(maxOf(p.envelope_speeds), 1)} m/s the optimizer checked nothing, and NeuralFoil is unsure (${tabLink('performance', 'Performance')}).</p>`);
    }, 'drag-table');
  };

  ///// The sections

  const own = get(d, 'construction', 'sections') || {};
  const path = (pts, s, x0, y0) => pts.map(([x, z], i) => `${i ? 'L' : 'M'}${(x0 + s * x).toFixed(1)},${(y0 - s * z).toFixed(1)}`).join('') + 'Z';
  // Root and tip at one scale: what the air sees, and the rib under the film
  function sectionsDrawing() {
    const n = narrow(), s = n ? 1620 : 3000, h = 185; // [px/m]
    const one = (where, y0) => {
      const q = own[where], c = q.chord;
      return `<path d="${path(q.air, s, 8, y0)}" fill="var(--a)" fill-opacity="0.22" stroke="var(--a)" stroke-width="1.6"/><path d="${path(q.rib, s, 8, y0)}" fill="none" stroke="var(--ink2)" stroke-width="0.9" stroke-dasharray="4 3"/>
        <line x1="${8 + s * q.x_spar}" x2="${8 + s * q.x_spar}" y1="${y0 - 46}" y2="${y0 + 14}" stroke="var(--b)" stroke-width="1.2"/><text x="${8 + s * q.x_spar + 5}" y="${y0 - 38}" style="fill:var(--b)">spar</text>
        <text x="${where === 'root' ? 8 : 14 + s * c}" y="${where === 'root' ? y0 + 34 : y0}">${where === 'root' ? 'Root' : 'Tip'}, chord ${f(1e3 * c, 0)} mm</text>`;
    };
    return `<svg viewBox="0 0 ${n ? 360 : 650} ${h}" style="max-width:860px" role="img" aria-label="The wing’s section at the root and at the tip, to scale">${one('root', 54)}${one('tip', n ? 158 : 150)}</svg>`;
  }
  const SIDE = { root: 'Root', tip: 'Tip' };
  const airfoils = el => {
    const t = theme(), sh = q.shape, K = q.layers || [], at = (where, c) => K.find(x => x.section === where && x.case === c);
    const reach = (x, side = 'upper') => { const u = x.xfoil[side], on = u.x.filter((_, i) => u.cf[i] < 0); return on.length ? [Math.min(...on), Math.max(...on)] : null; };
    block(el, `<h2 id="airfoils">The wing’s sections</h2><p>The airfoils are the optimizer’s own, one at the root and one at the tip, with a straight blend between them. They are thin and cambered, as suits Reynolds numbers of ${f(q.points['tip at least sink'].Re / 1e3, 0)},000 to ${f(q.points['root at least sink'].Re / 1e3, 0)},000, where a laminar boundary layer separates early from a thicker one.</p>`, div => {
      div.insertAdjacentHTML('beforeend', `<figure class="top">${sectionsDrawing()}<figcaption>To scale. Blue: what the air sees, and what the analysis gets. Behind the spar that is the film, and below it the wake of the step, taken as solid until it has closed on the film. Dashed: the ribs, which stand between.</figcaption></figure>`);
      const pc = (x, n = 1) => `${f(100 * x, n)}%`;
      div.insertAdjacentHTML('beforeend', table(['Section', num('Chord [mm]'), num('Thickness'), num('Camber'), num('Nose radius'), num('Nose radius [mm]'), num('Depth of the step [mm]')],
        ['root', 'tip'].map(w => row([SIDE[w], f(1e3 * sh[w].chord, 0), pc(sh[w].thickness), pc(sh[w].camber), pc(sh[w].nose, 2), f(1e3 * sh[w].nose * sh[w].chord, 2), f(1e3 * sh[w].step * sh[w].chord, 1)]))) +
        `<p class="meta">Shares are of the chord, of the airfoil as drawn. The sharpest nose allowed is ${f(1e3 * L.leading_edge_radius_min, 1)} mm (judged). Why these shapes: ${tabLink('design', 'Design')}.</p>`);
      if (!K.length) return;
      const r = at('root', 'design'), p2 = at('tip', 'design'), R0 = reach(r), T0 = reach(p2);
      div.insertAdjacentHTML('beforeend', `<h3 id="boundary-layers" style="margin-top:30px">What the boundary layer does</h3><p>At least sink, XFoil has two different flows along the span. At the root (c<sub>l</sub> ${f(r.cl, 2)}) the upper side is separated, or nearly so, from the nose to ${pc(R0[1], 0)} of the chord. There it turns turbulent, and it is attached from there on: a long bubble. At the tip (c<sub>l</sub> ${f(p2.cl, 2)}) the flow stays laminar, separates at ${pc(T0[0], 0)}, and does not close again. NeuralFoil agrees on both.</p>${whichCase()}`);
      const grid = document.createElement('div'); grid.className = 'grid2'; div.appendChild(grid);
      for (const where of ['root', 'tip']) {
        const box = document.createElement('div'); grid.appendChild(box);
        const cases = [['low', t.ctx, 1.5], ['stall', t.b, 1.8], ['design', t.a, 2.4]].map(([c, color, width]) => [at(where, c), color, width]).filter(x => x[0]);
        const lines = key => cases.map(([x, color, width]) => line(x.xfoil.upper.x, x.xfoil.upper[key], color, { line: { color, width }, hovertemplate: `c_l ${f(x.cl, 2)}: %{y:.3g} at x/c %{x:.2f}<extra></extra>` }));
        const dots = key => cases.map(([x, color]) => ({ type: 'scatter', mode: 'markers', x: x.neuralfoil.upper.x, y: x.neuralfoil.upper[key], marker: { color, size: 4.5, symbol: 'circle-open' }, hovertemplate: 'NeuralFoil: %{y:.3g}<extra></extra>' }));
        const top = key => 1.1 * maxOf(cases.map(([x]) => x.xfoil.upper[key].slice(3)));
        const Cp = [...lines('Cp'), ...dots('Cp'), line(at(where, 'design').xfoil.lower.x, at(where, 'design').xfoil.lower.Cp, t.a, { line: { color: t.a, width: 1.2, dash: 'dash' } })];
        const low = Math.min(...cases.flatMap(([x]) => x.xfoil.upper.Cp));
        chart(plotDiv(box), { panelPx: narrow() ? 170 : 190, xtitle: 'Distance from the nose over the chord [–]', x: { range: [0, 1] }, panels: [
          { title: `${SIDE[where]}, Re ${f(at(where, 'design').Re / 1e3, 0)},000: pressure coefficient [–]`, traces: Cp, y: { range: [0.8, Math.max(low, -2.6) * 1.08] }, h: 1.3, ann: [label(0.62, at(where, 'design').xfoil.lower.Cp[at(where, 'design').xfoil.lower.x.findIndex(x => x > 0.62)], 'lower side', t.a, { yanchor: 'top', yshift: -4 })] },
          { title: 'Skin friction c<sub>f</sub> [–]; below zero the flow runs forward', traces: lines('cf'), y: { range: [-0.02, 0.05] }, shapes: [hline(0, t.ink3, 'solid')] },
          { title: 'Shape factor H [–]', traces: [...lines('H'), ...dots('H')], y: { range: [1, Math.min(14, top('H'))] }, shapes: [hline(4, t.ctx)], ann: [label(1, 4, 'laminar flow separates near 4', t.ink2, { xanchor: 'right', yanchor: 'bottom', xshift: -2 })] },
        ] });
      }
      div.insertAdjacentHTML('beforeend', `<p class="meta">Upper side, n<sub>crit</sub> 9. Lines: XFoil. Circles: NeuralFoil at its own stations (it gives no skin friction). Each code at its own angle of attack for that lift. The lower side is forced turbulent from the spar on, at ${f(100 * d.geometry.spar_x_over_c, 0)}% of the chord.</p>`);
      const words = { low: 'c<sub>l</sub> 0.4', design: 'least sink', stall: '95% of the highest lift' };
      more(div, 'Separation, transition and drag at the three lifts, by both codes', box => box.insertAdjacentHTML('beforeend', `${table(['Section and lift', num('c<sub>l</sub> [–]'), num('Flow runs forward, x/c'), num('Transition on top, x/c: XFoil'), num('NeuralFoil'), num('c<sub>d</sub>: XFoil'), num('NeuralFoil')], K.map(x => { const u = reach(x); return row([`${SIDE[x.section]}, ${words[x.case]}`, f(x.cl, 2), u ? `${f(u[0], 2)}–${f(u[1], 2)}` : 'nowhere', x.xtr.xfoil > 0.995 ? 'none' : f(x.xtr.xfoil, 2), x.xtr.neuralfoil > 0.995 ? 'none' : f(x.xtr.neuralfoil, 2), f(x.cd.xfoil, 4), f(x.cd.neuralfoil, 4)]); }))}<p class="meta">“Flow runs forward”: where XFoil’s skin friction on the upper side is below zero, from first to last.</p>`));
    });
  };
  const whichCase = () => '<p class="meta"><b style="color:var(--context)">Gray</b>: c<sub>l</sub> 0.4. <b class="a">Blue</b>: the lift of this section at least sink. <b class="b">Orange</b>: 95% of its highest lift.</p>';

  const SHORT = { 11000: '11,000', 15000: '15,000', 28000: '28,000', 34000: '34,000' };
  const polars = el => {
    if (!q.polars) return;
    const t = theme(), pick = n => q.polars.filter(x => x.n_crit === n), nine = pick(9), eleven = pick(11);
    const look = { 11000: [t.ctx, 1.8], 15000: [t.b, 2], 28000: [rgba(t.a, 0.6), 2], 34000: [t.a, 2.4] };
    const name = x => `${SHORT[x.Re]}, ${x.section === 'mean' ? 'mean chord' : x.section}`;
    const end = CL => { let top = -9, i = 0; for (; i < CL.length; i++) { if (CL[i] > top) top = CL[i]; else if (top > 0.5 && CL[i] < 0.95 * top) break; } return i; }; // Just past the stall
    const E15 = (q2, n) => q2.CL.slice(0, n).map((c, i) => (c > 0 ? c ** 1.5 / q2.CD[i] : null));
    block(el, `<h2 id="polars">Polars at the Reynolds numbers that the wing sees</h2><p>For least sink a section should have a high c<sub>l</sub><sup>1.5</sup>/c<sub>d</sub>. Its top comes late, near the stall, and the lower the Reynolds number, the lower it is.</p>`, div => {
      const marks = [['root at least sink', 34000], ['mean chord at least sink', 28000], ['tip at least sink', 15000]].map(([k, Re]) => [q.points[k], look[Re][0], k.replace(' at least sink', '')]);
      const own = nine.map(x => [x, end(x.neuralfoil.CL)]), top = 1.12 * maxOf(own.map(([x, n]) => E15(x.neuralfoil, n)));
      chart(plotDiv(div), { xtitle: 'Section lift coefficient c<sub>l</sub> [–]', panelPx: narrow() ? 260 : 340, mr: narrow() ? 20 : 30, x: { range: [0.2, 1.2] }, panels: [{
        title: 'c<sub>l</sub><sup>1.5</sup>/c<sub>d</sub> [–]; ringed: root, mean chord and tip at least sink', y: { range: [0, top] },
        traces: [...own.map(([x, n]) => line(x.neuralfoil.CL.slice(0, n), E15(x.neuralfoil, n), look[x.Re][0], { line: { color: look[x.Re][0], width: look[x.Re][1] }, hovertemplate: `Re ${name(x)}: %{y:.1f} at c_l %{x:.2f}<extra></extra>` })),
          ...nine.map(x => { const n = end(x.xfoil.CL); return { type: 'scatter', mode: 'markers', x: x.xfoil.CL.slice(0, n), y: E15(x.xfoil, n), marker: { color: look[x.Re][0], size: 4 }, hovertemplate: `XFoil, Re ${name(x)}: %{y:.1f}<extra></extra>` }; }),
          ...marks.map(([m, c]) => ({ type: 'scatter', mode: 'markers', x: [m.cl], y: [m.cl ** 1.5 / m.cd], marker: { symbol: 'circle-open', size: 15, color: t.ink, line: { width: 2 } }, hovertemplate: `c_l ${f(m.cl, 2)}<extra></extra>` }))],
        ann: own.map(([x, n]) => {
          const [cl, up] = { 11000: [0.5, 0], 15000: [0.85, 0], 28000: [0.74, 0], 34000: [0.72, 1] }[x.Re], y = E15(x.neuralfoil, n), i = x.neuralfoil.CL.findIndex(c => c > cl), c0 = x.neuralfoil.CL[i - 1], c1 = x.neuralfoil.CL[i];
          return label(cl, y[i - 1] + (y[i] - y[i - 1]) * (cl - c0) / (c1 - c0), `Re ${narrow() ? SHORT[x.Re] : name(x)}`, { 11000: t.ink2, 15000: t.b }[x.Re] || t.a, up ? { yanchor: 'bottom', xanchor: 'right', yshift: 6, xshift: -4 } : { yanchor: 'top', xanchor: 'left', yshift: -8, xshift: 4 });
        }),
      }] });
      const g = d.polar.min_sink;
      div.insertAdjacentHTML('beforeend', `<p class="meta">Lines: NeuralFoil, as the design uses it. Dots: XFoil. Each curve is the section as the air sees it, with the forced transition below, at n<sub>crit</sub> 9 (ordinary air). The wing’s design counts n<sub>crit</sub> ${f(g.n_crit || 9, 0)} and ${f(L.smooth_n_crit, 0)}. ${SHORT[11000]} is at the inner tip in the turn. The rings are at the sections’ own Reynolds numbers: root ${f(q.points['root at least sink'].Re / 1e3, 1)}, mean chord ${f(q.points['mean chord at least sink'].Re / 1e3, 1)}, tip ${f(q.points['tip at least sink'].Re / 1e3, 1)} thousand.</p>
        <p>The jump in each curve is where the separated laminar flow closes into a bubble, and the lift jumps. The root and the mean chord work just above it, the tip below. That step makes the speed polar uneven, and it comes at a higher angle in smoother air.</p>`);
      more(div, 'Lift, drag, pitching moment and transition against the angle, in ordinary and very smooth air', box => {
        const grid = document.createElement('div'); grid.className = 'grid2'; box.appendChild(grid);
        const one = (title, x, y, xtitle, range_) => {
          const b = document.createElement('div'); grid.appendChild(b);
          const traces = [[nine, 'solid'], [eleven, 'dot']].flatMap(([set, dash]) => set.map(p_ => { const n = end(p_.neuralfoil.CL) + 4; return line(p_.neuralfoil[x].slice(0, n), p_.neuralfoil[y].slice(0, n), look[p_.Re][0], { line: { color: look[p_.Re][0], width: dash === 'solid' ? 2 : 1.5, dash }, hovertemplate: `Re ${name(p_)}, n_crit ${p_.n_crit}: %{y:.3g}<extra></extra>` }); }));
          chart(plotDiv(b), { xtitle, panelPx: 240, panels: [{ title, traces, y: range_ ? { range: range_ } : {} }] });
        };
        box.insertAdjacentHTML('afterbegin', `<p class="meta"><b class="a">Blue</b>: Re ${SHORT[34000]}, root, and lighter ${SHORT[28000]}, mean chord. <b class="b">Orange</b>: ${SHORT[15000]}, tip. <b style="color:var(--context)">Gray</b>: ${SHORT[11000]}, tip. Solid: n<sub>crit</sub> 9. Dotted: 11. By NeuralFoil.</p>`);
        one('Lift coefficient c<sub>l</sub> [–]', 'alpha', 'CL', 'Angle of attack [deg]');
        one('Drag coefficient c<sub>d</sub> [–]', 'CL', 'CD', 'Lift coefficient c<sub>l</sub> [–]', [0, 0.1]);
        one('Pitching moment about the quarter chord c<sub>m</sub> [–]', 'alpha', 'CM', 'Angle of attack [deg]');
        one('Transition on the upper side, x/c [–]', 'alpha', 'Top_Xtr', 'Angle of attack [deg]', [0, 1.03]);
        const v = get(d, 'airfoil', 'vtail');
        if (!v) return;
        box.insertAdjacentHTML('beforeend', `<h3 style="margin-top:24px">The V-tail’s section</h3><p class="meta">As the design has it: a NACA 0003. The flat panels are thicker than that, and worse: ${atLink('assumptions', 'tail-panel', 'the V-tail’s panels and their model')}. By NeuralFoil at Re ${f(v.Re / 1e3, 1)} thousand, n<sub>crit</sub> 9.</p>`);
        const two = document.createElement('div'); two.className = 'grid2'; box.appendChild(two);
        for (const [title, x, y, xtitle] of [['Lift coefficient [–]', get(d, 'airfoil', 'alpha'), v.CL, 'Angle of attack [deg]'], ['Drag coefficient [–]', v.CL, v.CD, 'Lift coefficient [–]']]) {
          const b = document.createElement('div'); two.appendChild(b);
          chart(plotDiv(b), { xtitle, panelPx: 200, panels: [{ title, traces: [line(x, y, t.b)] }] });
        }
      });
    });
  };

  ///// Along the span

  const spanLoads = el => {
    const t = theme(), S = q.span;
    const ell = Array.from({ length: 101 }, (_, i) => -1 + i / 50), G = S.glide.flexible, T = S.turn.flexible, gap = x => x.cl_max.map((m, i) => m - x.cl[i]), near = x => gap(x).reduce((a, v, i, all) => (v < all[a] ? i : a), 0);
    block(el, `<h2 id="span-loads">Along the span</h2><p>At least sink the load is close to an ellipse, with a span efficiency of ${f(least.e, 2)}. Each section then works at about the same lift up to ${f(100 * d.params.wing_station_eta[3], 0)}% of the half-span, and at less toward the tip, where the Reynolds number is half the root’s and the highest lift lower. In the turn the inner half flies slower, and carries its share of the lift at a higher c<sub>l</sub>.</p>`, div => {
      const two = (key, extra) => [line(G.eta, G[key], t.a, { line: { color: t.a, width: 2.3 }, hovertemplate: 'least sink: %{y:.3g}<extra></extra>' }), line(T.eta, T[key], t.b, { line: { color: t.b, width: 2.1 }, hovertemplate: 'turn: %{y:.3g}<extra></extra>' }), ...(extra || [])];
      const mark = (x, key, at, text, color, o) => { const i = x.eta.findIndex(e => e > at); return label(x.eta[i], x[key][i], text, color, { xanchor: 'center', xshift: 0, yanchor: 'bottom', yshift: 5, ...o }); };
      chart(plotDiv(div), { xtitle: narrow() ? 'Place over the half-span [–]' : 'Place along the wing over the half-span [–]: the left tip at −1, the right one, inside the turn, at 1', panelPx: narrow() ? 150 : 175, mr: 20, x: { range: [-1, 1] }, panels: [
        { title: narrow() ? 'Circulation over an ellipse’s [–]' : 'Circulation over that of an ellipse of the same lift, at the center [–]', traces: [line(ell, ell.map(x => Math.sqrt(1 - x * x)), t.ctx, { line: { color: t.ctx, width: 1.4, dash: 'dash' }, hoverinfo: 'skip' }), ...two('load')], y: { range: [0, 1.42] }, h: 1.2, ann: [mark(G, 'load', -0.5, 'least sink', t.a, { xanchor: 'right' }), mark(T, 'load', 0.3, `turn, ${f(L.turn_bank_angle, 0)}°`, t.b), label(-0.9, 0.3, 'ellipse', t.ink2, { yanchor: 'top', xshift: 12 })] },
        { title: narrow() ? 'c<sub>l</sub>, and the highest c<sub>l</sub> (thin) [–]' : 'Lift coefficient c<sub>l</sub>, and the highest each section can reach (thin) [–]', traces: two('cl', [line(G.eta, G.cl_max, t.a, { line: { color: t.a, width: 1 } }), line(T.eta, T.cl_max, t.b, { line: { color: t.b, width: 1 } })]), y: { range: [0, 1.3] }, h: 1.3, ann: [label(T.eta[near(T)], T.cl[near(T)], `${f(gap(T)[near(T)], 2)} to the stall`, t.b, { yanchor: 'bottom', xanchor: 'center', xshift: 0, yshift: 3 }), label(G.eta[near(G)], G.cl[near(G)], `${f(gap(G)[near(G)], 2)} to the stall`, t.a, { yanchor: 'bottom', xanchor: 'center', xshift: 0, yshift: 3 })] },
        { title: 'Reynolds number of each section [thousands]', traces: [line(G.eta, G.Re.map(x => x / 1e3), t.a, { line: { color: t.a, width: 2.3 } }), line(T.eta, T.Re.map(x => x / 1e3), t.b, { line: { color: t.b, width: 2.1 } })], y: { range: [0, 50] } },
        { title: narrow() ? 'Induced angle, flow turned down [deg]' : 'Induced angle: how far the wing’s own wake turns the flow down [deg]', traces: two('downwash'), y: { range: [0, 4] } },
      ] });
      const few = narrow() ? '' : ' The lift laws of the sections are NeuralFoil’s secants from 0° to 4° of angle.';
      div.insertAdjacentHTML('beforeend', `<p class="meta">The lifting line that gives the wing’s induced drag, at the lift and the rolling moment that the wing carries in trim, the wing bent and twisted as it flies.${few} An even induced angle is the least induced drag; here it is ${f(Math.min(...G.downwash), 1)} to ${f(Math.max(...G.downwash.filter((_, i) => Math.abs(G.eta[i]) < 0.95)), 1)}° inside 95% of the half-span. AeroBuildup, which trims the airplane and gives the sections’ drag, does not let the lift fall toward the tips: ${atLink('assumptions', 'evidence', 'Evidence')} has what that does.</p>`);
      if (!S.fast) return;
      const F_ = S.fast, rigid = F_.rigid, flex = F_.flexible, right = x => ({ eta: x.eta.filter(e => e > 0), load: x.load.filter((_, i) => x.eta[i] > 0) });
      more(div, `How the wing’s own twist moves the load inward at ${f(F_.speed, 1)} m/s`, box => {
        const a = right(flex), b = right(rigid), g1 = right(G), g2 = right(S.glide.rigid), E = ell.filter(e => e >= 0);
        const base = line(E, E.map(x => Math.sqrt(1 - x * x)), t.ctx, { line: { color: t.ctx, width: 1.4, dash: 'dash' }, hoverinfo: 'skip' });
        chart(plotDiv(box), { xtitle: 'Place along the wing over the half-span [–]', panelPx: narrow() ? 170 : 210, mr: 20, x: { range: [0, 1] }, panels: [
          { title: `Load over an ellipse’s, ${f(S.glide.speed, 1)} m/s [–]`, traces: [base, line(g2.eta, g2.load, t.ink2), line(g1.eta, g1.load, t.a, { line: { color: t.a, width: 2.3 } })], y: { range: [0, 1.5] }, ann: [label(0.5, 1.1, 'rigid and flexible together', t.ink2, { yanchor: 'bottom' })] },
          { title: `The same, ${f(F_.speed, 1)} m/s [–]`, traces: [base, line(b.eta, b.load, t.ink2), line(a.eta, a.load, t.a, { line: { color: t.a, width: 2.3 } })], y: { range: [0, 1.5] }, ann: [label(a.eta[5], a.load[5], 'as it twists in flight', t.a, { yanchor: 'bottom' }), label(b.eta[Math.floor(0.72 * b.eta.length)], b.load[Math.floor(0.72 * b.eta.length)], 'rigid', t.ink2)] },
        ] });
        const r = D.rows.reduce((u, v) => (Math.abs(v.speed - F_.speed) < Math.abs(u.speed - F_.speed) ? v : u));
        box.insertAdjacentHTML('beforeend', `<p class="meta">The sections’ pitching moment twists the thin nose-box nose-down toward the tips, with the square of the speed. At ${f(F_.speed, 1)} m/s the span efficiency is ${f(r.e, 2)}. Induced drag is then only ${f(100 * r.sink.wing_induced / r.total, 0)}% of the sink, but the tips work at a low c<sub>l</sub>, where the sections’ drag is high for their lift: ${f(100 * r.sink.wing_profile / r.total, 0)}%.</p>`);
      });
    });
  };

  ///// The open bottom

  const openBottom = el => {
    const s = own.root, z = D.step, sh = q.shape.root;
    if (!s || !['A', 'H'].includes(d.params.wing_construction)) return;
    const ranges = (d.package.what_if || []).filter(x => x[0].startsWith('Drag of the open')), depth = 1e3 * sh.step * sh.chord;
    // The root from the nose to behind the reattachment, to scale
    const k = narrow() ? 3700 : 6200, x0 = s.x_spar - 0.03, x1 = s.x_spar + 0.066, X = x => (k * (x - x0)).toFixed(1), zs = s.rib.filter(r => Math.abs(r[0] - s.x_spar) < 0.03).map(r => r[1]), mid = (Math.max(...zs) + Math.min(...zs)) / 2, Y = y => (112 - k * (y - mid)).toFixed(1);
    const upper = s.air.slice(0, s.air.findIndex((r, i) => i && r[0] < 1e-6) + 1).reverse().filter(r => r[0] >= x0 && r[0] <= x1), lower = s.air.slice(upper.length ? s.air.findIndex(r => r[0] < 1e-6) : 0).filter(r => r[0] >= x0 && r[0] <= x1);
    const at = (line_, x) => { const i = Math.max(1, line_.findIndex(r => r[0] >= x)), [a, b] = [line_[i - 1], line_[i]]; return a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0]); };
    const poly = pts => pts.map(r => `${X(r[0])},${Y(r[1])}`).join(' '), nose = lower.filter(r => r[0] <= s.x_spar), low = at(lower, s.x_spar), up = at(upper, s.x_spar), back = s.x_spar + 7 * (up - low);
    const aft = lower.filter(r => r[0] >= s.x_spar), film = upper.filter(r => r[0] >= s.x_spar);
    const W = k * (x1 - x0);
    block(el, `<h2 id="open-bottom">The open bottom</h2><p>Behind the spar the wing has film on its upper side only. Seen from below, the D-box ends at the spar in a step of ${f(depth, 1)} mm at the root (Reynolds number on its depth: about ${f(Math.round(least.speed * depth / 1e3 / 1.46e-5 / 100) * 100, 0)}). No measurement of such a step at this size was found. What follows is assumed:</p>
      <figure class="top"><svg viewBox="0 34 ${W.toFixed(0)} 176" style="max-width:860px" role="img" aria-label="The step behind the spar at the root, to scale: the D-box, the film, the separated flow and where it closes">
        <polygon points="${poly(upper.filter(r => r[0] <= s.x_spar))} ${X(s.x_spar)},${Y(up)} ${X(s.x_spar)},${Y(low)} ${poly([...nose].reverse())}" fill="var(--context)" fill-opacity="0.35" stroke="var(--ink2)"/>
        <polygon points="${X(s.x_spar)},${Y(up)} ${poly(film)} ${poly([...aft].reverse())} ${X(s.x_spar)},${Y(low)}" fill="var(--b)" fill-opacity="0.16"/>
        <polyline points="${X(s.x_spar)},${Y(up)} ${poly(film)}" fill="none" stroke="var(--ink)" stroke-width="2.4"/>
        <polyline points="${X(s.x_spar)},${Y(low)} ${poly(aft)}" fill="none" stroke="var(--b)" stroke-width="1.6" stroke-dasharray="6 4"/>
        <line x1="${X(s.x_spar + 0.008)}" x2="${X(s.x_spar + 0.014)}" y1="${(+Y(low) - 12).toFixed(0)}" y2="${(+Y(low) + 32).toFixed(0)}" stroke="var(--b)"/><text x="${X(s.x_spar + 0.0145)}" y="${(+Y(low) + 46).toFixed(0)}" text-anchor="middle" style="fill:var(--b)">separated flow</text>
        <text x="${X(s.x_spar - 0.016)}" y="${(+Y(mid) - 2).toFixed(0)}" text-anchor="middle" style="fill:var(--ink)">D-box</text>
        <text x="${(W - 8).toFixed(0)}" y="${(+Y(at(upper, x1 - 0.004)) - 12).toFixed(0)}" text-anchor="end" style="fill:var(--ink)">film</text>
        <line x1="${X(s.x_spar)}" x2="${X(s.x_spar)}" y1="${(+Y(up) - 34).toFixed(0)}" y2="${(+Y(up) - 4).toFixed(0)}" stroke="var(--ink2)"/><text x="${X(s.x_spar)}" y="${(+Y(up) - 40).toFixed(0)}" text-anchor="middle">spar</text>
        <line x1="${X(back)}" x2="${X(back)}" y1="${Y(at(upper, back))}" y2="186" stroke="var(--ink3)" stroke-dasharray="2 3"/><text x="${X(back)}" y="202" text-anchor="middle">closes 7 step depths on (${f(7 * 1e3 * (up - low), 0)} mm)</text>
        <text x="8" y="${(+Y(low) + 44).toFixed(0)}">air →</text></svg><figcaption>The root’s section around the step, to scale. Orange: the separated flow, which the analysis takes as solid.</figcaption></figure>
      <ul class="plain"><li><b>Shape.</b> The air’s lower side runs from the D-box’s edge to the film over seven step depths, the length at which turbulent flow closes behind a step (Eaton and Johnston, 1981). From there on it is the film. So the lift and the moment are those of a section with a thin rear; a cavity’s own pressure and unsteadiness are left out.</li>
      <li><b>Turbulent below.</b> The flow is forced turbulent from the spar on (judged likely). If it stayed laminar to the trailing edge, the airplane would sink ${f(Math.abs(1e3 * q.laminar_below), 1)} mm/s ${q.laminar_below > 0 ? 'less' : 'more'} at least sink.</li>
      <li><b>The step’s drag.</b> ${L.step_drag_coefficient} times its depth, from a balance of the shear along the bubble, which leaves a wide range${ranges.length === 2 ? `: ${parseFloat(ranges[0][1])} to ${parseFloat(ranges[1][1])}. Least sink is then ${f(ranges[0][2], 3)} to ${f(ranges[1][2], 3)} m/s (${tabLink('assumptions', 'Assumptions')})` : ''}.</li>
      <li><b>The ribs’ faces.</b> Laminar friction on both sides of each: ${mm(least.sink.ribs)} mm/s.</li></ul>
      <p><span class="bad">An error in the model:</span> the drag of the step is taken at 1 m/s and then reduced with the square root of the speed. That is right for the friction on the ribs, and wrong for the step, whose coefficient does not change. Without that error the airplane would sink ${mm(z.sink)} mm/s more at least sink and ${mm(z.turn)} mm/s more in the turn. The numbers on this page still have it.</p>`);
  };

  TABS.aerodynamics = el => {
    const g = d.polar;
    block(el, facts([
      ['Asked', `the least sink rate, half in a straight glide and half in a turn at ${f(L.turn_bank_angle, 0)}° of bank, with L/D of at least ${f(L.LD_min, 0)} at the speeds designed for (${tabLink('design', 'Design')})`],
      ['Reached', `${f(g.min_sink.sink_rate, 3)} m/s at ${f(g.min_sink.speed, 2)} m/s, where C<sub>L</sub> is ${f(g.min_sink.CL, 2)} and the mean chord’s Reynolds number ${f(g.min_sink.reynolds / 1e3, 0)},000; ${f(p.turn_sink_rate, 3)} m/s in the turn; a best L/D of ${f(g.best_glide.LD, 1)} at ${f(g.best_glide.speed, 2)} m/s`],
      ['What limits it', `the wing’s sections: their friction and pressure drag is ${share(least, 'wing_profile')} of the sink, and they stall at about half the lift coefficient that a wing of constant drag coefficient would choose (${atLink('aerodynamics', 'drag-why', 'why')})`],
    ]));
    drag(el);
    airfoils(el);
    polars(el);
    spanLoads(el);
    openBottom(el);
    block(el, `<h2>Why believe it</h2><p>${atLink('assumptions', 'evidence', 'Evidence')} compares NeuralFoil with XFoil on these sections, both with wind tunnels, and the lifting line with AVL.</p>`);
  };
})();
