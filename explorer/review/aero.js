// The Aerodynamics tab: where the drag goes (feather/review/aero.py)
(function () {
  'use strict';
  const { TABS, kit, d, p, L, R, table, num, facts, tabLink, atLink, more, minus, list } = window.Review;
  const { f, maxOf, narrow, theme, rgba, block, row, label, vline, chart, plotDiv } = kit;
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
        box.insertAdjacentHTML('beforeend', `${table(['Part', num('Share of the sink [%]'), num('Power of the speed [–]'), num('With a constant coefficient [–]'), num('Share × power [%]')], [...s.map(([name, k, x]) => row([name, f(100 * x, 1), minus(k, 2), name === 'Wing: induced' ? '−1' : '3', minus(100 * k * x, 1)])), row(['<b>Sum</b>', '<b>100</b>', '', '', `<b>${minus(100 * s.reduce((a, [, k, x]) => a + k * x, 0), 1)}</b>`])])}<p class="meta">From trimmed glides 1% slower and 1% faster than the one of least sink. At a minimum the last column adds up to zero.</p>`);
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

  TABS.aerodynamics = el => {
    const g = d.polar;
    block(el, facts([
      ['Asked', `the least sink rate, half in a straight glide and half in a turn at ${f(L.turn_bank_angle, 0)}° of bank, with L/D of at least ${f(L.LD_min, 0)} at the speeds designed for (${tabLink('design', 'Design')})`],
      ['Reached', `${f(g.min_sink.sink_rate, 3)} m/s at ${f(g.min_sink.speed, 2)} m/s, where C<sub>L</sub> is ${f(g.min_sink.CL, 2)} and the mean chord’s Reynolds number ${f(g.min_sink.reynolds / 1e3, 0)},000; ${f(p.turn_sink_rate, 3)} m/s in the turn; a best L/D of ${f(g.best_glide.LD, 1)} at ${f(g.best_glide.speed, 2)} m/s`],
      ['What limits it', `the wing’s sections: their friction and pressure drag is ${share(least, 'wing_profile')} of the sink, and they stall at about half the lift coefficient that a wing of constant drag coefficient would choose (${atLink('aerodynamics', 'drag-why', 'why')})`],
    ]));
    drag(el);
  };
})();
