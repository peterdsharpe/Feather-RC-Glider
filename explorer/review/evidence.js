// Why believe the aerodynamics: each method against another or a measurement (feather/review/evidence.py), on the Assumptions tab
(function () {
  'use strict';
  const { add, kit, d, L, R, table, num, words, tabLink, atLink, more, minus, list } = window.Review;
  const { f, ok, maxOf, narrow, theme, rgba, block, row, label, chart, plotDiv, line } = kit;
  const q = R.evidence, A = R.aero;
  if (!q || !A) return;
  const S = q.statistics, T = S.tunnel, least = A.drag.points.min_sink, turn = A.drag.points.turn;
  const pct = (x, n = 0) => { const v = f(Math.abs(100 * (x - 1)), n); return +v ? `${x < 1 ? '−' : '+'}${v}%` : '0%'; }, mm = x => `${x < 0 ? '−' : '+'}${f(Math.abs(1e3 * x), 1)}`;
  const spread = s => `${pct(s.median)} (80% of them ${pct(s.low)} to ${pct(s.high)})`;
  const both = (a, b) => `${mm(a)} at least sink, ${mm(b)} in the turn`;
  // What another span efficiency makes of the induced drag's share of the sink
  const induced = (r, e) => r.sink.wing_induced * (r.e / e - 1);
  const site = (url, text) => `<a href="${url}">${text}</a>`;

  add('assumptions', 'before-methods', el => {
    const t = theme(), wing = least.sink.wing_profile, off = T.all.neuralfoil.drag, thin = T.thin.neuralfoil.drag, low = T.low.neuralfoil.drag, X = q.strips, Q = q.three, tail = X.min_sink.tail, W = q.lifting_lines_lift, B = q.panel;
    const lift10 = d.package.what_if.find(x => x[0].includes('−10%')) || [], e387 = q.tunnel.filter(r => r.name.startsWith('E387')).map(r => r.CL_max.tunnel);
    const share = name => 1e3 * least.sink[name];
    block(el, `<h2 id="evidence">How good the aerodynamic methods are</h2><p>On this wing’s sections NeuralFoil is a close copy of XFoil. Whether XFoil is right at such low Reynolds numbers is the open question. This wing flies at ${f(A.points['tip at least sink'].Re / 1e3, 0)},000 to ${f(A.points['root at least sink'].Re / 1e3, 0)},000, and the slowest drag measurements found are at 40,000 and 60,000. In ${T.all.runs} such wind-tunnel runs the middle value of NeuralFoil’s drag is ${pct(off.median)} off, but 80% of the points lie between ${pct(off.low)} and ${pct(off.high)}. At 40,000 it is too high: ${pct(low.median)} in the middle of ${T.low.runs} runs. On the ${S.like.name}, the airfoil there most like Feather’s (${f(100 * S.like.thickness, 1)}% thick, ${f(100 * S.like.camber, 1)}% camber), it is within ${pct(S.like.low)} and ${pct(S.like.high)}. The table above puts an error of 20% on the sections’ drag (judged): that is ${f(200 * wing, 0)} mm/s of sink.</p>
      ${table(['Quantity, and the method the design uses', 'Checked against', 'Difference of the design’s method', 'What it would mean for the sink rate [mm/s]'], [
        ['Drag of the wing’s sections: NeuralFoil', `XFoil, at ${S.codes.drag.n} points: five sections, four speeds, n<sub>crit</sub> 9 and ${f(L.smooth_n_crit, 0)}`, spread(S.codes.drag), `With XFoil’s drag, strip by strip: ${both(X.min_sink.wing.more, X.turn.wing.more)}${X.turn.wing.known < 0.995 ? ` (over ${f(100 * X.turn.wing.known, 0)}% of the drag; on the rest, in the jump of the lift curve, XFoil did not converge)` : ''}`],
        ['The same', `UIUC’s wind tunnel: ${T.all.runs} runs of ${T.all.airfoils.length} airfoils at Re 40,000 to 62,000`, `${spread(off)}. XFoil: ${pct(T.all.xfoil.drag.median)}`, `The middle value: ${mm(wing * (1 / off.median - 1))} at least sink. For 80% of the points: ${mm(wing * (1 / off.high - 1))} to ${mm(wing * (1 / off.low - 1))}`],
        ['The same, near Re 40,000', `${T.low.runs} of those runs: ${list(T.low.airfoils)}`, spread(low), `The middle value: ${mm(wing * (1 / low.median - 1))} at least sink`],
        [`The same, airfoils thinner than ${f(100 * S.thin, 1)}%`, `${T.thin.runs} of those runs: ${list(T.thin.airfoils)}`, spread(thin), `The middle value: ${mm(wing * (1 / thin.median - 1))} at least sink`],
        ['Highest lift of a section: NeuralFoil', `The same ${T.all.runs} runs`, spread(T.all.neuralfoil.CL_max), `Lift a tenth lower costs ${f(1e3 * (lift10[2] - least.total), 0)} mm/s (the table above). Its row of −28% is NASA’s E387 at one angle, 6°; UIUC’s four models of that airfoil reach ${f(Math.min(...e387), 2)} to ${f(Math.max(...e387), 2)}, against ${f(maxOf(q.tunnel.filter(r => r.name.startsWith('E387')).map(r => r.CL_max.neuralfoil)), 2)} by NeuralFoil`],
        ['Induced drag at least sink: AeroBuildup’s lifting line', 'AVL, and a vortex lattice, on the same bent and twisted wing at the same lift', `Span efficiency ${f(Q.min_sink.lifting_line, 3)}; AVL ${f(Q.min_sink.avl, 3)}, vortex lattice ${f(Q.min_sink.vortex_lattice, 3)}`, mm(induced(least, Q.min_sink.avl))],
        ['Induced drag in the turn: AeroBuildup’s lifting line', 'AVL, at the same lift, sideslip, turn rates and rolling moment', `${f(Q.turn.lifting_line, 3)}; AVL ${f(Q.turn.avl, 3)}`, mm(induced(turn, Q.turn.avl))],
        [`Induced drag at ${f(Q.fastest.speed, 1)} m/s, where the wing twists most: AeroBuildup’s lifting line`, 'AVL, and a vortex lattice', `${f(Q.fastest.lifting_line, 2)}; AVL ${f(Q.fastest.avl, 2)}, vortex lattice ${f(Q.fastest.vortex_lattice, 2)}`, 'Little: induced drag is a small share of a fast glide’s drag'],
        ['Lift along the span, for the sections’ drag: AeroBuildup, which keeps more of it at the tips, and in a turn takes the airplane’s own speed for the Reynolds number', 'A lifting line that gives each of the same sections its own lift and Reynolds number', `The sections’ drag ${pct(W.min_sink.own / W.min_sink.there, 1)} at least sink, ${pct(W.turn.own / W.turn.there, 1)} in the turn`, both(W.min_sink.there - W.min_sink.own, W.turn.there - W.turn.own)],
        ['Drag of the V-tail’s section: NeuralFoil', `XFoil at Re ${f(Math.min(...tail.Re) / 1e3, 0)},000 to ${f(Math.max(...tail.Re) / 1e3, 0)},000`, `${pct(tail.total / (tail.total + tail.more))} at least sink`, `${mm(tail.more)} at least sink`],
        ['The V-tail’s section itself: a NACA 0003', `The panel as it is cut: flat, ${f(100 * B.thickness[0], 1)} to ${f(100 * B.thickness[1], 1)}% of the chord thick.`, `<span class="bad">The model is too thin</span>: ${atLink('assumptions', 'tail-panel', 'below')}`, `${mm(B.more)} at least sink, on the ${f(100 * B.known, 0)}% of the tail’s drag where the panel can carry the lift; not known for the rest`],
        ['The open bottom: a fairing for the separated flow, and a drag coefficient for the step', 'Nothing', 'Not known', `${f(share('step'), 1)} in all for the step; its range, and what a laminar flow below would do: ${atLink('aerodynamics', 'open-bottom', 'The open bottom')}`],
        ['Pod and boom: AeroBuildup. Small parts: an estimate by hand', 'Nothing', 'Not known', `${f(share('body'), 1)} and ${f(share('small'), 1)} in all`],
      ].map(r => row([r[0], ...r.slice(1).map(x => words(x))])))}
      <p class="meta">A minus is less sink than the page gives. “Middle” is the median. The wind tunnel: Selig and others, ${site('https://m-selig.ae.illinois.edu/uiuc_lsat.html', 'Summary of Low-Speed Airfoil Data')}, volumes 1 to 6, plain airfoils only, without flaps or trips. Their models can differ from the coordinates used here. Drags are compared at the same lift, from a lift coefficient of 0.2 up to 90% of the highest measured. NeuralFoil is fitted to XFoil, so the two are not independent. ${site('https://web.mit.edu/drela/Public/web/avl/', 'AVL')} is version 3.40.</p>`, div => {
      const grid = document.createElement('div'); grid.className = 'grid2'; div.appendChild(grid);
      const box = () => { const b = document.createElement('div'); grid.appendChild(b); return plotDiv(b); };
      const ticks = [0.01, 0.02, 0.05, 0.1], lo = Math.log10(0.008), hi = Math.log10(0.14), log = { type: 'log', range: [lo, hi], tickvals: ticks, ticktext: ticks.map(String) };
      const same = line([0.005, 0.2], [0.005, 0.2], t.ctx, { line: { color: t.ctx, width: 1.2 }, hoverinfo: 'skip' });
      const pts = (x, y, color, text, o) => ({ type: 'scatter', mode: 'markers', x, y, text, marker: { color, size: 5, opacity: 0.55, ...o }, hovertemplate: '%{text}: %{y:.4f} against %{x:.4f}<extra></extra>' });
      const s = q.scatter.filter(r => r[4] > 0.2);
      const at = (x, y, text, color) => label(Math.log10(x), Math.log10(y), text, color, { xanchor: 'left' });
      chart(box(), { xtitle: 'c<sub>d</sub> by XFoil [–]', panelPx: narrow() ? 260 : 340, panels: [{ title: 'Feather’s own sections: c<sub>d</sub> by NeuralFoil [–]', free: true, xtitle: 'c<sub>d</sub> by XFoil [–]', x: log, y: log, traces: [same, pts(s.map(r => r[5]), s.map(r => r[7]), t.a, s.map(r => `Re ${f(r[1] / 1e3, 0)},000, n_crit ${r[2]}, c_l ${f(r[4], 2)}`))], ann: [at(0.045, 0.033, 'equal', t.ink2)] }] });
      const use = q.tunnel.flatMap(r => r.CL.map((cl, i) => [r, i]).filter(([, i]) => r.used[i] && ok(r.neuralfoil[i])));
      const isThin = ([r]) => r.thickness < S.thin, set = (rows, color, o) => pts(rows.map(([r, i]) => r.CD[i]), rows.map(([r, i]) => r.neuralfoil[i]), color, rows.map(([r, i]) => `${r.name}, Re ${f(r.Re / 1e3, 0)},000, c_l ${f(r.CL[i], 2)}`), o);
      chart(box(), { panelPx: narrow() ? 260 : 340, panels: [{ title: 'In the wind tunnel: c<sub>d</sub> by NeuralFoil [–]', free: true, xtitle: 'c<sub>d</sub> measured, at the same lift [–]', x: log, y: log, traces: [same, set(use.filter(u => !isThin(u)), t.ctx), set(use.filter(isThin), t.b, { opacity: 0.9, size: 6 })], ann: [at(0.0095, 0.105, `<b>airfoils thinner than ${f(100 * S.thin, 1)}%</b>`, t.b), at(0.0095, 0.083, 'thicker ones', t.ink2), at(0.06, 0.045, 'equal', t.ink2)] }] });
      const top = code => q.panel_highest.panel[code], model = q.panel_highest.model.xfoil;
      const tailBox = block(div, `<h3 id="tail-panel" style="margin-top:30px">The V-tail’s panels are thicker than their model</h3><p>The design takes the V-tail’s section as a NACA 0003. Its panels are ${f(1e3 * d.params.vtail_sheet_thickness, 0)} mm sheet: flat, with a round nose, and ${f(100 * B.thickness[0], 1)}% of the chord thick at the root and ${f(100 * B.thickness[1], 1)}% at the tip. At the tail’s Reynolds number of ${f(B.Re / 1e3, 1)} thousand such a panel has ${f(100 * (B.polars.panel.xfoil.CD[0] / B.polars.model.xfoil.CD[0] - 1), 0)}% more drag without lift, and far more with it. Its highest lift, the ruddervator straight, is c<sub>l</sub> ${f(top('xfoil'), 2)} by XFoil and ${f(top('neuralfoil'), 2)} by NeuralFoil, not ${f(model, 2)}. At least sink the trim asks for c<sub>l</sub> ${f(B.cl[0], 2)} to ${f(B.cl[1], 2)} along the tail. So near its root the tail may be at its stall there, and the trim, the stability, and the control left are less sure than ${tabLink('steady', 'Stability')} gives them.</p>`);
      const tg = document.createElement('div'); tg.className = 'grid2'; tailBox.appendChild(tg);
      const curve = (name, code, x, y, color, dash) => { const v = B.polars[name][code]; return line(v[x], v[y], color, { line: { color, width: dash ? 1.5 : 2.2, dash: dash || 'solid' } }); };
      for (const [title, x, y, xtitle, notes] of [['Lift coefficient [–]', 'alpha', 'CL', 'Angle of attack [deg]', [[7, 0.68, 'model: NACA 0003', t.ink2], [7, 0.33, 'panel as cut', t.b]]], ['Drag coefficient [–]', 'CL', 'CD', 'Lift coefficient [–]', [[0.02, 0.026, 'model', t.ink2], [0.05, 0.052, 'panel as cut', t.b]]]]) {
        const b = document.createElement('div'); tg.appendChild(b);
        const need = { type: 'rect', fillcolor: rgba(t.a, 0.14), line: { width: 0 }, layer: 'below', ...(y === 'CL' ? { y0: B.cl[0], y1: B.cl[1], x0: 0, x1: 1, xref: 'domain' } : { x0: B.cl[0], x1: B.cl[1], y0: 0, y1: 1, yref: 'domain' }) };
        chart(plotDiv(b), { xtitle, panelPx: 230, x: { range: y === 'CL' ? [0, 10] : [0, 0.7] }, panels: [{ title, y: { range: y === 'CL' ? [0, 0.8] : [0, 0.12] }, shapes: [need], traces: ['xfoil', 'neuralfoil'].flatMap(code => [curve('model', code, x, y, t.ink2, code === 'xfoil' ? '' : 'dot'), curve('panel', code, x, y, t.b, code === 'xfoil' ? '' : 'dot')]), ann: notes.map(([X, Y, text, c]) => label(X, Y, text, c)) }] });
      }
      tailBox.insertAdjacentHTML('beforeend', `<p class="meta">Solid: XFoil. Dotted: NeuralFoil. Shaded: what the trim asks for at least sink. n<sub>crit</sub> 9, ruddervator straight.</p>`);
      const runs = q.tunnel.filter(r => r.polars).filter((r, i, all) => all.findIndex(x => x.name === r.name) === i);
      more(div, `Four airfoils in the tunnel: ${list(runs.map(r => r.name))}`, inner => {
        const g2 = document.createElement('div'); g2.className = 'grid2'; inner.appendChild(g2);
        for (const r of runs) {
          const b = document.createElement('div'); g2.appendChild(b);
          const top = Math.min(0.09, 1.25 * maxOf(r.CD)), cut = p_ => { const n = p_.CL.indexOf(maxOf(p_.CL)) + 3; return [p_.CL.slice(0, n), p_.CD.slice(0, n)]; };
          const x = cut(r.polars.xfoil), n = cut(r.polars.neuralfoil);
          chart(plotDiv(b), { xtitle: 'Lift coefficient [–]', panelPx: 230, panels: [{ title: `${r.name}, ${f(100 * r.thickness, 1)}% thick, Re ${f(r.Re / 1e3, 0)},000: c<sub>d</sub> [–]`, y: { range: [0, top] }, traces: [line(...x, t.ink2, { line: { color: t.ink2, width: 1.5, dash: 'dash' } }), line(...n, t.a, { line: { color: t.a, width: 2.2 } }), { type: 'scatter', mode: 'markers', x: r.CL, y: r.CD, marker: { color: t.b, size: 7 }, hovertemplate: 'measured: %{y:.4f} at c_l %{x:.2f}<extra></extra>' }] }] });
        }
        inner.insertAdjacentHTML('afterbegin', '<p class="meta"><b class="b">Dots</b>: measured. <b class="a">Solid</b>: NeuralFoil. Dashed: XFoil. Both at n<sub>crit</sub> 9.</p>');
      });
      more(div, 'The load along the span by the lifting line and by AVL', inner => {
        const v = Q.min_sink.load, half = v.line.eta.map((e, i) => [e, v.line.ccl[i]]).filter(u => u[0] > 0);
        chart(plotDiv(inner), { xtitle: 'Place along the wing over the half-span [–]', panelPx: 240, x: { range: [0, 1] }, mr: 20, panels: [{ title: 'Chord times lift coefficient at least sink [mm]', y: { range: [0, 1.15e3 * maxOf(half.map(u => u[1]))] }, traces: [line(half.map(u => u[0]), half.map(u => 1e3 * u[1]), t.a, { line: { color: t.a, width: 2.3 } }), line(v.avl.eta, v.avl.ccl.map(u => 1e3 * u), t.ink2, { line: { color: t.ink2, width: 1.6, dash: 'dash' } })], ann: [label(0.15, 1e3 * half[3][1], 'lifting line', t.a, { yanchor: 'bottom', yshift: 5 }), label(0.75, 1e3 * v.avl.ccl[v.avl.eta.findIndex(e => e > 0.75)], 'AVL', t.ink2, { yanchor: 'bottom', xshift: 8, yshift: 4 })] }] });
        inner.insertAdjacentHTML('beforeend', '<p class="meta">AVL has sections without viscosity, all with the same lift slope. The lifting line has NeuralFoil’s, whose slope and zero-lift angle change with the Reynolds number: it puts more of the lift inboard.</p>');
      });
      more(div, `Every wind-tunnel run used (${T.all.runs})`, inner => inner.insertAdjacentHTML('beforeend', table(['Airfoil', num('UIUC volume'), num('Re'), num('Thickness [%]'), num('c<sub>d</sub> over measured, middle: NeuralFoil'), num('XFoil'), num('Highest lift, measured'), num('NeuralFoil'), num('XFoil')], q.tunnel.map(r => {
        const mid = code => { const v = r.CD.map((c, i) => (r.used[i] && ok(r[code][i]) ? r[code][i] / c : null)).filter(ok).sort((a, b) => a - b); return v.length ? f((v[Math.floor((v.length - 1) / 2)] + v[Math.ceil((v.length - 1) / 2)]) / 2, 2) : '—'; };
        return row([r.name, String(r.volume), f(r.Re, 0), f(100 * r.thickness, 1), mid('neuralfoil'), mid('xfoil'), f(r.CL_max.tunnel, 2), f(r.CL_max.neuralfoil, 2), f(r.CL_max.xfoil, 2)]);
      }))));
    });
  });
})();
