// What sizes each part and where the margins are, the loads and the stiffness along wing and boom, and a first estimate of the whole airplane's flutter (feather/review/sizing.py).
(function () {
  'use strict';
  const { add, kit, d, p, pk, L, R, K, table, num, words, atLink, tabLink, more, list, minus } = window.Review;
  const { ok, f, esc, maxOf, narrow, theme, rgba, block, row, label, hline, vline, chart, plotDiv, line } = kit;
  const Z = R.sizing;
  if (!Z) return;
  // The classes of `held_by`, each with its color
  const KIND = {
    strength: ['strength', 'var(--b)', 'its stress or its buckling is at the limit, with the factors asked'], stiffness: ['stiffness', 'var(--a)', 'what it gives is at the limit: twist, or the speed at which the wing twists off'],
    stock: ['stock', 'var(--c-A1)', 'its loads would let it be thinner, but this is the least that is sold, or was on hand'], made: ['least that can be made', 'var(--c-H)', 'cut or printed as thin as the knife, or the printer’s nozzle, leaves it whole'],
    handling: ['hands and ground', 'var(--context)', 'thicker than any flight case asks: for hands, grass and landings'],
  };
  const tag = k => `<span style="display:inline-block;white-space:nowrap;border-radius:4px;padding:0 7px;margin:1px 4px 1px 0;font-size:13px;color:${k === 'handling' ? 'var(--ink2)' : KIND[k][1]};border:1px solid ${KIND[k][1]};background:color-mix(in srgb, ${KIND[k][1]} 12%, transparent)">${KIND[k][0]}</span>`;
  const bar = (x, k) => `<span style="display:inline-block;vertical-align:middle;width:90px;height:9px;background:var(--rule2);margin-right:7px;position:relative"><span style="position:absolute;left:0;top:0;height:9px;width:${f(90 * Math.min(x, 1.25) / 1.25, 1)}px;background:${x > 1.005 ? 'var(--b)' : KIND[k][1]}"></span><span style="position:absolute;left:72px;top:-2px;width:1px;height:13px;background:var(--ink)"></span></span>`;
  const used = x => (x > 1.005 ? `<span class="bad">${f(100 * x, 0)}%</span>` : `${f(100 * x, x < 0.1 ? 1 : 0)}%`), margin = x => (x < 0.05 ? 'over 20' : `${minus(1 / x - 1, 2).replace(/^(?=\d)/, '+')}`);
  const first = q => q.held[0], grams = x => (ok(x) ? f(x, x < 1 ? 2 : 1) : '');
  const over = Z.parts.flatMap(q => q.checks.filter(c => c.used > 1.005).map(c => [q.name, c]));

  add('strength', 'after-limits', el => {
    block(el, '<h2 id="sizing">What sizes each part</h2>', div => {
      const by = Object.keys(KIND).map(k => [k, Z.parts.filter(q => first(q) === k)]).filter(q => q[1].length), weigh = g => g.reduce((s, q) => s + (q.mass || 0), 0);
      const total = weigh(Z.parts), all = by.map(([k, g]) => `<div style="flex:${Math.max(weigh(g), 0.06 * total)};background:${KIND[k][1]};height:16px" title="${KIND[k][0]}: ${f(weigh(g), 1)} g"></div>`).join('');
      div.insertAdjacentHTML('beforeend', `<p>Little of the structure is held at its size by strength. ${Z.parts.filter(q => ['stock', 'made'].includes(first(q))).length} of ${Z.parts.filter(q => q.held.length).length} parts are as thin as they are sold or can be made, and the two heaviest are held by stiffness: the D-box against twisting off, the boom against its own twist.${over.length ? ` <span class="bad">One limit is passed:</span> the boom, as drawn, is free over a greater length than the optimizer gave it, and twists ${f(Z.boom.twist, 1)}° where ${f(L.boom_twist_max, 0)}° was the limit (${atLink('strength', 'boom-loads', 'the boom')}).` : ''}</p>
        <div style="display:flex;gap:2px;max-width:900px;margin:12px 0 6px" role="img" aria-label="Mass of the structure by what holds its parts at their size">${all}</div>
        ${table(['Held by', num('Parts'), num('Mass [g]'), 'That means'], by.map(([k, g]) => row([tag(k), String(g.length), f(weigh(g), 1), words(KIND[k][2])])))}
        <h3 style="margin-top:22px">Part by part</h3>`);
      const cell = q => { const c = q.checks[0]; return c ? `${esc(c.case)}: ${esc(c.mode)}` : `<b>${esc(q.note)}</b>`; };
      div.insertAdjacentHTML('beforeend', table(['Part, and as built', num('Mass [g]'), 'Held at its size by', 'The case that uses the most of its limit', { text: 'Of the limit', cls: '' }, num('Margin')], Z.parts.map(q => {
        const c = q.checks[0];
        return row([`${esc(q.name)}<div class="meta" style="font-weight:400;white-space:normal;max-width:26em">${esc(q.built)}</div>`, grams(q.mass), words(`${q.held.map(tag).join('')}${q.stops ? `<div class="meta">${esc(q.stops)}</div>` : ''}`), words(cell(q)), { text: c ? `${bar(c.used, c.kind)}${used(c.used)}` : '', cls: '' }, c ? margin(c.used) : '']);
      })));
      const caps = Z.parts.find(q => ok(q.alone) && /caps/.test(q.name));
      div.insertAdjacentHTML('beforeend', `<p class="meta"><b>Margin</b> = what the part holds ÷ (its load × the factors asked of it) − 1: at 0 it has exactly the margin asked, below 0 less. A buckling “no factor” is at 0 where the part itself gives way. A speed’s share is the speed required over the speed computed. What holds a part is worked out from these numbers: a limit used to ${f(100 * Z.at_limit, 0)}% or more, or one that the optimizer pushed against (by its multipliers); then the least stock or cut; and if neither, hands and ground (the film is there by that rule alone: why it is not the thinner one is not recorded). “Judged” marks an estimate that no source or test backs.</p>
        <p>What the thinnest stock costs: by strength alone, the spar’s caps would weigh ${f(caps.alone, 1)} g, not ${f(caps.mass, 1)}. The other parts do not scale so simply.</p>`);
    });
    more(el, 'More: every check of every part, and its price', box => {
      const t = theme(), flat = Z.parts.flatMap(q => q.checks.map(c => ({ ...c, part: q.name }))).sort((a, b) => b.used - a.used);
      box.innerHTML = `${table(['Part', 'Load case', 'How it fails', 'Kind', num('Of the limit'), num('Margin'), num('Easing it by a tenth gains [mm/s]')], flat.map(c => row([esc(c.part), words(esc(c.case)), words(esc(c.mode)), { text: tag(c.kind), cls: '' }, used(c.used), margin(c.used), c.price == null ? '' : f(1e3 * c.price, 2)])))}
        <p class="meta">The gain is in the mean of the sink in still air and in the turn, with all else optimized again: the optimizer’s multiplier at its optimum, times a tenth of the limit. Empty: under ${f(1e-3, 3)} mm/s. The finished airplane has its pod, boom and tail a little farther forward than that optimum.</p>`;
    }, 'sizing-checks');

    block(el, `<h2 id="margins">Where the margins are</h2><p>The factors multiply: the root joint’s glue is asked to hold ${f(L.n_ultimate / L.n_limit * pk.joint.fitting_factor * pk.joint.bond_asked, 1)} times the limit load. The last ${Z.margins.filter(q => q.none).length} rows are where there is no margin.</p>
      ${table(['Where', 'How much', 'For what', 'From'], Z.margins.map(q => row([esc(q.where), { text: q.none ? `<span class="bad">${esc(q.much)}</span>` : esc(q.much), cls: 'wrap' }, words(esc(q.why)), words(esc(q.source))])))}`);

    block(el, `<h2 id="loads">Loads</h2>${table(['Load case', num('n [g]'), num('Speed [m/s]'), 'What it loads', 'Factor in it'], Z.cases.map(q => row([esc(q.name), q.n, q.speed, words(esc(q.loads)), words(esc(q.factor))])))}
      <p class="meta">Loads on the ground and by hand are judged. The wing’s share of the mount’s cases is in the drawings. A hand launch at up to the maneuvering speed loads the wing no more than the stall there does.</p>`);
    more(el, 'More: loads and stiffness along the span, and how far the wing bends once its sheet has buckled', along, 'loads-along');
    more(el, 'More: the boom, with the tail stalled at the dive speed', boom, 'boom-loads');
  });

  function along(box) {
    const t = theme(), A = Z.along, y = A.y.map(v => 1e3 * v), n = A.n_ultimate, mm = v => v.map(x => 1e3 * x), b = A.deflection, last = v => 1e3 * v[v.length - 1], tip = k => b[k];
    const buckled = A.buckles[0], x = { range: [0, 1.02 * maxOf(y)] }, nar = narrow(), low = Math.round(0.5 * y.length);
    box.innerHTML = `<p>At the root the spar’s two caps are only ${f(1e3 * A.cap_gap, 1)} mm apart, middle to middle. Alone they give EI = ½ EA h² = ${f(0.5 * A.EA_cap * A.cap_gap ** 2, 2)} N·m²; the D-box’s sheet and the trailing-edge strip bring it to ${f(A.EI[0], 1)}. But the sheet buckles at ${f(buckled, 1)} g at the root.</p>`;
    const two = (title, v, w, a, c, extra) => ({ title, traces: [line(y, v, t.a, { line: { color: t.a, width: 2.3 } }), ...(w ? [line(y, w, t.b, { line: { color: t.b, width: 2, dash: 'dash' } })] : [])], ann: [label(y[0], v[0], a, t.a, { yanchor: 'bottom' }), ...(w ? [label(y[0], w[0], c, t.b, { yanchor: 'bottom' })] : [])], ...extra });
    chart(plotDiv(box), { xtitle: 'Distance from the root along the span [mm]', x, mr: 16, panelPx: nar ? 140 : 160, panels: [
      two('Shear at the limit load [N]', A.shear.map(v => v * L.n_limit), null, `${f(L.n_limit, 1)} g`),
      two('Bending moment at the limit load [N·mm]', mm(A.moment).map(v => v * L.n_limit), null, `${f(L.n_limit, 1)} g`),
      two('Torque on the D-box at the dive speed, size [N·mm]', mm(A.torque_dive), null, `${f(p.dive_speed, 1)} m/s`),
      two('Bending stiffness EI [N·m²]', A.EI, A.EI_caps, nar ? `the whole, to ${f(buckled, 1)} g` : 'caps, sheet and trailing-edge strip, to the sheet’s buckling', 'caps alone'),
      two('Twisting stiffness GJ [N·m²]', A.GJ, null, 'the closed D-box'),
      two('Axis of twist, ahead of the spar [% of the chord]', A.axis_wing.map(v => 100 * v), A.axis.map(v => 100 * v), 'the wing', 'the D-box alone', { shapes: [hline(100 * A.arm, t.ctx)], y: { range: [Math.min(0, 100 * Math.min(...A.axis_wing) - 2), 100 * maxOf(A.axis) + 3] } }),
    ].map((q, k) => (k === 5 ? { ...q, ann: [label(y[0], 100 * A.axis[0], 'the D-box alone', t.b, { yanchor: 'bottom' }), label(y[low], 100 * A.axis_wing[low], 'the wing', t.a, { xanchor: 'right', yanchor: 'top' }), label(y[y.length - 1], 100 * A.arm, 'quarter chord, near where the lift acts', t.ink2, { xanchor: 'right', yanchor: 'top' })] } : q)) });
    box.insertAdjacentHTML('beforeend', `<p class="meta">Lift spread by Schrenk’s approximation, less the wing’s own weight. GJ is Bredt’s, of the D-box closed by the web. The torque is the larger of two dives, at no lift and at 1 g, by strip theory with the twist fed back. EI: with what the trailing-edge strip takes of the bending.</p>
      <p><b>The axis of twist</b> is where a load bends the wing and does not twist it. That of the D-box alone, its sheet, caps and web as thin walls, lies ${f(100 * Math.min(...A.axis), 0)} to ${f(100 * maxOf(A.axis), 0)}% of the chord ahead of the spar, and so ahead of the lift: the sheet carries most of the bending, and the shear that feeds it runs round the nose. By itself the D-box would turn nose-down as it is lifted.</p>
      <p>The wing does not. The taut film ties the carbon strip at the trailing edge to the D-box, as the web of a beam ties its flange. The bent wing pulls on the strip, with ${f(A.strip_force, 1)} N at the root at 1 g, and the film’s shear turns the wing nose-up. With both, the axis goes from ${f(100 * Math.abs(A.axis_wing[0]), 0)}% ${A.axis_wing[0] >= 0 ? 'ahead of' : 'behind'} the spar at the root to ${f(100 * Math.abs(A.axis_wing.at(-1)), 0)}% ${A.axis_wing.at(-1) >= 0 ? 'ahead of' : 'behind'} it at the tip, where the lift then twists the wing nose-up. Every model of the wing here counts this; the vortex lattice and the flutter model take the one straight axis that gives the same divergence speed, at ${f(100 * A.one_axis, 0)}% of the chord.</p>
      <p>It rests on two things. The strips of the two halves pull on each other at the center, where they are glued to the root ribs; were they apart there, it would twist the tip much less. And the film is taut: once slack it carries no shear, and the axis is the D-box’s. Once the sheet has buckled in bending, the D-box’s own axis goes back to within ${f(100 * maxOf(A.axis_caps), 0)}% of the spar.</p>
      <h3 id="buckled-bend" style="margin-top:22px">How far the wing bends</h3>`);
    const lim = L.n_limit;
    chart(plotDiv(box), { xtitle: 'Distance from the root along the span [mm]', x, mr: 16, panelPx: nar ? 240 : 290, panels: [{ title: `Deflection at ${f(lim, 1)} g, the limit load [mm]`,
      traces: [line(y, mm(tip('limit').caps), t.ctx, { line: { color: t.ctx, width: 1.6, dash: 'dot' } }), line(y, mm(tip('limit').buckled), t.b, { line: { color: t.b, width: 2.4 } }), line(y, mm(tip('limit').linear), t.a, { line: { color: t.a, width: 2, dash: 'dash' } })],
      ann: [['caps', 'the caps alone', t.ink2], ['buckled', 'the sheet keeps its buckling load', t.b], ['linear', 'the sheet never buckles', t.a]].map(([k, text, c]) => label(0.97 * maxOf(y), 1e3 * tip('limit')[k][tip('limit')[k].length - 2], text, c, { xanchor: 'right', yanchor: 'bottom' })) }] });
    box.insertAdjacentHTML('beforeend', table(['Tip’s deflection [mm]', num('Sheet never buckles'), num('Sheet keeps its buckling load'), num('Caps alone')], [['one', '1 g'], ['limit', `${f(lim, 1)} g, limit`], ['ultimate', `${f(n, 2)} g, ultimate`]].map(([k, name]) => row([name, f(last(b[k].linear), 0), f(last(b[k].buckled), 0), f(last(b[k].caps), 0)]))) +
      `<p class="meta">The middle column is the estimate: past its buckling the sheet carries the load it buckled at, and the caps take all that is added. Small-deflection theory, one half clamped at the middle. The spar’s strength is checked with the caps alone, so this does not change what breaks. The wing’s twisting stiffness after the sheet has buckled is not known.</p>`);
  }

  function boom(box) {
    const t = theme(), B = Z.boom, A = Z.along.boom, x = A.x.map(v => 1e3 * v), s = B.tail_stalled;
    box.innerHTML = `<p><b>Twist.</b> The optimizer lets the boom twist ${f(L.boom_twist_max, 0)}° under ${f(B.throw, 0)}° of rudder at ${f(B.elevator.speed, 1)} m/s, and computes ${f(B.twist_model, 1)}°. It takes the boom as held up to the trailing edge of the wing’s root, ${f(1e3 * A.clamp_model, 0)} mm behind the leading edge. In the CAD the wing’s mount ends at ${f(1e3 * A.clamp, 0)} mm. The free length is then ${f(100 * (B.longer - 1), 0)}% softer in twist: <span class="bad">${f(B.twist, 1)}°</span>. At the full throw of ${f(B.travel, 0)}° it would be about ${f(B.twist * B.travel / B.throw, 0)}°. That takes some of the rudder’s effect away, and breaks nothing.</p>
      <p><b>Strength.</b> The hardest case is the one that the wing’s mount is made for: both tail panels stalled the same way at ${f(s.speed, 1)} m/s. The load of ${f(s.force, 2)} N (times 1.5) bends the boom with ${f(1e3 * s.moment, 0)} N·mm at the mount’s end: ${f(100 * s.share, 0)}% of what buckles its wall. Full elevator at ${f(B.elevator.speed, 1)} m/s uses ${f(100 * s.share * B.elevator.moment / s.moment, 0)}%.</p>`;
    chart(plotDiv(box), { xtitle: 'Distance behind the wing root’s leading edge [mm]', mr: 16, panelPx: narrow() ? 140 : 160, x: { range: [0.9 * x[0], 1.02 * maxOf(x)] }, panels: [
      { title: 'Bending moment, tail stalled at the dive speed, times 1.5 [N·mm]', traces: [line(x, A.x.map(v => 1e3 * s.force * Math.max(0, A.clamp + s.arm - v)), t.a, { line: { color: t.a, width: 2.3 } })], shapes: [vline(1e3 * A.clamp_model, t.ctx)], ann: [label(1e3 * A.clamp_model, 1, 'the wing root’s trailing edge', t.ink2, { yref: 'domain', yanchor: 'top' })] },
      { title: 'Bending stiffness EI [N·m²]', traces: [line(x, A.EI, t.a, { line: { color: t.a, width: 2.3 } })], y: { range: [0, 1.1 * maxOf(A.EI)] } }, { title: 'Twisting stiffness GJ [N·m²]', traces: [line(x, A.GJ, t.a, { line: { color: t.a, width: 2.3 } })], y: { range: [0, 1.1 * maxOf(A.GJ)] } }] });
    box.insertAdjacentHTML('beforeend', `<p class="meta">Carbon of ordinary modulus is assumed, and a shear modulus of the resin’s order, which is a lower bound: nobody publishes this tube’s. No step of the ${tabLink('build', 'build')} measures it. A weight on a lever at its end would.</p>`);
  }

  ///// Flutter

  const swing = q => { const shares = [['wing', 'wing'], ['boom_bending', `boom’s bending ${q.symmetric ? 'up and down' : 'sideways'}`], ['boom_twist', 'boom’s twist'], ['tail', 'tail’s panels']].map(([k, n]) => [n, q[k]]).sort((a, b) => b[1] - a[1]); return shares.filter(s => s[1] > 0.15).map(s => `${s[0]} ${f(100 * s[1], 0)}%`).join(', '); };
  add('strength', 'before-more', el => {
    block(el, '<h2 id="tail-flutter">Flutter, with the tail</h2>', div => {
      const t = theme(), F = Z.flutter, off = F.cases[0].off, on = F.cases[0].on, play = F.play, dive = F.needed[Object.keys(F.needed).find(k => Math.abs(k - p.dive_speed) < 0.01)];
      const V = F.speed, worst = F.lines.off, far = 0.62, lines = window.Review.speeds(['sink', 'never', 'dive']);
      const axis = { range: [0, 1.5 * p.dive_speed] };
      div.insertAdjacentHTML('beforeend', `<p>A first estimate for the whole free airplane. With both pushrods connected, nothing flutters up to ${ok(on && on.speed) ? `${f(on.speed, 0)} m/s, ${f(on.speed / p.dive_speed, 0)} times the dive speed` : `${f(F.searched, 0)} m/s, the fastest computed`}. <b class="b">With a pushrod off, the tail flutters at ${f(F.one_off.speed, 1)} m/s, and with both off at ${f(off.speed, 1)}: as good as any flying speed.</b> The free ruddervator swings with the boom’s twist, at about ${f(off.frequency, 0)} swings a second. So each rod’s two ends, and its horn’s glue, need a look before every flight.</p>`);
      const balanced = F.cases.find(q => /middle/.test(q.name)), beside = F.cases.find(q => /horn/.test(q.name)), nose = (d.params.x_tail - p.x_cg) / (p.x_cg - d.params.x_nose), grams = 2e3 * F.balance.weight * (1 + nose);
      const heavy = pk.what_if.find(q => q[0].startsWith('All-up mass +5')), cost = heavy ? 1e3 * (heavy[2] - d.polar.min_sink.sink_rate) / 5 * grams : null;
      const mk = (key, title, range, o = {}) => ({ title, traces: [...F.lines.on.map(q => line(V, q[key].slice(0, (q.damping.findIndex(x => x > far) + 1 || V.length + 1) - 1), t.a, { line: { color: t.a, width: 1.7 }, hovertemplate: `connected: %{y:.3g} at %{x:.1f} m/s<extra></extra>` })), line(V, worst[key], t.b, { line: { color: t.b, width: 2.6, dash: 'dash' }, hovertemplate: 'rods off: %{y:.3g} at %{x:.1f} m/s<extra></extra>' })], y: { range }, shapes: [...lines.shapes, ...(o.shapes || [])], ann: [...(o.top ? lines.ann : []), ...(o.ann || [])] });
      const mid = V.findIndex(v => v >= 5), names = F.modes.air.slice(0, 2).map(q => label(V[0], q.frequency, swing(q).replace(/ \d.*/, '').replace(/^wing$/, 'wing’s bending'), t.a, { yanchor: 'bottom' }));
      chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', x: axis, mr: 16, panelPx: narrow() ? 190 : 230, panels: [
        mk('damping', 'Damping ratio: below zero a vibration grows [–]', [-0.3, 0.62], { top: true, shapes: [hline(0, t.ink, 'solid')], ann: [label(V[mid], worst.damping[mid], 'both rods off', t.b, { yanchor: 'top', yshift: -4 })] }),
        mk('frequency', 'Frequency [Hz]', [0, 46], { ann: [...names, label(V[mid], worst.frequency[mid], 'both rods off', t.b, { yanchor: 'bottom', yshift: 5 })] })] });
      div.insertAdjacentHTML('beforeend', `<p class="meta">Blue: each vibration under 45 Hz with the rods connected. Those damped more than ${far} are left out. Dashed: the one that grows with both rods off.</p>
        <p><b>How stiff the rods must be.</b> Each rod holds its ruddervator with about ${f(F.rod, 2)} N·m/rad, the servo standing still. ${f(1e3 * dive, 1)} N·mm/rad would be enough at the dive speed, ${f(100 * dive / F.rod, 1)}% of that. So a soft servo or horn does not matter, and a loose one does.</p>
        <p><b>The play.</b> The wires have ${f(play.degrees, 2)}° of play in their holes, and within it a ruddervator is free. Its own weight, ${f(play.weight, 2)} N·mm about the hinge, holds it against one side, and the air pushes the other way as the elevator trims down. The two cancel near ${ok(play.speed) ? f(play.speed, 1) : '—'} m/s. There a small buzz may live in the play: ±${f(play.degrees / 2, 2)}° at the ruddervator, and ±${f(play.twist, 2)}° of the boom’s twist. Past the play the rod holds, so it cannot grow. The rods’ friction, which works against it, is not counted. If it buzzes, take the play out of the holes.</p>
        <p><b>What cures it.</b> A weight of ${f(1e3 * F.balance.weight, 1)} g on each ruddervator, ${f(1e3 * F.balance.arm, 0)} mm ahead of the hinge at the middle of its span, would balance it. Then nothing flutters even with the rods off${balanced.off ? ` below ${f(balanced.off.speed, 0)} m/s` : ''}. Next to the horn the same weight does little (from ${f(beside.off.speed, 1)} m/s): the swing goes with the boom’s twist, and the panel moves more the farther out it is. The two weights, with what they ask for in the nose, would add ${f(grams, 1)} g${ok(cost) ? `, about ${f(cost, 0)} mm/s of sink` : ''}. The airplane has none.</p>`);
    });
    more(el, 'More: the first eight vibrations, other cases, and what the estimate leaves out', box => {
      const F = Z.flutter, M = F.modes, on = q => (q ? `${f(q.speed, q.speed < 13 ? 1 : 0)} m/s, ${f(q.frequency, 0)} Hz` : `none to ${f(F.searched, 0)} m/s`);
      box.innerHTML = `<h3 style="margin-top:14px">The first eight vibrations of the free airplane</h3>${table(['In still air', num('Frequency [Hz]'), 'Left and right move', 'Where it bends, by strain energy'], M.air.map((q, k) => row([`${k + 1}`, f(q.frequency, 1), words(q.symmetric ? 'alike' : 'opposite ways'), words(swing(q))])))}
        <p class="meta">With the mass of the air that moves with it. Without that air the same eight would be at ${list(M.vacuum.map(q => f(q.frequency, 1)))} Hz. The wing alone pushes along ${f(1e3 * R.envelope.apparent_mass, 0)} g of air in heave, ${f(R.envelope.apparent_mass / p.mass * 100, 0)}% of the airplane’s mass.</p>
        <h3 style="margin-top:22px">Flutter in other cases</h3>${table(['Case', 'Rods connected', 'Both rods off'], F.cases.map(q => row([esc(q.name), words(on(q.on)), words(on(q.off))])))}
        ${table(['Stiffness of each rod, over that computed', num('Flutter from [m/s]'), num('At [Hz]')], F.by_rod.map(q => row([q.share === 0 ? '0: rod off' : `${q.share}`, q.speed == null ? `none to ${f(F.searched, 0)}` : f(q.speed, q.speed < 13 ? 1 : 0), q.speed == null ? '' : f(q.frequency, 0)])))}
        <h3 style="margin-top:22px">The model</h3><p>Beams for the half wings, the boom from the mount’s end, and the two panels; masses as in the mass budget, with ${f(1e3 * F.mass, 1)} g in all of its ${f(1e3 * p.mass, 1)}. Each ruddervator is a rigid plate on a hinge with a spring. The air is Theodorsen’s, strip by strip, with the ruddervators as his control surface, apparent mass included; each surface’s lift slope is that of its aspect ratio. The same code gives Goland’s wing, a standard test, a flutter speed of ${f(F.goland.speed, 0)} m/s at ${f(F.goland.frequency, 1)} Hz (exact: ${f(F.goland.exact_speed, 0)} and ${f(F.goland.exact_frequency, 1)}), and this wing, its root held, a divergence speed of ${f(F.clamped_divergence, 1)} m/s, where the vortex lattice has ${f(d.structure.aeroelastic.divergence_speed, 1)}.</p>
        <p><b>It leaves out</b> the wing’s downwash on the tail; gravity, drag and the steady loads; the servo’s own give and the tape’s; the sheet’s buckling; and everything that is special to the low Reynolds number: where the flow separates and comes back, a small vibration can feed on that and stay small. The frequencies rest on a boom whose stiffness was not measured. The large gap between connected and not is sure; the flutter speeds past 20 m/s are not.</p>`;
    }, 'modes');
  });
})();
