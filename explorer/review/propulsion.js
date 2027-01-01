// The Propulsion tab: what drives the airplane, how well its parts match, and what other drives would do (feather/review/propulsion.py).
(function () {
  'use strict';
  const { TABS, kit, d, P, p, pk, L, R, table, num, words, facts, tabLink, atLink, more, minus, buildPart } = window.Review;
  const { f, ok, get, esc, theme, rgba, narrow, block, chart, plotDiv, line, mark, label, vline, hline, row, minOf, maxOf } = kit;
  const r = R.propulsion;
  if (!r) return;
  const M = r.motor, C = r.cell, W = r.propeller, now = r.drives[0], full = r.budget.fastest, part = r.budget.cheapest;
  const thousands = x => f(x, 0).replace(/\B(?=(\d{3})+$)/g, ',');
  const pc = (x, n = 0) => f(100 * x, n), nmm = x => f(1e3 * x, 1), mAh = x => f(x / 3.6, 0);
  const by = key => r.drives.find(q => q.key === key), easy = 100 * r.motors.cheapest.throttle;
  const inch = x => f(x / 0.0254, 1), asked = x => x.climb_rate >= r.asked.climb_rate && x.ascent >= r.asked.ascent;
  const runs = r.climbs;

  function matching(div) {
    const t = theme(), color = { fastest: t.b, cheapest: t.a }, of = { fastest: 'full throttle', cheapest: `${f(easy, 0)}% throttle` };
    const panel = (title, key, scale, top) => ({
      title, h: key === 'efficiency' ? 0.8 : 1.2, y: { range: [0, top] },
      traces: [
        ...(key === 'efficiency' ? [] : Object.values(r.flights).map((q, k) => line(r.rpm, q[key].map(v => (ok(v) ? scale * v : null)), t.ink2, { line: { color: t.ink2, width: 1.5, dash: ['dot', 'dash', 'solid'][k] }, hovertemplate: `propeller at ${f(q.speed, 1)} m/s: %{y:.2f} at %{x:.0f} rpm<extra></extra>` }))),
        ...Object.entries(r.motors).map(([k, q]) => line(r.rpm, q[key].map(v => (ok(v) ? scale * v : null)), color[k], { line: { color: color[k], width: 2.4 }, hovertemplate: `motor at ${of[k]}: %{y:.2f} at %{x:.0f} rpm<extra></extra>` })),
        ...Object.entries(runs).map(([k, q]) => mark(q.rpm, scale * q[key], color[k], of[k], { marker: { size: 11, color: color[k], line: { color: t.bg, width: 1.5 } }, hovertemplate: `runs here at ${of[k]}: %{x:.0f} rpm, %{y:.2f}<extra></extra>` })),
      ],
    });
    const torque = panel('Torque on the shaft [N·mm]', 'torque', 1e3, 1.08e3 * maxOf(r.motors.fastest.torque)), power = panel('Power on the shaft [W]', 'power', 1, 1.25 * r.most.fastest.power), eff = panel('Efficiency from the cell to the shaft [%]', 'efficiency', 100, 90);
    const k = r.rpm.findIndex(x => x > (narrow() ? 11500 : 13500)), k60 = r.rpm.findIndex(x => x > 0.9 * runs.cheapest.rpm);
    torque.ann = [
      label(r.rpm[k], 1e3 * r.motors.fastest.torque[k], 'motor, full throttle', t.b, { yanchor: 'bottom', xshift: 4 }), label(r.rpm[k60], 1e3 * r.motors.cheapest.torque[k60], `motor, ${f(easy, 0)}%`, t.a, { yanchor: 'top', xanchor: 'right', xshift: -6 }),
      label(r.rpm[r.flights.still.torque.findIndex(x => x > 1.02 * r.motors.fastest.torque[0])], 1e3 * r.motors.fastest.torque[0] * 1.02, 'propeller', t.ink2, { xshift: 6 })];
    const best = r.most.fastest;
    power.ann = [label(best.rpm, best.power, `most power: ${f(best.power, 1)} W at ${thousands(best.rpm)} rpm`, t.b, { xanchor: 'center', xshift: 0, yanchor: 'bottom', yshift: 4 })];
    power.shapes = [{ type: 'line', x0: best.rpm, x1: best.rpm, y0: 0, y1: best.power, line: { color: t.ctx, width: 1, dash: 'dot' } }];
    chart(plotDiv(div), { xtitle: 'Shaft speed [rpm]', panelPx: narrow() ? 180 : 210, mr: 16, x: { range: [0, 21500], tickvals: [0, 5000, 10000, 15000, 20000], ticktext: ['0', '5,000', '10,000', '15,000', '20,000'] }, panels: [torque, power, eff] });
  }

  // The cell's power from top to bottom: what is left (a), narrower by each loss (b); all to one scale
  function flow(b, title) {
    const S = 150 / full.cell, h = 31, steps = [['lost_cell', 'heat in the cell'], ['lost_leads', 'heat in ESC and leads'], ['lost_winding', 'heat in the winding'], ['lost_friction', 'motor’s friction'], ['shaft', 'on the shaft'], ['lost_propeller', 'left in the air by the propeller'], ['thrust_power', 'thrust × airspeed'], ['drag', 'drag'], ['height', 'height gained']];
    let left = b.cell, y = h, out = `<rect x="0" y="0" width="${f(S * left, 1)}" height="${h}" fill="var(--a)" fill-opacity="0.42"/><text x="${f(Math.max(S * left + 10, 56), 1)}" y="20"><tspan style="font-weight:600">${f(left, 2)} W</tspan> from the cell</text>`;
    for (const [key, name] of steps) {
      const w = b[key], kept = ['shaft', 'thrust_power', 'height'].includes(key), x = S * left;
      if (!kept) left -= w;
      out += `<rect x="0" y="${y}" width="${f(S * left, 1)}" height="${h}" fill="var(--a)" fill-opacity="0.42"/>${kept ? '' : `<rect x="${f(S * left, 1)}" y="${y}" width="${f(S * w, 1)}" height="${h}" fill="var(--b)" fill-opacity="0.6"/>`}<text x="${f(Math.max(x + 10, 56), 1)}" y="${y + 20}"${kept ? '' : ' style="fill:var(--ink2)"'}><tspan style="font-weight:600">${kept ? '' : '−'}${f(w, 2)} W</tspan> ${name}${kept ? ` (${pc(w / b.cell)}%)` : ''}</text>`;
      y += h;
    }
    return `<div><h3>${title}</h3><svg class="flow" shape-rendering="crispEdges" viewBox="0 0 400 ${y + 4}" role="img" aria-label="${title}: of ${f(b.cell, 1)} W from the cell, ${f(b.shaft, 1)} W reach the shaft and ${f(b.height, 1)} W lift the airplane">${out}</svg></div>`;
  }

  function overSpeed(div) {
    const t = theme(), V = r.airspeed, a = r.speeds.fastest, b = r.speeds.cheapest, at_ = vline(r.climb_speed, t.ctx);
    const two = (title, key) => ({ title, shapes: [at_], y: { range: [0, 1.12 * maxOf([a[key], b[key]])] }, traces: [line(V, a[key], t.b), line(V, b[key], t.a)], labels: [{ xs: V, ys: a[key], text: narrow() ? 'full' : 'full throttle', color: t.b }, { xs: V, ys: b[key], text: `${f(easy, 0)}%`, color: t.a }] });
    const parts = [['cell', 'cell', t.ctx], ['leads', narrow() ? 'ESC, leads' : 'ESC and leads', t.ctx], ['motor', 'motor', t.ctx], ['propeller', 'propeller', t.a], ['total', 'in all', t.b]];
    chart(plotDiv(div), { xtitle: 'Airspeed [m/s]', panelPx: narrow() ? 150 : 180, mr: narrow() ? 78 : 110, x: { range: [0, 6] }, panels: [
      two('Thrust [N]', 'thrust'), two('Current from the cell [A]', 'current'),
      { title: 'Efficiency of each step at full throttle [%]', h: 1.5, shapes: [at_], y: { range: [0, 100] }, traces: parts.map(([k, n, c]) => line(V, a[k].map(v => (ok(v) ? 100 * v : null)), c, { line: { color: c, width: k === 'total' ? 2.6 : 1.8 }, hovertemplate: `${n}: %{y:.0f}% at %{x:.1f} m/s<extra></extra>` })), labels: parts.map(([k, n, c]) => ({ xs: V, ys: a[k].map(v => (ok(v) ? 100 * v : null)), text: n, color: c === t.ctx ? t.ink2 : c, bold: k === 'total' })) },
    ] });
    div.insertAdjacentHTML('beforeend', `<p class="meta">Dotted: the airspeed of the full-throttle climb, ${f(r.climb_speed, 1)} m/s. The steps multiply to the last line, thrust times airspeed over the power that the cell gives up.</p>`);
  }

  // Climb and height per charge over the diameter: the best that could be made, and what is on sale
  function diameters(div) {
    const t = theme(), q = r.choices, n = narrow(), own = now, mine = W.diameter / 0.0254;
    const at = { cam: { xanchor: 'left', yanchor: 'bottom', xshift: 7, yshift: 3 }, haoye: { xanchor: 'left', yanchor: 'top', xshift: 4, yshift: -7 }, flatter: { xanchor: 'right', yanchor: 'middle', xshift: -8, yshift: 0 }, angelwing: { xanchor: 'right', yanchor: 'bottom', xshift: -4, yshift: 6 }, hyperflight: { xanchor: 'left', yanchor: 'bottom', xshift: 4, yshift: 6 } };
    const short = { cam: 'CAM 4.7 × 2.4', haoye: 'Haoye 4.5 × 3', flatter: '4.5 × 3, 3° flatter', angelwing: '4.1 × 2', hyperflight: '5.5 × 3.3' };
    const panel = (title, key, range) => ({
      title, y: { range }, shapes: [vline(mine, t.ctx)],
      traces: [
        ...Object.entries(q.lines).map(([k, rows]) => line(rows.map(x => x.diameter), rows.map(x => x[key]), k === 'molded' ? t.a : t.ink2, { line: { color: k === 'molded' ? t.a : t.ink2, width: 2.2, dash: k === 'molded' ? 'solid' : 'dash' }, customdata: rows.map(x => `${f(x.pitch, 1)} in of pitch: ${f(x.climb_rate, 2)} m/s, ${f(x.ascent, 0)} m`), hovertemplate: `${k}, %{x:.1f} in, %{customdata}<extra></extra>` })),
        ...q.blades.map(x => mark(x.propeller_diameter / 0.0254, x.full[key], t.ink2, x.name, { marker: { size: 9, color: t.ink2, symbol: 'diamond' }, hovertemplate: `${x.name} in: ${f(x.full.climb_rate, 2)} m/s, ${f(x.full.ascent, 0)} m, ${f(x.full.current, 1)} A<extra></extra>` })),
        mark(mine, own[key], t.b, 'as designed', { marker: { size: 13, color: t.b } })],
      ann: [...(key === 'ascent' ? q.blades.filter(x => !(n && x.key === 'hyperflight')).map(x => label(x.propeller_diameter / 0.0254, x.full[key], short[x.key], t.ink2, at[x.key])) : []),
        ...Object.entries(q.lines).map(([k, rows]) => { const x = rows[key === 'ascent' ? rows.length - 1 : 0]; return label(x.diameter, x[key], k, k === 'molded' ? t.a : t.ink2, key === 'ascent' ? { xanchor: 'right', xshift: 0, yanchor: k === 'molded' ? 'bottom' : 'top', yshift: k === 'molded' ? 8 : -8 } : { xanchor: 'left', xshift: 4, yanchor: k === 'molded' ? 'bottom' : 'top', yshift: k === 'molded' ? 8 : -8 }); })],
    });
    const all = key => [...q.blades.map(x => x.full[key]), ...Object.values(q.lines).flat().map(x => x[key]), own[key]];
    chart(plotDiv(div), { xtitle: 'Diameter [in]', panelPx: n ? 230 : 260, mr: 16, x: { range: [2.9, 6.1], dtick: 1 }, panels: [
      panel('Height per charge at full throttle [m]', 'ascent', [0.9 * minOf(all('ascent')), 1.08 * maxOf(all('ascent'))]), panel('Fastest climb at full throttle [m/s]', 'climb_rate', [0, 1.15 * maxOf(all('climb_rate'))])] });
    div.insertAdjacentHTML('beforeend', `<p class="meta">Round: the propeller of this design. Diamonds: blades on sale. Lines: the best pitch at each diameter for height, with a climb of 1 m/s at least; printed blades have the drag that UIUC measured on printed ones. The ${mAh(C.capacity)} mAh cell, full throttle.</p>`);
  }

  function choicesTable() {
    return table(['Blades', num('Climb, full throttle [m/s]'), num('Height per charge [m]'), num('Current [A]'), num('Shaft [rpm]'), num('Throttle of most height [%]'), num('Climb there [m/s]'), num('Height there [m]')],
      r.choices.blades.map(q => row([q.name + ' in', f(q.full.climb_rate, 2), f(q.full.ascent, 0), f(q.full.current, 1), thousands(100 * Math.round(q.full.rpm / 100)), f(100 * q.high.throttle, 0), f(q.high.climb_rate, 2), f(q.high.ascent, 0)])))
      + '<p class="meta">All by the same model, with one outline for all blades: no maker gives theirs.</p>';
  }

  function others(div) {
    const t = theme(), ln = r.lines, n = narrow();
    const xs = k => ln[k].map(q => q.ascent), ys = k => ln[k].map(q => q.climb_rate);
    const tick = (k, v, text, o) => { const q = ln[k].reduce((a, b) => (Math.abs(b.at - v) < Math.abs(a.at - v) ? b : a)); return label(q.ascent, q.climb_rate, text, t.ink2, o); };
    const sold = r.drives.filter(q => /^f1/.test(q.key)), named = { f1404_2900: 'F1404, 2,900 rpm/V', f1404_3800: 'F1404, 3,800', f1204: 'F1204, 5,000' }, many = [...['gear', 'winding'].flatMap(k => ln[k]), ...r.drives];
    const dots = k => ({ x: xs(k), y: ys(k), type: 'scatter', mode: 'lines+markers', line: { color: t.a, width: 1.8, dash: { gear: 'dash', winding: 'dot' }[k] }, marker: { size: 5, color: t.a }, customdata: ln[k].map(q => `${{ gear: `gear ${f(q.at, 2)} : 1`, winding: `wound for ${thousands(q.at)} rpm/V` }[k]}<br>${f(q.climb_rate, 2)} m/s, ${f(q.ascent, 0)} m, ${f(q.current, 1)} A`), hovertemplate: '%{customdata}<extra></extra>' });
    chart(plotDiv(div), { xtitle: 'Height per charge at full throttle [m]', panels: [{
      title: 'Fastest climb at full throttle [m/s]', x: { range: [0.75 * minOf(many.map(q => q.ascent)), 1.08 * maxOf(many.map(q => q.ascent))] }, y: { range: [0.4, 1.1 * maxOf(many.map(q => q.climb_rate))] },
      shapes: [hline(r.asked.climb_rate, t.ctx), vline(r.asked.ascent, t.ctx)],
      traces: [dots('winding'), dots('gear'), ...sold.map(q => mark(q.ascent, q.climb_rate, t.ink2, q.name, { marker: { size: 10, symbol: 'diamond', color: t.ink2 } })), mark(now.ascent, now.climb_rate, t.b, 'as designed', { marker: { size: 13, color: t.b } })],
      ann: [
        label(now.ascent, now.climb_rate, '<b>as designed</b>', t.b, { yanchor: 'top', xanchor: 'left', xshift: 8, yshift: -4 }),
        tick('gear', 2, n ? 'gear 2 : 1' : 'geared 2 : 1', { xanchor: 'left', yanchor: 'bottom', xshift: 6, yshift: 8 }), tick('winding', 4000, n ? '4,000 rpm/V' : 'same motor, wound for 4,000 rpm/V', { xanchor: 'left', xshift: 7 }),
        ...sold.map(q => label(q.ascent, q.climb_rate, named[q.key], t.ink2, { yanchor: 'bottom', xanchor: 'center', xshift: 0, yshift: 7 }))],
    }], panelPx: n ? 330 : 400, mr: n ? 14 : 30 });
    div.insertAdjacentHTML('beforeend', `<p class="meta">Up and to the right is better. Dotted lines: the ${f(r.asked.climb_rate, 1)} m/s and ${f(r.asked.ascent, 0)} m asked. Each curve changes one thing: dashed, a gear; finely dotted, the turns of the winding. Diamonds: bigger motors that are sold. All on this design’s propeller and ${mAh(C.capacity)} mAh cell.</p>`);
  }

  function drivesTable() {
    const gain = q => (ok(q.saved) ? `${minus(1e3 * q.saved, 1)} g${ok(r.per_gram) ? `, ${minus(1e6 * q.saved * r.per_gram, 1)} mm/s` : ''}` : '—');
    return table(['Drive', num('Climb [m/s]'), num('Height per charge [m]'), num('Current [A]'), num('ESC to shaft [%]'), num('Heat of the drive [W]'), num('Smallest cell [mAh]'), num('Mass saved, and sink gained'), 'To be had'],
      r.drives.map(q => row([q.key === 'now' ? '<b>As designed</b>' : q.name, asked(q) ? f(q.climb_rate, 2) : `<span class="bad">${f(q.climb_rate, 2)}</span>`, f(q.ascent, 0), f(q.current, 1), pc(q.motor_efficiency), f(q.heat, 1), ok(q.least_cell) ? mAh(q.least_cell) : 'none', gain(q), words(q.key === 'now' ? 'on hand' : q.sold || (q.gear ? 'none found for this shaft' : 'no: by scaling'))]))) +
      `<p class="meta">“Smallest cell” is the one with which that drive still climbs at ${f(r.asked.climb_rate, 1)} m/s and ${f(r.asked.ascent, 0)} m per charge, both at full throttle. “Mass saved” is what that cell weighs less than today’s, less what the motor or the gear weighs more; negative is heavier. ${ok(r.per_gram) ? `Sink at ${f(1e3 * r.per_gram, 2)} mm/s per gram, the finished design flown 3 g lighter; an airplane sized again for it might gain more.` : ''} A lighter nose needs the pod farther forward, which is not counted.</p>`;
  }

  function heat(div) {
    const t = theme(), h = r.heat, x = h.seconds, room = h.plate_softens - h.air;
    const band = (k, c) => { const [lo, hi] = h.cases[k]; return [line(x, lo.rise, c, { line: { color: c, width: 1.6 } }), line(x, hi.rise, c, { line: { color: c, width: 1.6 }, fill: 'tonexty', fillcolor: rgba(c, 0.18) })]; };
    const mid = k => h.cases[k][0].rise.map((v, i) => (v + h.cases[k][1].rise[i]) / 2), i = x.findIndex(q => q >= (narrow() ? 60 : 75));
    chart(plotDiv(div), { xtitle: 'Time at that throttle [s]', panels: [{ title: 'The motor’s temperature above the air [K]', x: { range: [0, 120] }, y: { range: [0, 1.02 * maxOf(h.cases.fastest[1].rise)] }, traces: [...band('fastest', t.b), ...band('cheapest', t.a)], shapes: [vline(20, t.ctx), vline(60, t.ctx), hline(room, t.ctx, 'dash')],
      ann: [label(x[i], mid('fastest')[i], 'full throttle', t.b, { xanchor: 'center', xshift: 0 }), label(x[i] + 30, mid('cheapest')[i], `${f(easy, 0)}%`, t.a, { xanchor: 'center', xshift: 0, yshift: -6 })] }], panelPx: narrow() ? 250 : 320, mr: 16 });
  }

  // From the side, to scale, in the boom's axes: [m] aft and up
  function sideView() {
    const g = d.geometry, n = narrow(), T = r.thrust_line, cg = d.mass.cg, body = g.body, x0 = body[0].xyz[0] - 0.1, x1 = Math.max(...g.vtail.map(q => q.te[0])) + 0.02, S = 1000 / (x1 - x0), top = 0.235, fs = n ? 30 : 15;
    const X = x => f(S * (x - x0), 1), Y = z => f(S * (top - z), 1), rad = q => q * Math.PI / 180, alpha = get(d, 'polar', 'min_sink', 'alpha') ?? p.alpha, down = P.motor_down, x_ = P.x_nose, z_ = T.motor_z;
    const poly = (pts, style) => `<polygon points="${pts.map(([x, z]) => `${X(x)},${Y(z)}`).join(' ')}" ${style}/>`, seg = (a, b, style) => `<line x1="${X(a[0])}" y1="${Y(a[1])}" x2="${X(b[0])}" y2="${Y(b[1])}" ${style}/>`;
    const text = (x, z, s, o = '') => `<text x="${X(x)}" y="${Y(z)}" style="font-size:${fs}px" ${o}>${s}</text>`;
    const section = (q => q && q.length ? q.map(c => [c[0] * g.wing[0].chord, c[1] * g.wing[0].chord]) : [[0, 0], [g.wing[0].chord, 0]])(Array.isArray(g.wing_airfoil) ? g.wing_airfoil : get(g, 'wing_airfoil', 'coordinates'));
    const tail = [...g.vtail.map(q => [q.le[0], q.le[2]]), ...[...g.vtail].reverse().map(q => [q.te[0], q.te[2]])], tip = g.wing[g.wing.length - 1];
    const along = s => [x_ + s * Math.cos(rad(down)), z_ + s * Math.sin(rad(down))]; // Of the shaft's line, aft of the nose
    const air = [x_ - 0.095, -0.062], wind = s => [air[0] + s * Math.cos(rad(alpha)), air[1] + s * Math.sin(rad(alpha))], vt = g.vtail[0];
    return `<svg viewBox="0 0 1000 ${f(S * (top + 0.115), 0)}" style="display:block;width:100%;height:auto" role="img" aria-label="The airplane from the side, to scale, with the angles of wing, tail, motor and air to the boom">
      <defs><marker id="arrow-a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="${n ? 12 : 8}" markerHeight="${n ? 12 : 8}" orient="auto"><path d="M0 0 8 4 0 8z" fill="var(--a)"/></marker><marker id="arrow-b" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="${n ? 12 : 8}" markerHeight="${n ? 12 : 8}" orient="auto"><path d="M0 0 8 4 0 8z" fill="var(--b)"/></marker></defs>
      ${poly([[0, 0], [tip.le[0], tip.le[2]], [tip.te[0], tip.te[2]], [g.wing[0].chord, 0]], 'fill="var(--context)" fill-opacity="0.2"')}
      ${poly([...body.map(b => [b.xyz[0], b.xyz[2] + b.height / 2]), ...[...body].reverse().map(b => [b.xyz[0], b.xyz[2] - b.height / 2])], 'fill="var(--context)" fill-opacity="0.75"')}
      ${poly(tail, 'fill="var(--context)" fill-opacity="0.5"')}${poly(section, 'fill="var(--ink2)"')}
      ${seg([vt.le[0] - 0.05, vt.le[2] - 0.05 * Math.tan(rad(-P.vtail_incidence))], [vt.te[0] + 0.03, vt.te[2] + 0.03 * Math.tan(rad(-P.vtail_incidence))], 'stroke="var(--ink2)" stroke-dasharray="5 4"')}
      ${seg(along(0.5), along(-0.085), `stroke="var(--b)" stroke-width="${n ? 4 : 2.2}" marker-end="url(#arrow-b)"`)}
      ${seg(wind(0), wind(0.19), `stroke="var(--a)" stroke-width="${n ? 4 : 2.2}" marker-end="url(#arrow-a)"`)}
      <circle cx="${X(cg[0])}" cy="${Y(cg[2])}" r="${n ? 10 : 6}" fill="var(--bg)" stroke="var(--ink)" stroke-width="${n ? 4 : 2.5}"/>
      ${text(cg[0] + 0.012, cg[2] - (n ? 0.028 : 0.006), 'CG')}${text(along(0.5)[0], along(0.5)[1] + 0.008, `${f(down, 0)}° down: the thrust’s line`, 'text-anchor="middle" fill="var(--b)"')}
      ${text(wind(0.19)[0] + 0.01, wind(0.19)[1] - (n ? 0.03 : 0.012), `the air at least sink, ${f(alpha, 1)}° from below`, 'fill="var(--a)"')}
      ${text(tip.te[0] * 0.5, tip.le[2] + 0.012, `wing’s root: ${f(P.wing_twists[0], 0)}° to the boom`, 'fill="var(--ink2)"')}${text(vt.te[0] - (n ? 0.0 : 0.02), vt.le[2] - (n ? 0.05 : 0.035), `tail ${minus(P.vtail_incidence, 1)}°`, 'text-anchor="end" fill="var(--ink2)"')}</svg>`;
  }

  TABS.propulsion = el => {
    const climb = get(pk, 'hands_off', 'climb60'), w = d.power, T = r.thrust_line, own = T.down.findIndex(x => x === T.own), g2 = by('g2'), g3 = by('g3'), big = by('f1404_2900'), low = by('rewound'), blade = key => r.choices.blades.find(q => q.key === key);
    const winding = (runs.fastest.torque / M.constant) ** 2;
    block(el, facts([
      ['Asked', `At full throttle, a climb of ${f(r.asked.climb_rate, 1)} m/s, and ${f(r.asked.ascent, 0)} m of height per charge.`],
      ['Reached', `${f(p.climb_rate, 2)} m/s, and ${f(p.total_ascent, 0)} m. Neither held the optimum back. At ${f(easy, 0)}% throttle, where it climbs by itself: ${f(w.cheapest.climb_rate, 2)} m/s, and ${f(w.mission_cheapest.climbs[1] * w.mission_cheapest.heights[1], 0)} m. The propeller’s thrust is good to about ${pc(Math.max(...W.fit.blind))}% until it is ${atLink('propulsion', 'propeller-doubt', 'measured')}.`],
      ['What limits it', `The motor turns slower than it would like to. Of the cell’s ${f(full.cell, 1)} W, ${pc(full.shaft / full.cell)}% reach the shaft and ${pc(full.thrust_power / full.cell)}% become thrust times airspeed. ${atLink('propulsion', 'better-drive', 'Why this propeller')}.`]]));
    block(el, `<h2 id="matching">How motor and propeller match</h2><p>They run where the motor’s torque, which falls with speed, meets the propeller’s, which grows with its square. At full throttle that is at ${thousands(w.fastest.rpm)} rpm, ${runs.fastest.rpm < 0.8 * r.most.fastest.rpm ? 'well to the left of' : 'near'} the ${thousands(r.most.fastest.rpm)} rpm at which the motor gives its most power.</p>`, div => {
      matching(div);
      div.insertAdjacentHTML('beforeend', `<p class="meta">Large dots: the climbs at full throttle, at ${f(runs.fastest.speed, 1)} m/s, and at ${f(easy, 0)}%, at ${f(runs.cheapest.speed, 1)} m/s. The propeller has three lines, at 0, ${f(r.flights.glide.speed, 1)} and ${f(r.flights.climb.speed, 1)} m/s, which nearly fall on one another: its power coefficient hardly changes with airspeed here. Each ends where the propeller’s data do. Drela’s motor model: torque = (current − no-load current) / K<sub>v</sub>. The cell is at its mean ${f(C.voltage, 1)} V, with its resistance in the lines.</p>
        <p><b>The bound.</b> A turning motor makes a voltage of its own, speed over K<sub>v</sub>: here ${f(now.back_emf, 2)} V of the ${f(now.motor_voltage, 2)} V that the ESC gets. The rest drives current through resistance and becomes heat. So the motor with its ESC cannot pass ${pc(now.back_emf / now.motor_voltage)}%, and reaches ${pc(now.motor_efficiency)}%. A motor that runs near its best would be at 60 to 70%.</p>`);
    });
    block(el, `<h2 id="power-flow">Where the cell’s power goes</h2><p>In the two climbs: the fastest, and the one that takes the least of the charge.</p><style>.flow { display: block; width: 100%; max-width: 470px; height: auto; } .flow text { font: 13.5px system-ui, "Segoe UI", Roboto, Arial, sans-serif; fill: var(--ink); }</style>
      <div class="two">${flow(full, `Full throttle, ${f(w.fastest.airspeed, 1)} m/s`)}${flow(part, `${f(easy, 0)}% throttle, ${f(w.cheapest.airspeed, 1)} m/s`)}</div>
      <p class="meta">Widths to one scale. The split between the winding and what is ahead of it (ESC, leads, plugs) rests on the resistance of another maker’s motor of this size; their sum does not. The avionics’ ${f(1e3 * C.avionics, 0)} mA is not in it.</p>`);
    more(el, 'More: thrust, current and each step’s efficiency against airspeed', overSpeed, 'drive-over-speed');
    more(el, 'More: every number of the two climbs', box => TABS.powerBudget(box, d), 'power-budget');

    const cam = blade('cam'), old = blade('hyperflight'), sold_ = blade('haoye'), flat = blade('flatter'), best = q => r.choices.lines[q].reduce((a, b) => (b.ascent > a.ascent ? b : a));
    block(el, `<h2 id="better-drive">Why this propeller, and this motor</h2>
      <p>The motor came with the receiver, ESC and servos, as one set, and is on hand. So the propeller was chosen for it. A motor wastes least when it turns fast, and a small propeller of low pitch lets it. Height per charge grows as the diameter shrinks, until the propeller itself gets too poor.</p>`, diameters);
    block(el, `<ul class="plain">
        <li><b>Chosen: ${W.sold.length ? esc(W.sold[0].name.replace(/ x /g, ' × ')) : `${inch(W.diameter)} × ${inch(W.pitch)} in`}.</b> ${f(now.climb_rate, 2)} m/s and ${f(now.ascent, 0)} m at full throttle. HyperFlight’s larger 5.5 × 3.3 in climb at ${f(old.full.climb_rate, 2)} m/s, but only ${f(old.full.ascent, 0)} m.</li>
        <li><b>Pitch counts as much as diameter.</b> The 4.5 × 3 in blades give ${f(sold_.full.ascent, 0)} m as they are sold, and ${f(flat.full.ascent, 0)} m when they stand 3° flatter. They are the second choice, on a spinner printed with its cheeks turned by that much.</li>
        <li><b>Molded, not printed.</b> Printed blades can have any size, but UIUC’s printed ones had more drag. The best would climb ${f(best('printed').ascent, 0)} m, and the chosen ones ${f(cam.full.ascent, 0)}.</li>
        <li><b>Smaller than what is sold.</b> The best molded blade would be ${f(best('molded').diameter, 1)} in and climb ${f(best('molded').ascent, 0)} m, at ${f(best('molded').climb_rate, 2)} m/s. No blade that folds back was found under 4.1 in.</li></ul>${choicesTable()}
      <p>To buy: ${W.sold.map((q, k) => `${k ? 'second choice, ' : ''}${esc(q.name.replace(/ x /g, ' × '))} (${q.shops.map(x => `<a href="${esc(x.url)}">${esc(x.name)}</a>`).join(', ')})`).join('; ') || 'blades of this size'}.</p>`);
    block(el, '<h3 id="other-drives">Would another drive do better?</h3>', others);
    block(el, `<ul class="plain">
        <li><b>A gear</b> gains the most height. At 2 : 1 the climb is ${f(g2.climb_rate, 2)} m/s, with ${f(g2.ascent, 0)} m per charge. At 3 : 1 the drive reaches ${pc(g3.motor_efficiency)}%, but one cell no longer turns the motor fast enough: ${f(g3.climb_rate, 2)} m/s. The gear’s ${pc(r.gear.efficiency)}% and ${f(1e3 * r.gear.mass, 1)} g are judged, and no gear for this motor was found on sale.</li>
        <li><b>A lower K<sub>v</sub> alone</b> does not do it. The heat in the winding for a given torque depends on the motor’s copper and magnets, not on its turns: ${f(winding, 1)} W at this climb’s torque, at any K<sub>v</sub>. Fewer amperes save only in the ESC and leads, and one cell then lacks the voltage: wound for ${thousands(low.kv)} rpm/V it would climb at ${f(low.climb_rate, 2)} m/s, and ${f(low.ascent, 0)} m.</li>
        <li><b>A bigger motor</b> has more copper: the F1404 reaches ${pc(big.motor_efficiency)}% with this propeller, and ${f(big.ascent, 0)} m. But it turns it slower, for a climb of ${f(big.climb_rate, 2)} m/s, and weighs ${f(1e3 * big.more, 1)} g more. Its idle current is the maker’s at 10 V, which is likely too much here.</li></ul>${drivesTable()}`);
    more(el, 'More: how this was computed, and what it leaves out', box => { box.innerHTML = `<p>Each drive and each propeller goes through the same equations as the design’s: motor model, cell, and the propeller’s blade elements. Its climb rate comes from the climbs already computed for this airplane, at the same airspeed and the same thrust, times the ratio of weights. What the propeller’s stream adds in drag is counted anew for its disc. The heights differ a little from ${tabLink('performance', 'Performance')}, whose climb is the optimizer’s own.</p>
      <p>Left out: the trim at another weight or balance, and the spinner’s share of a smaller disc. The ${f(M.resistance - M.winding, 1)} Ω ahead of the winding is taken as the same for every motor.</p><p>Also sold for one cell is the AP-05, of 5,000 rpm/V and 5.7 g. Its maker gives the same static thrust with the same test propeller as this motor’s, and no resistance, so it cannot be computed.</p>`; }, 'better-drive-method');

    block(el, `<h2 id="parts">The parts, and where their numbers come from</h2>` + table(['', 'What it is', 'Source'], [
      row(['<span id="motor">Motor</span>', words('Happymodel EX1103, brushless: 11 × 3 mm stator, 1.5 mm shaft, direct drive'), words('Sold with the brick (receiver, ESC and servos)')]),
      row(['K<sub>v</sub>', words(`${thousands(M.kv)} rpm/V, which is ${f(1e3 * M.torque_per_amp, 2)} N·mm per ampere`), words('Maker and seller')]),
      row(['Resistance, with ESC and leads', words(`${f(M.resistance, 2)} Ω`), words(`Fitted to one static test of this motor with a GWS 5 × 3 in propeller: ${f(1e3 * M.test.thrust / 9.81, 0)} g at ${f(M.test.current, 1)} A and ${f(M.test.voltage, 1)} V. The thrust gives ${f(M.check.resistance_from_thrust, 2)} Ω, the current ${f(M.check.resistance_from_current, 2)}`)]),
      row(['Of that, the winding', words(`${f(M.winding, 2)} Ω`), words('Of a like motor of another maker, from a seller’s listing. Happymodel gives none')]),
      row(['No-load current', words(`${f(M.no_load, 2)} A`), words('Maker: 0.12 to 0.14 A, at an unstated voltage')]),
      row(['Motor’s mass', words(`${f(1e3 * M.mass, 2)} g with its leads`), words('Weighed')]),
      row(['ESC', words(`In the brick: at most ${f(r.esc.current_max, 0)} A. Modeled as an ideal chopper: at a throttle of 60% the motor sees 60% of the cell’s voltage`), words('Seller. It has no brake setting')]),
      row(['<span id="cell">Cell</span>', words(`One LiPo of ${mAh(C.capacity)} mAh, ${f(1e3 * C.mass, 1)} g, ${C.size.map(x => f(1e3 * x, 0)).join(' × ')} mm`), words('Mass and size: lines fitted to cells that are sold. This size was held, as several makers sell it')]),
      row(['Its resistance', words(`${f(1e3 * C.resistance, 0)} mΩ: at ${f(w.fastest.battery_current, 1)} A it sags by ${f(C.resistance * w.fastest.battery_current, 2)} V from ${f(C.voltage, 1)} V, its mean over a discharge`), words('From bench tests of cells of 300 to 550 mAh, in inverse proportion to capacity')]),
      row(['Its charge', words(`${pc(C.usable)}% is used. At most ${f(C.current_max, 1)} A (25 times the capacity per hour)`), words('Judged, for age and cold; the maximum from one seller’s rating')]),
      row(['<span id="propeller">Propeller</span>', words(`${W.sold.length ? esc(W.sold[0].name.replace(/ x /g, ' × ')) + ' folding blades' : `Folding blades, ${inch(W.diameter)} × ${inch(W.pitch)} in`} (diameter × pitch), on a printed spinner of 25.5 mm: ${f(1e3 * W.mass, 1)} g, ${f(1e3 * W.blades_mass, 1)} g of it the blades`), words('Seller for the size. No seller gives the blades’ mass: it is another pair’s, in proportion to the area')]),
      row(['Its thrust and torque', words(W.fitted ? 'Blade elements with the swirl and tip losses of Drela’s QPROP. The lift and drag of the blade’s section are fitted to measured small propellers' : 'Coefficients of two 9 in carbon folding propellers, mixed to this pitch'), words(W.fitted ? `University of Illinois (UIUC) tests, vol. 2: ${W.fit.propellers} propellers of 2.2 to 5.5 in` : 'University of Illinois (UIUC) tests, vol. 3')])]) +
      `<p id="propeller-doubt"><b>How good the propeller’s model is.</b> One section serves all ${W.fit.propellers} propellers of the fit. For a blade that nobody has tested, as this one, its errors (root mean square) are ${pc(W.fit.blind[0])}% in thrust and ${pc(W.fit.blind[1])}% in torque standing still, ${pc(W.fit.blind[2])} and ${pc(W.fit.blind[3])}% in flight. With a blade’s own angle of no lift and drag, they are ${W.fit.own.map(x => pc(x)).join(', ')}%. Thrust and torque err together, so climb rate and height are good to about 8%. Two static tests of this motor, with other propellers, pulled ${pc(W.fit.motor_tests)}% more than this model has at their current. Sections computed by NeuralFoil or XFoil are not used: at these Reynolds numbers, 8,000 to 40,000, they give small propellers far too little thrust.</p>
      <p><b>The bench test settles it.</b> Standing still at full throttle, the model has ${f(W.test.pull, 0)} g of pull at ${f(W.test.current, 1)} A and ${thousands(100 * Math.round(W.test.rpm / 100))} rpm. Under ${f(W.test.least, 0)} g at that current, take the other blades (${buildPart(/pod and boom/i)}).</p>
      <p><b>Why it folds.</b> Folded, the blades add ${f(1e4 * W.folded, 1)} cm² of drag area (an estimate), ${f(1e3 * W.sink_folded, 1)} mm/s of sink. The rigid 5 × 3 in propeller sold with the motor has ${f(1e4 * W.rigid, 1)} cm² of blade. Stopped or windmilling, as the ESC has no brake, that would cost ${f(1e3 * W.sink_rigid, 0)} mm/s: the power of that drag at least sink over the weight, with no new trim.</p>`);
    more(el, 'More: the propeller’s coefficients, and the blades as drawn', box => {
      const t = theme(), q = W.data, b = W.drawn, mm = b.radius.map(x => 1e3 * x), climbing = vline(w.fastest.airspeed / (w.fastest.rpm / 60 * W.diameter), t.ctx), J = { range: [0, 1.05 * maxOf(q.J)] }, k = Math.min(3, q.J.length - 1);
      chart(plotDiv(box), { mr: 16, panelPx: narrow() ? 160 : 190, panels: [
        { title: 'Thrust and power coefficients [–]', free: true, x: { ...J, showticklabels: false }, y: { range: [0, 1.2 * maxOf([...q.CT, ...q.CP])] }, traces: [line(q.J, q.CT, t.a), line(q.J, q.CP, t.b)], ann: [label(q.J[k], q.CT[k], 'C<sub>T</sub>', t.a, { yanchor: 'bottom', yshift: 4 }), label(q.J[k], q.CP[k], 'C<sub>P</sub>', t.b, { yanchor: 'top', yshift: -4 })], shapes: [climbing] },
        { title: 'Propeller’s efficiency, J C<sub>T</sub> / C<sub>P</sub> [–]', free: true, xtitle: 'Advance ratio J = V / (n D) [–]', x: J, y: { range: [0, 0.8] }, traces: [line(q.J, q.J.map((x, i) => x * q.CT[i] / q.CP[i]), t.a)], shapes: [climbing] },
        { title: 'Chord of a blade as drawn [mm]', free: true, xtitle: 'Radius [mm]', x: { range: [0, 1050 * b.tip] }, y: { range: [0, 15] }, traces: [line(mm, b.chord.map(x => 1e3 * x), t.a, { mode: 'lines+markers' })] },
      ], gap: 74 });
      box.insertAdjacentHTML('beforeend', `<p class="meta">C<sub>T</sub> = thrust / (ρ n² D⁴), C<sub>P</sub> = shaft power / (ρ n³ D⁵), n in turns per second, at the speed of the full-throttle climb; dotted: that climb, where the propeller’s efficiency is ${pc(now.propeller_efficiency)}%. The blades are drawn with a constant pitch of ${f(1e3 * b.pitch, 0)} mm: ${f(b.angle_75, 1)}° at three quarters of the radius, where the chord is ${f(1e3 * b.chord_75, 1)} mm. They turn back on pins ${f(1e3 * b.hinge, 0)} mm from the axis. The outline is that of a like blade by its photograph, as no maker gives one.</p>`);
    }, 'propeller-data');

    const h = r.heat, over = (s, edge) => h.cases.fastest[edge].rise[h.seconds.indexOf(s)] > h.plate_softens - h.air, rise = (k, s) => { const i = h.seconds.indexOf(s); return h.cases[k].map(q => f(5 * Math.round(q.rise[i] / 5), 0)).join(' to '); };
    block(el, `<h2 id="motor-heat">How warm the motor gets: an estimate</h2><p>At full throttle, ${rise('fastest', 20)} K above the air after 20 s, and ${rise('fastest', 60)} K after 60 s. At ${f(easy, 0)}%, ${rise('cheapest', 20)} and ${rise('cheapest', 60)} K. The motor’s plate, of PETG, softens near ${f(h.plate_softens, 0)} °C: ${f(h.plate_softens - h.air, 0)} K above air of ${f(h.air, 0)} °C, the dashed line. ${over(60, 0) ? 'A minute of full throttle passes it by either bound' : 'A minute of full throttle passes it by the upper bound'}, ${over(20, 1) ? '20 s by the upper one only' : 'and 20 s by neither'}. So climb at ${f(easy, 0)}%, or keep full throttle short, until the motor’s temperature has been measured.</p>`, heat);
    block(el, `<p class="meta">One lump of ${f(h.heat_capacity, 1)} J/K (the maker’s 3.7 g of steel, copper and magnets), cooled through the ${f(1e4 * h.area, 1)} cm² of its surface. The lower edge takes only the heat of the winding and friction, ${f(h.cases.fastest[0].watts, 1)} W, and ${f(h.cases.fastest[0].film, 0)} W/(m² K), a cylinder turning in open air (Becker, 1963). The upper edge puts all ${f(h.cases.fastest[1].watts, 1)} W of motor, ESC and leads into the motor, and has ${f(h.cases.fastest[1].film, 0)} W/(m² K), nearly still air, as it turns inside the spinner (judged). Not counted: copper’s resistance grows by 0.4% per K, and the air that is drawn through the spinner. For comparison, the maker ran this winding at up to ${f(h.bench_current, 1)} A, ${f(h.winding_at_bench, 1)} W in the winding, but on a bench, for an unstated time.</p><p>To find out: feel the motor after 20 s, as ${buildPart(/first flight/i)} says, or read it with an infrared thermometer, the spinner off.</p>`);

    block(el, `<h2 id="thrust-line">The thrust’s line</h2><p>All angles are to the boom. In the glide of least sink the air meets the boom ${f(get(d, 'polar', 'min_sink', 'alpha'), 1)}° from below. The path falls by ${f(Math.abs(get(d, 'polar', 'min_sink', 'gamma')), 1)}°, so the nose stands ${f(get(d, 'polar', 'min_sink', 'alpha') + get(d, 'polar', 'min_sink', 'gamma'), 1)}° above the horizon.</p>${sideView()}`, div => {
      const t = theme(), line_ = T.over[own], zero = T.over[0], k = T.over.findIndex(x => x > 0), level = T.down[k] - T.over[k] / (T.over[k] - T.over[k - 1]);
      div.insertAdjacentHTML('beforeend', `<p>The motor sits low: along the boom, its pull would pass ${f(-1e3 * zero, 0)} mm under the CG. Leaned ${f(T.own, 0)}° down, it passes ${f(1e3 * line_, 0)} mm over it. In the full-throttle climb, with ${f(w.fastest.thrust, 2)} N, that changes its moment from ${nmm(T.moment[0])} N·mm nose up, as much as a CG ${f(1e3 * T.as_cg[0], 0)} mm farther aft, to ${nmm(-T.moment[own])} N·mm nose down.</p>`);
      chart(plotDiv(div), { xtitle: 'Motor leaned down [deg]', panelPx: narrow() ? 170 : 200, panels: [{ title: narrow() ? 'The thrust’s moment, nose up [N·mm]' : 'Moment of the thrust about the CG, nose up positive [N·mm]', traces: [line(T.down, T.moment.map(x => 1e3 * x), t.a), mark(T.own, 1e3 * T.moment[own], t.b, 'as designed', { marker: { size: 12, color: t.b } })], shapes: [hline(0, t.ctx, 'solid')], ann: [label(T.own, 1e3 * T.moment[own], 'as designed', t.b, { yanchor: 'bottom', yshift: 8, xshift: 4 })] }] });
      div.insertAdjacentHTML('beforeend', `<p><b>Why ${f(T.own, 0)}° and not the ${f(level, 0)}° that would zero this moment.</b> The propeller’s stream leaves along the shaft, and blows on the wing’s root and the tail. That is not in the chart, and only the simulator has it. It flew 0 to 12° down with the sticks held, on a close forerunner of this design: at full throttle the nose rose slowest at ${f(T.own, 0)}°. Between 6 and 12° little changes. No angle makes the full-throttle climb fly by itself (${tabLink('steady', 'Stability')}).</p>
        <p><b>Why ${f(P.motor_right, 0)}° to the side.</b> The propeller’s torque asks for rudder one way, and the swirl of its stream on the tail for more of it the other way. What is left is a small difference of two uncertain numbers${climb ? `: in the simulator, ${f(Math.abs(climb.rudder), 1)}° of rudder at ${f(easy, 0)}% throttle` : ''}. The uneven pull of the blades at an angle to the air (the P-factor) is smaller still. So the sign of a side tilt is not known, and printed shims of 1 and 2° let the first flights decide.</p>`);
    });
  };
})();
