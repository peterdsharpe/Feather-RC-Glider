// The tab Mass: what the airplane weighs, each item with its own entry, and its mass properties (feather/review/parts.py)
'use strict';
(function () {
  const { add, kit, d, P, pk, L, R, table, num, words, facts, link, tabLink, atLink, more, upper, minus, list } = window.Review;
  const { esc, ok, f, pct, get, narrow, theme, rgba, block, row, label, range, chart, plotDiv, mark, partName } = kit;
  const M = R.parts;
  if (!M) return;
  // Where entries link to on other tabs: the cards of the decisions are drawn there only if `R.decisions` has them
  const DECISIONS = new Set(Object.values(get(R, 'decisions', 'cards') || {}).flatMap(q => Object.keys(q)));
  const STRENGTH = ['strength', 'sizing'], STOCK = ['build', 'stock-to-buy'], BILL = ['build', 'bill-of-materials'], COST = ['assumptions', 'if-wrong'];

  const g = (x, n = 2) => f(1e3 * x, n), mm = (x, n = 1) => minus(1e3 * x, n), total = d.mass.total, cg = d.mass.cg;
  const of = Object.fromEntries(M.items.map(q => [q.name, q])), sum = (rows, key = 'mass') => rows.reduce((s, q) => s + q[key], 0);
  const groups = Object.entries(M.groups).map(([k, name]) => [k, name, M.items.filter(q => q.group === k).sort((a, b) => b.mass - a.mass)]);
  const COLOR = { wing: 'var(--a)', tail: 'var(--b)', control: 'var(--b)', propulsion: 'var(--ink2)', body: 'var(--context)', allowance: 'var(--context)' };
  const toEntry = (name, text) => atLink('masshours', `part-${name}`, text || esc(partName(name)));
  const pieceName = q => partName(q);
  const perGram = 1e3 * M.sink_per_gram, // [mm/s]
     tail = M.moves.find(q => q.where === 'the tail'), nose = M.moves[0], C = M.cad;

  ///// The parts of the 3D view that belong to an item

  const meshOf = q => { const rows = new Set(q.bom.map(k => k + 1)); return p => rows.has(p.row); };
  const itemOf = p => M.items.find(q => q.bom.includes(p.row - 1));
  window.Review.partEntry = p => { const q = itemOf(p); return q ? `<br>${toEntry(q.name, `${esc(partName(q.name))}: what it is, and its mass`)}` : ''; };
  // #tab=shape&part=motor: that item alone, the rest faint
  const alone = () => {
    const at = new URLSearchParams(location.hash.slice(1)), q = of[at.get('part')], box = document.querySelector('#shape .viewer');
    if (at.get('tab') !== 'shape' || !box || !box.viewer) return;
    box.viewer.single(q ? meshOf(q) : null);
    if (q) document.getElementById('shape').scrollIntoView();
  };
  addEventListener('hashchange', () => setTimeout(alone));
  addEventListener('load', () => setTimeout(alone));
  let painter = null;
  const pictures = {};
  function picture(img, q) {
    const dark = matchMedia('(prefers-color-scheme: dark)').matches, key = `${q.name}|${dark}`;
    try {
      if (!pictures[key]) {
        if (painter && painter.dark !== dark) { painter.dispose(); painter = null; }
        painter = painter || Object.assign(window.FeatherViewer.painter(d.mesh, dark), { dark });
        pictures[key] = painter.picture(meshOf(q), 400, 250);
      }
      img.src = pictures[key];
    } catch (e) { console.warn(e); img.remove(); } // No WebGL here: the words do without
  }

  ///// The chart: each row a link

  const bars = () => {
    const rows = M.items.filter(q => q.mass > 5e-6).sort((a, b) => b.mass - a.mass), most = rows[0].mass;
    return `<div class="massbars">${rows.map(q => {
      const parts = q.pieces || [['', q.mass]], own = sum(parts.map(([, m]) => ({ mass: m })));
      return `<a href="#tab=masshours&at=part-${q.name}"><span class="name">${esc(partName(q.name))}</span><span class="bar">${parts.map(([name, m]) => `<i style="width:${f(100 * m / own * q.mass / most, 2)}%;background:${COLOR[q.group]}" title="${esc(name ? `${pieceName(name)}: ` : '')}${g(m)} g"></i>`).join('')}</span><span class="g">${g(q.mass)} g</span></a>`;
    }).join('')}</div>`;
  };

  ///// An entry

  // The bill's rows of an item, those that differ in size or side alone as one
  const made = q => {
    const by = {};
    for (const k of q.bom) {
      const r = pk.bom[k], name = r.parts.replace(/ \.\. .*/, '').replace(/_(?:left|right|front|rear|top|bottom|inner|outer|\d+)(?=_|$)/g, '').replace(/_(?:nose|tail)$/, '');
      const key = [name, r.material, r.stock].join('|');
      (by[key] = by[key] || { name, r, n: 0, m: 0, sizes: new Set() }).n += r.quantity;
      by[key].m += r.mass_total_g; by[key].sizes.add(r.size_mm);
    }
    return Object.values(by);
  };
  const units = q => esc(q.replace(/m\^2/g, 'm²').replace(/m\^3/g, 'm³').replace(/\bum\b/, 'µm'));
  const stockText = r => units((r.stock || r.material).replace(/ \(settings: notes\)$/, '').replace(/^([\d.]+ mm sheet)$/, `$1 of ${r.material}`));
  const entry = q => box => {
    const links = [];
    if (q.stock.length) links.push(['To buy', `${q.stock.map(k => atLink('build', `stock-${k + 1}`, units(pk.stock[k].parts))).join(' · ')}; ${atLink(...BILL, 'the bill of materials')}`]);
    if (q.step) links.push(['Built in', atLink('build', `build-${q.step.join('-')}`, `Build, part ${q.step[0]}, step ${q.step[1]}`)]);
    if (q.sheets.length) links.push([q.sheets.length > 1 ? 'Drawings' : 'Drawing', q.sheets.map(k => link(pk.sheets[k][0], `sheet ${k + 1}, ${pk.sheets[k][1]}`)).join(' · ')]);
    if (q.sized) links.push(['Strength', atLink(...STRENGTH, 'What sizes each part')]);
    const why = q.why.filter(k => DECISIONS.has(k));
    if (why.length) links.push(['Why so', why.map(k => atLink('design', `why-${k}`, esc(Object.values(R.decisions.cards).find(c => c[k])[k].title || k))).join(' · ')]);
    if (q.name === 'motor' || q.name === 'propeller' || q.name === 'battery') links.push(['How it performs', `${tabLink('propulsion', 'Propulsion')} · ${tabLink('performance', 'Climb')}`]);
    const pieces = q.pieces && q.pieces.some(r => !r[2]) && q.name !== 'pod' ? table(['Made up of', num('Mass [g]'), 'From'], q.pieces.map(([name, m, drawn]) => row([esc(pieceName(name)), minus(1e3 * m, 2), words(drawn ? 'its parts' : 'an allowance')]))) : '';
    const rows = made(q), cad = q.cad;
    const inCad = rows.length ? `<h3>In the CAD</h3>${table(['Part', 'Made from', num('Size [mm]'), num('Number'), num('Mass, all [g]')], rows.map(r => row([esc(partName(r.name)), words(stockText(r.r)), r.sizes.size > 2 ? `${r.sizes.size} sizes` : esc([...r.sizes].join('; ')), String(r.n), f(r.m, 2)])))}` : '';
    const against = !cad ? '' : q.name === 'glue' ? `<p>The CAD draws ${g(cad.mass)} g of it: the joint’s plate, gussets and splices, and the small parts. The rest is glue and tape.</p>`
      : Math.abs(cad.mass - q.mass) > 0.02 * q.mass || Math.abs(cad.x - q.x) > 0.005 ? `<p>The CAD’s parts weigh ${g(cad.mass)} g${q.name === 'wing_ribs' ? ', with the jig tabs that are cut off later' : q.name === 'wing_dbox' ? ', bare' : q.name === 'vtail' ? ', without the glue' : ''}, against ${g(q.mass)} g here, and balance at x = ${mm(cad.x)} mm, against ${mm(q.x)}.${Math.abs(cad.x - q.x) * q.mass / total > 1e-3 ? ` That difference is worth ${f(1e3 * Math.abs(cad.x - q.x) * q.mass / total, 1)} mm of the airplane’s CG (${atLink('masshours', 'mass-band', 'the CG by the CAD')}).` : ''}</p>` : '';
    box.innerHTML = `<div class="entry"><div><p>${esc(q.what)}</p>${facts([
      ['Mass', `<b>${g(q.mass)} g</b>, ${pct(q.mass / total)}% of the airplane`],
      ['Center of mass', `x = ${mm(q.x)} mm, z = ${mm(q.z)} mm (x aft and z up, from the wing root’s leading edge)`],
      ['Where the mass is from', `${esc(q.basis)}${q.url ? ` (<a href="${esc(q.url[0])}">${esc(q.url[1])}</a>)` : ''}`],
      q.error > 5e-6 ? ['How uncertain', `± ${g(q.error)} g. ${esc(q.doubt)}`] : null,
      ...links,
    ])}</div>${q.bom.length ? `<div><a href="#tab=shape&part=${q.name}"><img width="400" height="250" alt="${esc(partName(q.name))}, in the airplane"></a><p class="meta"><a href="#tab=shape&part=${q.name}">Show it in the 3D view</a></p></div>` : ''}</div>${pieces}${against}${inCad}`;
    const img = box.querySelector('.entry img');
    if (img) setTimeout(() => img.isConnected && picture(img, q), 30);
  };

  ///// The mass statement, the band, and what moves the CG

  const TAG = { weighed: 'weighed', 'maker’s figure': 'seller’s figure', computed: 'computed', judged: 'judged' };
  const statement = div => {
    const cells = (rows, name, strong = false) => {
      const m = sum(rows), x = rows.reduce((s, q) => s + q.mass * q.x, 0) / m, z = rows.reduce((s, q) => s + q.mass * q.z, 0) / m, b = v => (strong ? `<b>${v}</b>` : v);
      return [b(name), b(g(m)), b(pct(m / total)), b(mm(x)), b(mm(z)), b(minus(Math.round(1e6 * m * x) + 0, 0))];
    };
    const rows = groups.flatMap(([k, name, its]) => [
      row([...cells(its, name, true), '', ''], 'group'),
      ...its.flatMap(q => [row([...cells([q], toEntry(q.name)), g(q.error), words(TAG[q.source])]),
        ...(q.name === 'pod' || q.name === 'glue' ? q.pieces.map(([n, m]) => row([esc(pieceName(n)), minus(1e3 * m, 2), pct(m / total), '', '', '', '', ''], 'piece')) : [])]),
    ]);
    rows.push(row([...cells(M.items, 'All-up', true), `<b>${g(M.band.mass)}</b>`, '']));
    div.insertAdjacentHTML('beforeend', `${kit.table(['Item', num('Mass [g]'), num('Share [%]'), num('x [mm]'), num('z [mm]'), num('Moment m·x [g·mm]'), num('Standard error [g]'), 'Its mass is'], rows)}
      <p class="meta">x aft and z up from the wing root’s leading edge; all of it is symmetric about y = 0 but for a few parts of the pod. The motor, electronics, cell, mounts, and shell are points here; the wing’s parts, the boom, and the tail have their length. ${link('analysis/mass.csv', 'The list as CSV')}. The CAD’s parts weigh ${f(pk.totals.cad_flown_g, 1)} g; with the allowances, the CAD’s airplane is ${f(pk.totals.cad_all_up_g, 1)} g (${link('cad/masses.txt', 'the CAD against this list')}).</p>`);
  };

  add('masshours', 'first', el => {
    const t = theme(), by = k => sum(M.items.filter(q => q.source === k)), bought = ['motor', 'motor_bolts', 'propeller', 'battery', 'brick', 'boom'].map(k => of[k]), wing = sum(M.items.filter(q => q.group === 'wing'));
    const worst = [...M.items].sort((a, b) => b.error - a.error).slice(0, 3);
    block(el, `<h2>All-up mass ${f(1e3 * total, 1)} g</h2>${facts([
      ['Asked', `No limit on the mass: each gram costs sink, and the optimizer weighed it against all else${M.sink_per_gram ? `. Now a gram more costs ${f(perGram, 2)} mm/s (${atLink(...COST, 'Assumptions')})` : ''}`],
      ['Reached', `${f(1e3 * total, 1)} ± ${f(1e3 * M.band.mass, 1)} g, the CG ${mm(cg[0])} mm behind the wing root’s leading edge (${atLink('masshours', 'mass-band', 'how sure')})`],
      ['What limits it', `${f(1e3 * sum(bought), 1)} g are bought as they are: ${list(bought.filter(q => q.name !== 'motor_bolts').map(q => toEntry(q.name, esc(partName(q.name).replace(/^./, c => c.toLowerCase())))))}. The wing’s ${g(wing, 1)} g are the part that its construction could still change`],
    ])}<p>Choose an item to see what it is, where its mass comes from, and what else the page says of it.</p>
      <p>${[['wing', 'a', ['wing']], ['tail, control, and radio', 'b', ['tail', 'control']], ['propulsion', 'ink2', ['propulsion']], ['pod, boom, and allowances', 'ink2', ['body', 'allowance']]].map(([name, , ks], k) => `<b style="color:${['var(--a)', 'var(--b)', 'var(--ink2)', 'var(--context)'][k]}">${name}</b> ${g(sum(M.items.filter(q => ks.includes(q.group))), 1)} g`).join(' · ')}</p>${bars()}
      <p class="meta">A bar of several pieces has gaps between them. The growth is what the parts leave out; no margin for the unexpected is added.</p>`);

    block(el, '<h2>Item by item</h2>', div => {
      for (const [k, name, its] of groups) {
        div.insertAdjacentHTML('beforeend', `<h3 id="mass-${k}">${esc(name)}: ${g(sum(its), 1)} g</h3>`);
        for (const q of its) {
          more(div, `${esc(partName(q.name))} <span>${g(q.mass)} g, ${TAG[q.source]}</span>`, entry(q), `part-${q.name}`);
          div.lastElementChild.classList.add('part');
        }
      }
    });

    block(el, `<h2 id="mass-statement">Mass statement</h2><p>${g(by('weighed'), 1)} g are weighed, ${g(by('maker’s figure'), 1)} g are sellers’ figures, ${g(by('computed'), 1)} g are computed from sizes and densities, and ${g(by('judged'), 1)} g are judged.</p>`, statement);

    const slide = 1e3 * C.slide[0] * C.per_slide, cell = 1e3 * C.cell * of.battery.mass / total, off = 1e3 * (cg[0] - C.x);
    block(el, `<h2 id="mass-band">How sure are mass and CG?</h2>
      <p><b>${f(1e3 * total, 1)} ± ${f(1e3 * M.band.mass, 1)} g, and ${mm(cg[0])} ± ${f(1e3 * M.band.x, 1)} mm</b> before the airplane is balanced, by one standard error: the items’ errors, root sum square, with those of one cause (balsa’s density, the carbon strip, the foamed prints) added up first. Most of the errors are judged. ${upper(list(worst.map(q => toEntry(q.name, esc(partName(q.name))))))} make most of it. Sums of parts tend to come out light (one free-flight wing of this size weighed twice as much: ${atLink(...COST, 'Assumptions')}), so a heavier airplane is more likely than a lighter one.</p>
      ${Math.abs(off) > 2 ? `<p><b>The CAD balances ${f(Math.abs(off), 1)} mm farther ${off > 0 ? 'forward' : 'aft'}: at ${mm(C.x)} mm, not ${mm(cg[0])}.</b> This takes each part where it is drawn, and the allowances where the list has them. The largest differences: ${list(C.shifts.slice(0, 3).map(([k, x]) => `${toEntry(k)} ${x < 0 ? '−' : '+'}${f(1e3 * Math.abs(x), 1)} mm`))}. The list puts the mounts halfway between the nose and the wing’s trailing edge; drawn, most of them stand in the nose.</p>
      <p>The balance can take it up: the wing slides ${f(1e3 * C.slide[0], 0)} mm either way on the boom before it is glued, worth ${f(slide, 1)} mm of CG, and a pad of up to ${f(1e3 * C.cell, 0)} mm ahead of the cell, aft only, is worth ${f(cell, 1)}. Together that is ${f(slide + cell, 1)} mm, ${slide + cell >= Math.abs(off) ? `so ${f(slide + cell - Math.abs(off), 1)} mm are left for other errors` : 'which is not enough'}. Where that runs out, a gram of lead at the tail moves the CG ${f(1e3 * tail.shift, 1)} mm aft (${atLink('build', `build-${of.ballast.step[0]}-${of.ballast.step[1] - 1}`, 'the balance, in Build')}). The performance and the stability on this page are for ${mm(cg[0])} mm.</p>` : ''}`);

    block(el, `<h2>What moves the CG</h2>${table(['One gram more at', num('x [mm]'), num('Moves the CG by [mm]'), num('In static margin [points]'), num('Lead in the nose that takes it back [g]')], M.moves.map(q => row([esc(q.where), mm(q.x, 0), `${q.shift > 0 ? '+' : '−'}${f(Math.abs(1e3 * q.shift), 1)}`, `${q.shift > 0 ? '−' : '+'}${f(Math.abs(100 * q.shift / M.wing_chord), 1)}`, q.ballast > 0 ? f(q.ballast, 2) : '—'])))}
      <p>Aft is positive. Each gram at the tail asks for ${f(tail.ballast, 1)} g in the nose, so it weighs ${f(1 + tail.ballast, 1)} g in all${M.sink_per_gram ? `, and costs ${f(perGram * (1 + tail.ballast), 1)} mm/s of sink (${atLink(...COST, 'what mass costs')})` : ''}. ${toEntry('vtail', 'The tail’s panels')} and ${toEntry('vtail_mount', 'adapter').replace('Tail a', 'a')} together are ${g(sum(M.items.filter(q => q.group === 'tail')), 1)} g.</p>`);

    const I = M.inertia, tilt = 0.5 * Math.atan2(2 * I.Ixz, I.Izz - I.Ixx) * 180 / Math.PI;
    block(el, `<h2 id="inertias">Inertias</h2>${table(['About the CG', num('[g·m²]'), 'Motion'], [['I<sub>xx</sub>', I.Ixx, 'roll'], ['I<sub>yy</sub>', I.Iyy, 'pitch'], ['I<sub>zz</sub>', I.Izz, 'yaw'], ['I<sub>xz</sub>', I.Ixz, 'couples roll and yaw']].map(([a, v, w]) => row([a, minus(1e3 * v, 3), words(w)])))}
      <p class="meta">Of the mass statement, with x aft and z up. I<sub>xz</sub> is the tensor’s element, −∫ x z dm: it turns the principal axes by ${f(Math.abs(tilt), 1)}° in the plane of symmetry. Turned into the axes of flight mechanics, x forward and z down, its sign stays. The air that moves with the wing is not in them.</p>`);

    more(el, 'More: where each mass sits', div => {
      const rows = M.items.filter(q => q.mass > 5e-6), most = Math.max(...rows.map(q => q.mass));
      const big = [...rows].sort((a, b) => b.mass - a.mass).slice(0, narrow() ? 4 : 8).sort((a, b) => a.z - b.z), low = k => k < Math.floor(big.length / 3); // The lowest have their names below them
      chart(plotDiv(div), { xtitle: 'x, aft of the wing root’s leading edge [mm]', panelPx: 300, panels: [{
        title: 'z, up [mm]: each item’s center of mass, its circle’s area in proportion to its mass', y: { range: range(rows.map(q => 1e3 * q.z), 0.3) },
        traces: [{ type: 'scatter', mode: 'markers', x: rows.map(q => 1e3 * q.x), y: rows.map(q => 1e3 * q.z), marker: { size: rows.map(q => 42 * Math.sqrt(q.mass / most)), color: rgba(t.a, 0.35), line: { color: t.a, width: 1 } }, text: rows.map(q => `${esc(partName(q.name))}: ${g(q.mass)} g`), hovertemplate: '%{text}<br>x %{x:.0f}, z %{y:.0f} mm<extra></extra>' },
          mark(1e3 * cg[0], 1e3 * cg[2], t.b, 'CG', { marker: { symbol: 'circle-cross-open', size: 14, color: t.b, line: { width: 2, color: t.b } } })],
        ann: [...big.map((q, k) => label(1e3 * q.x, 1e3 * q.z, esc(partName(q.name).replace(/ and .*|, .*/, '')), t.ink2, { yanchor: low(k) ? 'top' : 'bottom', yshift: (low(k) ? -1 : 1) * (4 + 21 * Math.sqrt(q.mass / most)), xanchor: 'center', xshift: 0 })), label(1e3 * cg[0], 1e3 * cg[2], 'CG', t.b, { xshift: 12 })],
      }] });
    }, 'mass-places');
  });
})();
