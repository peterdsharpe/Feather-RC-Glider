// The instruments: each a small canvas that draws one moment of the flight. `Pfd` is the row at the bottom; `PANES` are those at the
// right. A flight's moment is `t`, the telemetry by its names (sim/flight/src/telemetry.rs), with what flight.js adds to it.
'use strict';
Object.assign(window.FeatherParts = window.FeatherParts || {}, (function () {
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), DEG = Math.PI / 180;
  const fix = (v, n = 1) => (Number.isFinite(v) ? (Math.abs(v) < 0.5 * 10 ** -n ? 0 : v).toFixed(n).replace('-', '−') : '–');
  const signed = (v, n = 1) => { const s = fix(v, n); return /^[−–]/.test(s) || !Number(s) ? s : `+${s}`; };
  const FONT = 'system-ui, "Segoe UI", Roboto, Arial, sans-serif';

  // The page's colors, light or dark, and those of the simulator's own things
  function colors(el) {
    const s = getComputedStyle(el), v = n => s.getPropertyValue(n).trim(), dark = matchMedia('(prefers-color-scheme: dark)').matches;
    return { ink: v('--ink'), ink2: v('--ink2'), ink3: v('--ink3'), rule: v('--rule'), bg: v('--bg'), a: v('--a'), b: v('--b'), context: v('--context'),
      good: dark ? '#52c48a' : '#1b7f4c', bad: dark ? '#ff7b6e' : '#c22f22', sky: dark ? '#2b4a68' : '#a9cbe8', land: dark ? '#3f4a33' : '#b9c39b', plum: dark ? '#b19cf0' : '#6a4fb0' };
  }

  class Canvas {
    constructor(w, h) {
      this.w = w;
      this.el = document.createElement('canvas');
      this.el.style.width = `${w}px`;
      this.g = this.el.getContext('2d');
      this.tall(h);
    }
    tall(h) { if (this.h === h) return; this.h = h; this.el.style.height = `${h}px`; this.ratio = null; this.sharpen(); }
    sharpen() {
      const r = Math.max(1, devicePixelRatio) * (innerHeight > 1200 ? 1.25 : 1); // As page.css enlarges them
      if (this.ratio === r) return;
      this.ratio = r;
      [this.el.width, this.el.height] = [Math.round(this.w * r), Math.round(this.h * r)];
    }
    begin() { this.sharpen(); const { g, ratio: r } = this; g.written = null; g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, this.w, this.h); return g; }
  }
  // `over`: the ground's color, to stand out by from the lines that it crosses
  function text(g, s, x, y, color, { size = 11, weight = 400, align = 'left', base = 'middle', over } = {}) {
    const font = `${weight} ${size}px ${FONT}`;
    if (g.written !== font) g.font = g.written = font; // (Each setting is read anew by the browser)
    g.fillStyle = color; g.textAlign = align; g.textBaseline = base;
    if (over) { g.strokeStyle = over; g.lineWidth = 3; g.lineJoin = 'round'; g.globalAlpha = 0.75; g.strokeText(s, x, y); g.globalAlpha = 1; }
    g.fillText(s, x, y);
  }
  function stroke(g, points, color, width = 1, dash = []) {
    g.beginPath(); points.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.lineJoin = 'round'; g.stroke(); g.setLineDash([]);
  }
  const dot = (g, x, y, r, color, ring) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = color; g.fill(); if (ring) { g.strokeStyle = ring; g.lineWidth = 1.5; g.stroke(); } };
  const back = g => { g.restore(); g.written = null; };
  const inside = (g, x, y, w, h, f) => { g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); f(); back(g); };

  ///// The row at the bottom: airspeed, attitude and heading, height, energy rate

  const PFD = { w: 446, h: 172 };
  // What each part of it is, for the pointer: [x, y, w, h, name, sentence]
  const ZONES = [
    [0, 0, 74, 172, 'Airspeed', 'Speed through the air, in m/s. In the red at its lower end the wing is stalled; that at its upper end is faster than it may ever fly. S marks the speed of least sink, G that of the best glide: in a turn, those of the turn. The air is thinner up here, so every speed is some 9% higher than on the other tabs.'],
    [82, 0, 204, 22, 'Heading and wind', 'Where the nose points. The small arrow shows where the wind blows to, seen from the airplane: down is a headwind.'],
    [82, 22, 204, 118, 'Attitude', 'The airplane’s pitch and bank against the horizon. The scale above shows the bank in steps of 15°.'],
    [82, 140, 204, 32, 'Sideslip', 'The angle between the nose and the oncoming air. After a rudder input the nose swings out, and that slip banks the airplane, because its wing has dihedral.'],
    [294, 0, 74, 172, 'Height over the ground', 'In meters, above the ground under the airplane.'],
    [376, 0, 70, 172, 'Energy rate', 'How fast height and speed together grow, as a climb in m/s. This is what a variometer in a glider shows: trading speed for height does not move it. The hollow mark shows how fast the air itself rises.'],
  ];

  class Pfd {
    constructor() { this.canvas = new Canvas(PFD.w, PFD.h); this.zones = ZONES; }

    tape(g, c, x, value, unit, { scale, step, labels, digits, marks = [], bands = [], right }) {
      const w = 74, h = PFD.h, mid = h / 2, Y = v => mid - (v - value) * scale;
      inside(g, x, 12, w, h - 12, () => {
        for (const [from, to, color] of bands) { const a = clamp(Y(to), 0, h), b = clamp(Y(from), 0, h); g.fillStyle = color; g.fillRect(right ? x : x + w - 6, a, 6, b - a); }
        const first = Math.ceil((value - h / 2 / scale) / step) * step;
        for (let v = first; Y(v) > 0; v += step) {
          if (v < -1e-9) continue;
          const big = Math.abs(v / labels - Math.round(v / labels)) < 1e-6;
          stroke(g, right ? [[x + 1, Y(v)], [x + (big ? 9 : 5), Y(v)]] : [[x + w - 1, Y(v)], [x + w - (big ? 9 : 5), Y(v)]], c.ink2, 1);
          if (big && Math.abs(Y(v) - mid) > 17) text(g, fix(v, digits), right ? x + 13 : x + w - 13, Y(v), c.ink2, { align: right ? 'left' : 'right' });
        }
        for (const [v, name, color] of marks) if (Math.abs(Y(v) - mid) < h / 2 + 8) {
          stroke(g, [[x + w - 12, Y(v)], [x + w, Y(v)]], color, 2.5);
          if (Math.abs(Y(v) - mid) > 17) text(g, name, x + 9, Y(v), color, { weight: 700 });
        }
      });
      g.fillStyle = c.bg; g.strokeStyle = c.ink2; g.lineWidth = 1;
      g.beginPath(); g.roundRect(x + 0.5, mid - 14, w - 1, 28, 5); g.fill(); g.stroke();
      for (const [v, , color] of marks) if (Math.abs(Y(v) - mid) < h / 2) { g.beginPath(); g.moveTo(x + w + 1, Y(v)); g.lineTo(x + w + 7, Y(v) - 4); g.lineTo(x + w + 7, Y(v) + 4); g.fillStyle = color; g.fill(); } // Not hidden by the box
      const s = fix(value, value >= 100 ? 0 : value >= 10 && right ? 1 : 2);
      text(g, s, x + w - 24, mid + 0.5, c.ink, { size: 17, weight: 650, align: 'right' });
      text(g, unit, x + w - 5, mid + 3, c.ink2, { size: 10.5, align: 'right' });
    }

    draw(t, c) {
      const g = this.canvas.begin(), k = t.known;
      text(g, 'Airspeed', 0, 5, c.ink2, { size: 10.5 }); text(g, 'Height', 294, 5, c.ink2, { size: 10.5 }); text(g, 'Energy rate', 376, 5, c.ink2, { size: 10.5 });
      const stall = k.turn.stall * Math.sqrt(Math.max(0.05, (t.load_factor || 1) / t.turning)); // A gust or a pull loads it over the turn's own
      this.tape(g, c, 0, t.airspeed, 'm/s', { scale: 46, step: 0.2, labels: 1, digits: 0, bands: [[-1, stall, c.bad], [k.never, 99, c.bad]], marks: [[k.turn.least, 'S', c.good], [k.turn.glide, 'G', c.a]] });
      this.tape(g, c, 294, t.height, 'm', { right: true, scale: t.height > 60 ? 1.6 : 6, step: t.height > 60 ? 10 : 1, labels: t.height > 60 ? 20 : 5, digits: 0, bands: [[-9, 0, c.b]] });
      this.attitude(g, c, t);
      this.heading(g, c, t);
      this.climb(g, c, t);
    }

    attitude(g, c, t) {
      const x = 82, y = 24, w = 204, h = 114, cx = x + w / 2, cy = y + h / 2 + 6, px = 2.1; // [px/deg]
      inside(g, x, y, w, h, () => {
        g.save();
        g.translate(cx, cy); g.rotate(-t.bank * DEG); g.translate(0, t.pitch * px);
        g.globalAlpha = 0.72;
        g.fillStyle = c.sky; g.fillRect(-300, -600, 600, 600); g.fillStyle = c.land; g.fillRect(-300, 0, 600, 600);
        g.globalAlpha = 1;
        stroke(g, [[-300, 0], [300, 0]], c.ink, 1.4);
        for (let p = -80; p <= 80; p += 10) if (p) {
          const r = p % 20 ? 11 : 20;
          stroke(g, [[-r, -p * px], [r, -p * px]], c.ink2, 1);
          if (p % 20 === 0) text(g, String(Math.abs(p)), r + 4, -p * px, c.ink2, { size: 10 });
        }
        back(g);
        // The bank's scale: fixed, its pointer turns
        for (const a of [-60, -45, -30, -15, 0, 15, 30, 45, 60]) { const s = Math.sin(a * DEG), q = Math.cos(a * DEG), R = 58; stroke(g, [[cx + R * s, cy - R * q], [cx + (R + (a % 30 ? 4 : 7)) * s, cy - (R + (a % 30 ? 4 : 7)) * q]], c.ink, a ? 1 : 2); }
        const b = clamp(t.bank, -75, 75) * DEG, s = Math.sin(b), q = Math.cos(b);
        g.beginPath(); g.moveTo(cx + 57 * s, cy - 57 * q); g.lineTo(cx + 49 * s - 4.5 * q, cy - 49 * q - 4.5 * s); g.lineTo(cx + 49 * s + 4.5 * q, cy - 49 * q + 4.5 * s); g.fillStyle = c.b; g.fill();
      });
      stroke(g, [[cx - 40, cy], [cx - 14, cy], [cx - 7, cy + 6], [cx, cy], [cx + 7, cy + 6], [cx + 14, cy], [cx + 40, cy]], c.b, 2.6);
      text(g, `${fix(Math.abs(t.bank), 0)}°`, x + 5, y + h - 8, c.ink, { weight: 600 });
      text(g, `${fix(t.load_factor, 2)} g`, x + w - 5, y + h - 8, c.ink, { weight: 600, align: 'right' });
      // Sideslip: the ball where the air comes from
      const by = 152, X = v => cx + clamp(v, -20, 20) * 4;
      stroke(g, [[cx - 82, by], [cx + 82, by]], c.rule, 1);
      for (const v of [-20, -10, 0, 10, 20]) stroke(g, [[X(v), by - 5], [X(v), by + 5]], c.ink3, v ? 1 : 1.6);
      dot(g, X(t.beta), by, 5.5, Math.abs(t.beta) > 12 ? c.b : c.ink2, c.bg);
      text(g, `${fix(Math.abs(t.beta), 0)}°`, x + w, by, c.ink2, { align: 'right', size: 10.5 });
      text(g, 'Slip', x, by, c.ink2, { size: 10.5 });
    }

    heading(g, c, t) {
      const x = 82, w = 204, px = 1.7, cx = x + w / 2;
      inside(g, x, 0, w, 22, () => {
        for (let a = Math.floor((t.heading - 62) / 10) * 10; a < t.heading + 62; a += 10) {
          const at = cx + (a - t.heading) * px, n = ((a % 360) + 360) % 360, name = { 0: 'N', 90: 'E', 180: 'S', 270: 'W' }[n];
          stroke(g, [[at, 18], [at, n % 30 ? 21 : 22]], c.ink2, 1);
          if (n % 30 === 0) text(g, name || String(n), at, 10, name ? c.ink : c.ink2, { align: 'center', weight: name ? 700 : 400 });
        }
      });
      g.beginPath(); g.moveTo(cx, 18); g.lineTo(cx - 4, 24); g.lineTo(cx + 4, 24); g.fillStyle = c.b; g.fill();
      if (t.toward != null) { // The way to the ring; at the edge, if it is farther round
        const off = ((t.toward - t.heading + 540) % 360) - 180, at = cx + clamp(off, -58, 58) * px;
        g.beginPath(); g.moveTo(at, 21); g.lineTo(at - 5, 14); g.lineTo(at + 5, 14); g.fillStyle = c.good; g.fill();
      }
      const speed = Math.hypot(t.wind_x, t.wind_y);
      if (speed > 0.05) { // To where it blows, the nose up
        const a = Math.atan2(t.wind_x, t.wind_y) - t.heading * DEG, ax = x + 17, ay = 40;
        g.save(); g.translate(ax, ay); g.rotate(a);
        stroke(g, [[0, 8], [0, -4]], c.ink, 1.8); g.beginPath(); g.moveTo(0, -9); g.lineTo(-4, -2); g.lineTo(4, -2); g.fillStyle = c.ink; g.fill();
        back(g);
        text(g, `${fix(speed, 1)}`, ax + 12, ay, c.ink, { size: 11 });
      }
    }

    climb(g, c, t) {
      const x = 376, mid = PFD.h / 2, R = 66, Y = v => mid - Math.sign(v) * R * Math.sqrt(Math.min(1, Math.abs(v) / 2)); // Finer about zero, 2 m/s at the ends
      stroke(g, [[x + 6, mid - R], [x + 6, mid + R]], c.rule, 1);
      for (const v of [-2, -1, -0.5, -0.2, 0, 0.2, 0.5, 1, 2]) {
        stroke(g, [[x + 6, Y(v)], [x + 12, Y(v)]], c.ink2, v ? 1 : 1.8);
        if (Math.abs(v) !== 0.2 && v) text(g, String(Math.abs(v)), x + 16, Y(v), c.ink2, { size: 10 });
      }
      const v = t.vario, up = v > 0;
      g.fillStyle = up ? c.good : c.b; g.globalAlpha = 0.8; g.fillRect(x + 1, Math.min(mid, Y(v)), 8, Math.abs(Y(v) - mid)); g.globalAlpha = 1;
      const n = Y(clamp(t.netto, -2, 2));
      g.beginPath(); g.moveTo(x + 5, n); g.lineTo(x + 10, n - 4); g.lineTo(x + 15, n); g.lineTo(x + 10, n + 4); g.closePath(); g.fillStyle = c.bg; g.fill(); g.strokeStyle = c.a; g.lineWidth = 1.6; g.stroke();
      text(g, signed(v, 2), x + 70, mid - 1, c.ink, { size: 15, weight: 650, align: 'right' });
      text(g, 'm/s', x + 70, mid + 13, c.ink2, { size: 10.5, align: 'right' });
    }
  }

  ///// The panes at the right

  const W = 274;
  // A round step of some `n` to the span: 1, 2 or 5 times a power of ten
  const round = (span, n) => { const e = 10 ** Math.floor(Math.log10(span / n)), q = span / n / e; return (q > 5 ? 10 : q > 2 ? 5 : q > 1 ? 2 : 1) * e; };
  const steps = (a, b, step) => { const out = []; for (let v = Math.ceil(a / step - 1e-6) * step; v <= b + 1e-6 * step; v += step) out.push(v); return out; };
  const places = step => Math.max(0, Math.ceil(-Math.log10(step) - 1e-9));
  // Axes in a box, with some `n` round steps each: { X, Y }
  function axes(g, c, box, xr, yr, [nx, ny], unit = '', xunit = '') {
    const X = v => box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w, Y = v => box.y + box.h - (v - yr[0]) / (yr[1] - yr[0]) * box.h, dx = nx && round(xr[1] - xr[0], nx), dy = round(yr[1] - yr[0], ny);
    if (nx) for (const v of steps(...xr, dx)) { stroke(g, [[X(v), box.y], [X(v), box.y + box.h]], c.rule, 0.7); if (!xunit || X(v) < box.x + box.w - 30) text(g, fix(v, places(dx)), X(v), box.y + box.h + 8, c.ink2, { size: 10.5, align: 'center' }); }
    text(g, xunit, box.x + box.w, box.y + box.h + 8, c.ink3, { size: 10, align: 'right' });
    for (const v of steps(...yr, dy)) { stroke(g, [[box.x, Y(v)], [box.x + box.w, Y(v)]], c.rule, 0.7); text(g, fix(v, places(dy)) + unit, box.x - 5, Math.max(6, Y(v)), c.ink2, { size: 10.5, align: 'right' }); }
    return { X, Y };
  }
  // The last seconds as a fading line of dots
  function trail(g, c, past, at) {
    const n = past.length, steps = 6;
    g.fillStyle = c.b;
    for (let s = 0; s < steps; s++) {
      g.beginPath();
      for (let k = Math.floor(n * s / steps); k < Math.floor(n * (s + 1) / steps); k++) { const [x, y] = at(past[k]); g.moveTo(x + 1.7, y); g.arc(x, y, 1.7, 0, 7); }
      g.globalAlpha = 0.08 + 0.5 * ((s + 1) / steps) ** 2; g.fill();
    }
    g.globalAlpha = 1;
  }
  // The track of the last three minutes for the map, in meters: by its age, whether the energy grew, and how fast, one path for each. Made anew as the log grows
  const AGES = 4, WIDTHS = 5;
  function track(S) {
    const { log, prefs: { ground } } = S, last = log[log.length - 1], was = S.track;
    if (was && was.last === last && was.ground === ground) return was;
    const past = S.recent(180), paths = Array.from({ length: 2 * AGES * WIDTHS }, () => null), at = p => (ground ? [p.x, p.y] : [p.x - p.blown_x, p.y - p.blown_y]);
    let before = -1;
    for (let k = 1; k < past.length; k++) {
      const v = past[k].vario, i = 2 * (WIDTHS * Math.floor(AGES * k / past.length) + Math.min(WIDTHS - 1, Math.floor(WIDTHS * Math.abs(v)))) + (v > 0), path = paths[i] || (paths[i] = new Path2D());
      if (i !== before) path.moveTo(...at(past[k - 1]));
      path.lineTo(...at(past[k]));
      before = i;
    }
    return (S.track = { last, ground, paths });
  }
  function arrow(g, [x, y], [u, v], color) {
    const far = Math.hypot(u - x, v - y), [a, b] = [(u - x) / far, (v - y) / far], r = Math.min(7, far);
    stroke(g, [[x, y], [u - a * r, v - b * r]], color, 2);
    g.beginPath(); g.moveTo(u, v); g.lineTo(u - r * a - 0.6 * r * b, v - r * b + 0.6 * r * a); g.lineTo(u - r * a + 0.6 * r * b, v - r * b - 0.6 * r * a); g.fillStyle = color; g.fill();
  }

  // Each with its name, whole and short; the heights that it can do with and would like [px]; and `now`, its one value, beside its name
  const PANES = [
    {
      id: 'energy', name: 'Energy rate', short: 'Energy', h: [70, 100],
      teaches: 'Energy height is the height that the airplane would reach if it traded all its speed for height. Drag takes from it all the time. Only the motor and rising air add to it.',
      now: t => `${signed(t.vario, 2)} m/s`,
      draw(g, c, w, h, t, S) {
        // The last minute
        const past = S.recent(60), e = past.map(p => p.energy), lo = Math.min(...e, t.energy), hi = Math.max(...e, t.energy), pad = Math.max(0.4, 0.1 * (hi - lo)), top = h - 46;
        const Y = v => top - 2 - (v - lo + pad) / (hi - lo + 2 * pad) * (top - 14);
        text(g, `Energy height ${signed(t.energy, 1)} m over the launch`, 10, 6, c.ink2, { size: 10.5 }); text(g, 'last minute', w - 10, 6, c.ink3, { size: 10, align: 'right' });
        if (past.length > 1) stroke(g, past.map(p => [10 + (w - 20) * (1 + (p.time - t.time) / 60), Y(p.energy)]), c.a, 1.8);
        // Who gives and who takes
        const zero = 142, px = 70 / S.scale('energy', Math.max(Math.abs(t.drain), t.push, Math.abs(t.netto), 0.25)), rows = [['Drag', -t.drain, c.b], ['Motor', t.push, c.plum], ['Air', t.netto, c.a]];
        rows.forEach(([name, v, color], k) => {
          const y = top + 8 + 14 * k, x = clamp(v * px, -70, 70);
          text(g, name, 10, y, c.ink2);
          g.fillStyle = color; g.fillRect(Math.min(zero, zero + x), y - 5, Math.max(1, Math.abs(x)), 10);
          text(g, `${signed(v, 2)} m/s`, w - 10, y, c.ink, { align: 'right' });
        });
        stroke(g, [[zero, top + 1], [zero, top + 43]], c.ink2, 1);
      },
    },
    {
      id: 'sink', name: 'Sink over airspeed', short: 'Sink', h: [100, 164],
      teaches: 'How fast the airplane sinks at each speed. The thin curve is for still air. Rising air lifts the whole curve, and sinking air lowers it: the thick curve is for the air that you are in, and the dot by it is your climb or sink without the motor. The number at the top is only the airplane’s own sink through the air. Above the zero line you climb. The dashed line starts at the wind’s speed and touches the thick curve at the best glide over the ground, which is faster in sinking air. The least sink here is about 0.22 m/s. At sea level it is 0.19: up here the thinner air adds some 9%, and in a calm morning the very smooth air adds 7%, as the flow over the wing stays laminar for longer and then separates.',
      now: t => `${fix(t.own_sink, 2)} m/s`,
      draw(g, c, w, h, t, S) {
        const k = t.known, box = { x: 34, y: 2, w: w - 44, h: h - 18 }, air = t.air || 0, past = S.recent(12), at = p => p.air - p.own_sink;
        const say = [[`Least sink ${fix(k.least.sink, 2)} at ${fix(k.least.V, 1)}`, c.good], k.go ? [`Best glide at ${fix(k.go.V, 1)}${Math.abs(k.go.wind) > 0.2 ? `, ${k.go.wind > 0 ? 'headwind' : 'tailwind'} ${fix(Math.abs(k.go.wind), 1)}` : ''}`, c.ink2] : [k.rises ? 'This air carries it' : 'No headway into this wind', c.ink2]];
        if (k.banked) say.unshift(k.banked.curve ? [`Dashed: in ${k.banked.bank}° of bank`, c.plum] : [`${k.banked.bank}° of bank: too steep to hold`, c.bad]);
        const clear = 1 - (10 + 12 * say.length) / box.h; // The share of the height over these words, in which the curve begins
        const { X, Y } = axes(g, c, box, S.reach('sink x', [Math.min(0.85 * k.stall, 1.9), Math.max(4.6, 1.95 * k.stall)], [t.airspeed, ...past.map(p => p.airspeed)], [0, 14]),
          S.reach('sink y', [-0.6, 0], [air - t.own_sink, air - k.least.sink, (air - k.least.sink) / clear, ...past.map(at)], [-5, 5]), [4, 4], '', 'm/s');
        const curve = (rows, up) => rows.map(p => [X(p.V), Y(up - p.sink)]), moved = Math.abs(air) > 0.04;
        inside(g, box.x, box.y, box.w + 6, box.h, () => {
          stroke(g, [[box.x, Y(0)], [box.x + box.w, Y(0)]], c.ink2, 1);
          if (moved) { // What the air does to the curve
            g.beginPath(); [...curve(k.curve, 0), ...curve(k.curve, air).reverse()].forEach(([x, y], i) => (i ? g.lineTo(x, y) : g.moveTo(x, y)));
            g.fillStyle = c.a; g.globalAlpha = 0.13; g.fill(); g.globalAlpha = 0.6; stroke(g, curve(k.curve, 0), c.a, 1.1); g.globalAlpha = 1;
          }
          stroke(g, curve(k.curve, air), c.a, 2);
          if (k.banked && k.banked.curve) stroke(g, curve(k.banked.curve, air), c.plum, 1.6, [4, 3]);
          const best = k.go; // With the wind along the path, and in this air
          if (best) {
            stroke(g, [[X(best.wind), Y(0)], [X(2 * best.V - best.wind), Y(2 * (air - best.sink))]], c.ink2, 1, [5, 4]);
            dot(g, X(best.V), Y(air - best.sink), 3.2, c.ink2);
          }
          dot(g, X(k.least.V), Y(air - k.least.sink), 3.2, c.good);
          trail(g, c, past, p => [X(p.airspeed), Y(at(p))]);
        });
        const x = clamp(X(t.airspeed), box.x, box.x + box.w), y = clamp(Y(air - t.own_sink), box.y, box.y + box.h), from = clamp(Y(-t.own_sink), box.y, box.y + box.h);
        if (moved && Math.abs(y - from) > 9) {
          arrow(g, [x, from], [x, y + Math.sign(from - y) * 5], c.a);
          const left = x > box.x + box.w - 70;
          text(g, `air ${signed(air, 2)}`, x + (left ? -7 : 7), (from + y) / 2, c.a, { size: 10.5, weight: 600, align: left ? 'right' : 'left', over: c.bg });
        }
        dot(g, x, y, 5, c.b, c.bg);
        say.reverse().forEach(([s, color], i) => text(g, s, box.x + 4, box.y + box.h - 7 - 12 * i, color, { size: 10.5, over: c.bg }));
      },
    },
    {
      id: 'lift', name: 'Lift over drag', short: 'Lift/drag', h: [106, 164],
      teaches: 'Lift divided by drag is the glide ratio: the dashed line marks the best one. In slow flight most of the drag comes from making lift (induced), in fast flight from the wing’s section (profile).',
      now: t => fix(clamp(t.lift_to_drag, -99, 99), 1),
      draw(g, c, w, h, t, S) {
        const k = t.known, box = { x: 34, y: 2, w: w - 44, h: h - 46 }, past = S.recent(12);
        const { X, Y } = axes(g, c, box, S.reach('lift x', [0, 0.12], [t.cd, ...past.map(q => q.cd)], [0, 1.5]), S.reach('lift y', [-0.1, 1.3], [t.cl, ...past.map(q => q.cl)], [-1.5, 2.5]), [4, 3]);
        text(g, 'drag coefficient', box.x + box.w, box.y + box.h - 7, c.ink3, { size: 10, align: 'right' });
        inside(g, box.x, box.y, box.w, box.h, () => {
          const p = k.curve.filter(q => q.CD);
          if (p.length) {
            stroke(g, p.map(q => [X(q.CD), Y(q.CL)]), c.a, 2);
            const best = p.reduce((a, q) => (q.CL / q.CD > a.CL / a.CD ? q : a)), per = best.CD / best.CL;
            stroke(g, [[X(0), Y(0)], [X(3 * per), Y(3)]], c.ink2, 1, [5, 4]);
            const x = Math.max(X(0.95 * per) - 5, box.x + 52), y = Y(0.95);
            text(g, `best ${fix(k.best, 1)}`, x, y, c.ink2, { size: 10.5, align: 'right', over: c.bg });
            if (y > box.y + 20 || x > box.x + 130) text(g, 'lift coefficient', box.x + 4, box.y + 7, c.ink3, { size: 10 });
          }
          trail(g, c, past, q => [X(q.cd), Y(q.cl)]);
        });
        dot(g, clamp(X(t.cd), box.x, box.x + box.w), clamp(Y(t.cl), box.y, box.y + box.h), 5, c.b, c.bg);
        // What the drag is made of
        const parts = [['Profile', t.cd_wing_profile, c.a], ['Induced', t.cd_induced, c.plum], ['Tail', t.cd_tail, c.good], ['Body', t.cd_body, c.context]], sum = t.phase === 1 ? parts.reduce((s, q) => s + Math.max(0, q[1]), 0) : 0; // On the ground it says nothing
        let x = 10;
        parts.forEach(([name, v, color], i) => {
          const wide = sum > 0 ? Math.max(0, v) / sum * (w - 20) : 0, at = [10, 82, 157, 212][i];
          g.fillStyle = color; g.fillRect(x, h - 25, Math.max(0, wide - 1), 8); x += wide;
          dot(g, at + 3, h - 8, 3, color); text(g, `${name}${sum > 0 ? ` ${fix(100 * Math.max(0, v) / sum, 0)}%` : ''}`, at + 9, h - 8, c.ink2, { size: 10.5 });
        });
      },
    },
    {
      id: 'span', name: 'Along the span', short: 'Span', h: [66, 100],
      teaches: 'Seen from behind. Blue: the angle of attack along the wing. Red: the angle at which each part stalls. In a turn the inner wing flies slower. The side that reaches the red line first will drop.',
      now: t => `${fix(t.alpha, 1)}°`,
      draw(g, c, w, h, t) {
        const box = { x: 30, y: 2, w: w - 40, h: h - 18 }, s = t.span;
        const { X, Y } = axes(g, c, box, [-1, 1], [-4, 16], [0, 4], '°');
        text(g, 'left tip', box.x, box.y + box.h + 8, c.ink2, { size: 10.5 }); text(g, 'right tip', box.x + box.w, box.y + box.h + 8, c.ink2, { size: 10.5, align: 'right' }); text(g, 'pod', X(0), box.y + box.h + 8, c.ink2, { size: 10.5, align: 'center' });
        if (!s) return;
        inside(g, box.x, box.y, box.w, box.h, () => {
          stroke(g, s.map(q => [X(q.y), Y(q.stall)]), c.bad, 1.4, [4, 3]);
          stroke(g, s.map(q => [X(q.y), Y(q.alpha)]), c.a, 2);
          for (const q of s) if (q.alpha > q.stall) dot(g, X(q.y), Y(clamp(q.alpha, -4, 16)), 2.6, c.bad);
        });
        const near = s.reduce((a, q) => (q.stall - q.alpha < a.stall - a.alpha ? q : a));
        text(g, `${near.alpha > near.stall ? `Stalled by ${fix(near.alpha - near.stall, 0)}°` : `${fix(near.stall - near.alpha, 1)}° below the stall`} ${Math.abs(near.y) < 0.15 ? 'at the middle' : `on the ${near.y < 0 ? 'left' : 'right'}, ${fix(100 * Math.abs(near.y), 0)}% out`}`, box.x + 3, 8, near.alpha > near.stall ? c.bad : c.ink, { size: 10.5, over: c.bg });
      },
    },
    {
      id: 'wing', name: 'Load on the wing', short: 'Load', h: [50, 78],
      teaches: 'The wing’s bend, to scale, seen from the front, and how much of the spar’s strength it uses, up to the red mark: below zero it is bent down. The possible load grows with the square of the speed: pull gently when you are fast.',
      now: t => `${fix(100 * t.bending_share, 0)}%`,
      draw(g, c, w, h, t) {
        const mid = w / 2, y = h - 22, half = mid - 16, px = half / 0.745, rise = Math.tan((t.known.dihedral || 0) * DEG);
        const side = (sign, tip) => Array.from({ length: 13 }, (_, k) => { const s = k / 12; return [mid + sign * half * s, y - px * (rise * 0.745 * s + tip * s * s * (3 - s) / 2)]; });
        stroke(g, [...side(1, 0).slice(0).reverse(), ...side(-1, 0)], c.rule, 1.4);
        stroke(g, [...side(1, t.tip_left).reverse(), ...side(-1, t.tip_right)], c.ink, 2.6); // From ahead, its left is at the right
        dot(g, mid, y + 2, 3.5, c.ink);
        text(g, `${fix(t.load_factor, 2)} g, tips ${signed(500 * (t.tip_left + t.tip_right), 0)} mm`, mid, 7, c.ink2, { size: 10.5, align: 'center' });
        const load = Math.abs(t.bending_share), share = clamp(load, 0, 1.2) / 1.2, limit = 10 + (w - 20) / 1.2;
        g.fillStyle = c.rule; g.fillRect(10, h - 12, w - 20, 7); g.fillStyle = load > 0.8 ? c.bad : c.a; g.fillRect(10, h - 12, (w - 20) * share, 7);
        stroke(g, [[limit, h - 15], [limit, h - 2]], c.bad, 1.6);
      },
    },
    {
      id: 'motor', name: 'Motor and battery', short: 'Battery', h: [60, 60],
      teaches: 'What the motor draws from the battery, and how much is left. The voltage sags under load. A full battery climbs faster than the Performance tab says, which counts with its mean voltage. Keep the last tenth for the landing.',
      now: t => `${fix(100 * t.charge_left, 0)}%`,
      draw(g, c, w, h, t) {
        g.fillStyle = c.rule; g.fillRect(10, 2, w - 20, 7); g.fillStyle = t.charge_left < 0.15 ? c.bad : c.good; g.fillRect(10, 2, (w - 20) * clamp(t.charge_left, 0, 1), 7);
        [['Throttle', `${fix(100 * t.throttle, 0)}%`], ['Speed', `${fix(t.rpm, 0)} rpm`], ['Thrust', `${fix(1000 * t.thrust / 9.80665, 0)} g`], ['Voltage', `${fix(t.voltage, 2)} V`], ['Current', `${fix(t.current, 2)} A`], ['Power', `${fix(t.power, 1)} W`]].forEach(([n, v], k) => {
          const x = 10 + (k % 3) * 88, y = 16 + Math.floor(k / 3) * 24;
          text(g, n, x, y, c.ink2, { size: 10.5 }); text(g, v, x, y + 11.5, c.ink, { size: 12.5, weight: 600 });
        });
      },
    },
    {
      id: 'map', name: 'Map', short: 'Map', each: true, h: [104, 210],
      teaches: 'The flight seen from above, north up, with the airplane in the middle: orange where it gained energy, blue where it lost energy, and wider where that went faster. To center a thermal, move the circle toward the wide orange part. “Air” draws the track in the air, as if there were no wind, so that a circle stays a circle: thermals drift with the wind too. “Ground” draws it over the ground. “Auto” zooms to the last 20 seconds of the flight. The wheel, − and + set a zoom of your own.',
      now: t => `${fix(t.distance, 0)} m away`,
      draw(g, c, w, h, t, S) {
        const px = Math.min(w, h) / 2 / S.mapped(t), X = x => w / 2 + (x - t.x) * px, Y = y => h / 2 - (y - t.y) * px, step = round(w / px, 5);
        for (const v of steps(t.x - w / 2 / px, t.x + w / 2 / px, step)) stroke(g, [[X(v), 0], [X(v), h]], c.rule, 0.6);
        for (const v of steps(t.y - h / 2 / px, t.y + h / 2 / px, step)) stroke(g, [[0, Y(v)], [w, Y(v)]], c.rule, 0.6);
        g.save(); g.lineCap = g.lineJoin = 'round';
        g.transform(px, 0, 0, -px, w / 2 + (S.prefs.ground ? -t.x : t.blown_x - t.x) * px, h / 2 - (S.prefs.ground ? -t.y : t.blown_y - t.y) * px);
        track(S).paths.forEach((path, i) => {
          if (!path) return;
          const k = i >> 1, age = Math.floor(k / WIDTHS);
          g.globalAlpha = 0.25 + 0.75 * ((age + 1) / AGES) ** 2; g.strokeStyle = i % 2 ? c.b : c.a; g.lineWidth = (1.4 + 4 * (k % WIDTHS) / WIDTHS) / px;
          g.stroke(path);
        });
        back(g);
        // A place: itself, or where it lies and how far, if it is off the map
        const place = (x, y, name, color, shape) => {
          const dx = X(x) - w / 2, dy = Y(y) - h / 2, out = Math.max(Math.abs(dx) / (w / 2 - 7), Math.abs(dy) / (h / 2 - (dy > 0 ? 20 : 7)));
          if (out <= 1) return shape(X(x), Y(y));
          const [u, v] = [w / 2 + dx / out, h / 2 + dy / out], a = Math.atan2(dy, dx), left = dx < 0;
          arrow(g, [u - 9 * Math.cos(a), v - 9 * Math.sin(a)], [u + 4 * Math.cos(a), v + 4 * Math.sin(a)], color);
          text(g, `${name} ${fix(Math.hypot(x - t.x, y - t.y), 0)} m`, clamp(u + (left ? 14 : -14), 10, w - 10), clamp(v + (Math.abs(dy) * w > Math.abs(dx) * h ? -15 * Math.sign(dy) : 0), 30, h - 30), color, { size: 10.5, align: left ? 'left' : 'right' });
        };
        place(0, 0, 'launch', c.ink, (x, y) => { stroke(g, [[x - 6, y], [x + 6, y]], c.ink, 1.5); stroke(g, [[x, y - 6], [x, y + 6]], c.ink, 1.5); });
        if (S.target) place(S.target.x, S.target.y, 'ring', c.good, (x, y) => { g.beginPath(); g.arc(x, y, Math.max(3, S.target.r * px), 0, 7); g.strokeStyle = c.good; g.lineWidth = 1.6; g.stroke(); });
        g.save(); g.translate(w / 2, h / 2); g.rotate(t.heading * DEG); g.beginPath(); g.moveTo(0, -8); g.lineTo(5, 6); g.lineTo(0, 3); g.lineTo(-5, 6); g.closePath(); g.fillStyle = c.ink; g.fill(); g.strokeStyle = c.bg; g.lineWidth = 1; g.stroke(); back(g);
        text(g, 'N', w - 12, 10, c.ink, { weight: 700, align: 'center' });
        stroke(g, [[10, h - 8], [10 + step * px, h - 8]], c.ink, 2); text(g, `${fix(step, places(step))} m`, 15 + step * px, h - 8, c.ink2, { size: 10.5 });
      },
    },
  ];

  return { Pfd, PANES, PANE_WIDTH: W, Canvas, colors, fix, signed, clamp, draw: { text, stroke, dot, inside } };
})());
