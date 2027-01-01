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
      this.w = w; this.h = h;
      this.el = document.createElement('canvas');
      this.el.style.width = `${w}px`; this.el.style.height = `${h}px`;
      this.g = this.el.getContext('2d');
      this.sharpen();
    }
    sharpen() {
      const r = Math.max(1, devicePixelRatio) * (innerHeight > 1200 ? 1.25 : 1); // As page.css enlarges them
      if (this.ratio === r) return;
      this.ratio = r;
      [this.el.width, this.el.height] = [Math.round(this.w * r), Math.round(this.h * r)];
    }
    begin() { this.sharpen(); const { g, ratio: r } = this; g.setTransform(r, 0, 0, r, 0, 0); g.clearRect(0, 0, this.w, this.h); return g; }
  }
  function text(g, s, x, y, color, { size = 11, weight = 400, align = 'left', base = 'middle' } = {}) {
    g.font = `${weight} ${size}px ${FONT}`; g.fillStyle = color; g.textAlign = align; g.textBaseline = base;
    g.fillText(s, x, y);
  }
  function stroke(g, points, color, width = 1, dash = []) {
    g.beginPath(); points.forEach(([x, y], k) => (k ? g.lineTo(x, y) : g.moveTo(x, y)));
    g.strokeStyle = color; g.lineWidth = width; g.setLineDash(dash); g.lineJoin = 'round'; g.stroke(); g.setLineDash([]);
  }
  const dot = (g, x, y, r, color, ring) => { g.beginPath(); g.arc(x, y, r, 0, 7); g.fillStyle = color; g.fill(); if (ring) { g.strokeStyle = ring; g.lineWidth = 1.5; g.stroke(); } };
  const inside = (g, x, y, w, h, f) => { g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); f(); g.restore(); };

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
        g.restore();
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
        g.restore();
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
  // Axes in a box: { X, Y }, with ticks and the names of both
  function axes(g, c, box, xr, yr, xt, yt, xname, yname, { xd = 0, yd = 1 } = {}) {
    const X = v => box.x + (v - xr[0]) / (xr[1] - xr[0]) * box.w, Y = v => box.y + box.h - (v - yr[0]) / (yr[1] - yr[0]) * box.h;
    for (const v of xt) { stroke(g, [[X(v), box.y], [X(v), box.y + box.h]], c.rule, 0.7); text(g, fix(v, xd), X(v), box.y + box.h + 9, c.ink2, { size: 10.5, align: 'center' }); }
    for (const v of yt) { stroke(g, [[box.x, Y(v)], [box.x + box.w, Y(v)]], c.rule, 0.7); text(g, fix(v, yd), box.x - 5, Y(v), c.ink2, { size: 10.5, align: 'right' }); }
    text(g, xname, box.x + box.w, box.y + box.h + 22, c.ink2, { size: 10.5, align: 'right' });
    text(g, yname, 8, 8, c.ink2, { size: 10.5 });
    return { X, Y };
  }
  const steps = (a, b, step) => { const out = []; for (let v = Math.ceil(a / step - 1e-6) * step; v <= b + 1e-6; v += step) out.push(v); return out; };
  // The last seconds as a fading line of dots
  function trail(g, c, past, at) {
    const n = past.length;
    past.forEach((p, k) => { const [x, y] = at(p); g.globalAlpha = 0.08 + 0.5 * (k / n) ** 2; dot(g, x, y, 1.7, c.b); });
    g.globalAlpha = 1;
  }

  const PANES = [
    {
      id: 'energy', name: 'Energy', h: 132,
      teaches: 'Energy height is the height that the airplane would reach if it traded all its speed for height. Drag takes from it all the time. Only the motor and rising air add to it.',
      now: t => `${signed(t.vario, 2)} m/s`,
      draw(g, c, w, h, t, S) {
        text(g, 'Energy height above the launch', 10, 10, c.ink2, { size: 11 });
        text(g, `${fix(t.energy, 1)} m`, w - 10, 10, c.ink, { size: 13, weight: 650, align: 'right' });
        // The last minute
        const past = S.recent(60), e = past.map(p => p.energy), lo = Math.min(...e, t.energy), hi = Math.max(...e, t.energy), pad = Math.max(0.4, 0.1 * (hi - lo));
        const Y = v => 58 - (v - lo + pad) / (hi - lo + 2 * pad) * 38;
        if (past.length > 1) stroke(g, past.map(p => [10 + (w - 20) * (1 + (p.time - t.time) / 60), Y(p.energy)]), c.a, 1.8);
        text(g, 'last minute', 10, 63, c.ink3, { size: 10 });
        // Who gives and who takes
        const zero = 142, px = 70 / S.scale('energy', Math.max(Math.abs(t.drain), t.push, Math.abs(t.netto), 0.25)), rows = [['Drag', -t.drain, c.b], ['Motor', t.push, c.plum], ['Air', t.netto, c.a]];
        rows.forEach(([name, v, color], k) => {
          const y = 80 + 15 * k, x = clamp(v * px, -70, 70);
          text(g, name, 10, y, c.ink2);
          g.fillStyle = color; g.fillRect(Math.min(zero, zero + x), y - 5, Math.max(1, Math.abs(x)), 10);
          text(g, `${signed(v, 2)} m/s`, w - 10, y, c.ink, { align: 'right' });
        });
        stroke(g, [[zero, 73], [zero, 118]], c.ink2, 1);
        text(g, 'Energy rate', 10, 125, c.ink2); text(g, `${signed(t.vario, 2)} m/s`, w - 10, 125, c.ink, { align: 'right', weight: 650 });
      },
    },
    {
      id: 'sink', name: 'Sink over airspeed', h: 178,
      teaches: 'The curve shows how fast the airplane sinks at each speed, in still air. The dashed line starts at the wind’s speed and touches the curve at the best glide over the ground. The least sink here is about 0.22 m/s. At sea level it is 0.19: up here the thinner air adds some 9%, and in a calm morning the very smooth air adds 7%, as the flow over the wing stays laminar for longer and then separates.',
      now: t => `${fix(t.own_sink, 2)} m/s`,
      draw(g, c, w, h, t, S) {
        const k = t.known, box = { x: 34, y: 20, w: w - 44, h: h - 52 }, xr = [Math.min(0.85 * k.stall, 1.9), Math.max(4.6, 1.95 * k.stall)];
        const deep = S.scale('sink', clamp(1.15 * Math.max(0.55, t.own_sink), 0.6, 2.4), [0.6, 1.2, 2.4]);
        const { X, Y } = axes(g, c, box, xr, [-deep, 0], steps(...xr, 1), steps(-deep, 0, deep / 3), 'Airspeed [m/s]', 'Sink through the air [m/s]', { yd: 1 });
        inside(g, box.x, box.y - 6, box.w + 6, box.h + 6, () => {
          stroke(g, k.curve.map(p => [X(p.V), Y(-p.sink)]), c.a, 2);
          if (k.banked && !k.banked.curve) text(g, `${k.banked.bank}° of bank: too steep to hold`, box.x + 4, box.y + box.h - 30, c.bad, { size: 10.5 });
          if (k.banked && k.banked.curve) { stroke(g, k.banked.curve.map(p => [X(p.V), Y(-p.sink)]), c.plum, 1.6, [4, 3]); const e = k.banked.curve[Math.floor(0.72 * k.banked.curve.length)]; if (e) text(g, `${k.banked.bank}° bank`, X(e.V), Y(-e.sink) + 12, c.plum, { size: 10.5, align: 'right' }); }
          const best = k.go; // With the wind along the path and the air's own rise
          if (best && best.V < xr[1]) {
            stroke(g, [[X(best.wind), Y(0)], [X(best.V), Y(-best.sink)], [X(2 * best.V - best.wind), Y(-2 * best.sink)]], c.ink2, 1, [5, 4]);
            dot(g, X(best.V), Y(-best.sink), 3.2, c.ink2);
          }
          dot(g, X(k.least.V), Y(-k.least.sink), 3.2, c.good);
          trail(g, c, S.recent(12), p => [X(p.airspeed), Y(-p.own_sink)]);
        });
        dot(g, clamp(X(t.airspeed), box.x, box.x + box.w), clamp(Y(-t.own_sink), box.y - 4, box.y + box.h), 5, c.b, c.bg);
        text(g, `Least sink ${fix(k.least.sink, 2)} m/s, at ${fix(k.least.V, 1)} m/s`, box.x + 4, box.y + box.h - 18, c.good, { size: 10.5 });
        if (k.go) text(g, `Best glide ${fix(k.go.V, 1)} m/s${Math.abs(k.go.wind) > 0.2 ? `, in a ${fix(Math.abs(k.go.wind), 1)} m/s ${k.go.wind > 0 ? 'headwind' : 'tailwind'}` : ''}`, box.x + 4, box.y + box.h - 6, c.ink2, { size: 10.5 });
      },
    },
    {
      id: 'lift', name: 'Lift over drag', h: 206,
      teaches: 'Lift divided by drag is the glide ratio: the dashed line marks the best one. In slow flight most of the drag comes from making lift (induced), in fast flight from the wing’s section (profile).',
      now: t => `L/D ${fix(clamp(t.lift_to_drag, -99, 99), 1)}`,
      draw(g, c, w, h, t, S) {
        const k = t.known, box = { x: 34, y: 20, w: w - 44, h: 112 }, wide = S.scale('lift', clamp(1.2 * t.cd, 0.12, 0.48), [0.12, 0.24, 0.48]);
        const { X, Y } = axes(g, c, box, [0, wide], [-0.2, 1.4], steps(0, wide, wide / 4), [0, 0.5, 1], 'Drag coefficient', 'Lift coefficient', { xd: 2 });
        inside(g, box.x, box.y, box.w, box.h, () => {
          const p = k.curve.filter(q => q.CD);
          if (p.length) {
            stroke(g, p.map(q => [X(q.CD), Y(q.CL)]), c.a, 2);
            const best = p.reduce((a, q) => (q.CL / q.CD > a.CL / a.CD ? q : a));
            stroke(g, [[X(0), Y(0)], [X(1.4 * best.CD / best.CL), Y(1.4)]], c.ink2, 1, [5, 4]);
          }
          trail(g, c, S.recent(12), q => [X(q.cd), Y(q.cl)]);
        });
        dot(g, clamp(X(t.cd), box.x, box.x + box.w), clamp(Y(t.cl), box.y, box.y + box.h), 5, c.b, c.bg);
        if (k.best) text(g, `best ${fix(k.best, 1)}`, box.x + box.w - 4, box.y + box.h - 8, c.ink2, { size: 10.5, align: 'right' });
        // What the drag is made of
        const parts = [['Profile', t.cd_wing_profile, c.a], ['Induced', t.cd_induced, c.plum], ['Tail', t.cd_tail, c.good], ['Body', t.cd_body, c.context]], sum = t.phase === 1 ? parts.reduce((s, q) => s + Math.max(0, q[1]), 0) : 0; // On the ground it says nothing
        let x = 10;
        parts.forEach(([name, v, color], i) => {
          const wide = sum > 0 ? Math.max(0, v) / sum * (w - 20) : 0;
          g.fillStyle = color; g.fillRect(x, 168, Math.max(0, wide - 1), 9); x += wide;
          dot(g, 14 + i * 64, 191, 3.4, color); text(g, name, 21 + i * 64, 191, c.ink2, { size: 10.5 });
          text(g, sum > 0 ? `${fix(100 * Math.max(0, v) / sum, 0)}%` : '', 21 + i * 64, 202, c.ink, { size: 10.5 });
        });
      },
    },
    {
      id: 'span', name: 'Along the span', h: 118,
      teaches: 'Blue: the angle of attack along the wing. Red: the angle at which each part stalls. In a turn the inner wing flies slower. The side that reaches the red line first will drop.',
      now: t => `${fix(t.alpha, 1)}°`,
      draw(g, c, w, h, t) {
        const box = { x: 30, y: 20, w: w - 40, h: h - 40 }, s = t.span;
        const { X, Y } = axes(g, c, box, [-1, 1], [-4, 16], [], [0, 5, 10, 15], '', 'Angle of attack [°], left wing to right', { yd: 0 });
        text(g, 'left tip', box.x, box.y + box.h + 10, c.ink2, { size: 10.5 }); text(g, 'right tip', box.x + box.w, box.y + box.h + 10, c.ink2, { size: 10.5, align: 'right' }); text(g, 'pod', X(0), box.y + box.h + 10, c.ink2, { size: 10.5, align: 'center' });
        if (!s) return;
        inside(g, box.x, box.y, box.w, box.h, () => {
          stroke(g, s.map(q => [X(q.y), Y(q.stall)]), c.bad, 1.4, [4, 3]);
          stroke(g, s.map(q => [X(q.y), Y(q.alpha)]), c.a, 2);
          for (const q of s) if (q.alpha > q.stall) dot(g, X(q.y), Y(clamp(q.alpha, -4, 16)), 2.6, c.bad);
        });
        const near = s.reduce((a, q) => (q.stall - q.alpha < a.stall - a.alpha ? q : a));
        text(g, `${near.alpha > near.stall ? `Stalled by ${fix(near.alpha - near.stall, 0)}°` : `${fix(near.stall - near.alpha, 1)}° below the stall`} ${Math.abs(near.y) < 0.15 ? 'at the middle' : `on the ${near.y < 0 ? 'left' : 'right'}, ${fix(100 * Math.abs(near.y), 0)}% out`}`, box.x + 3, box.y + box.h - 6, near.alpha > near.stall ? c.bad : c.ink, { size: 10.5 });
      },
    },
    {
      id: 'wing', name: 'Load on the wing', h: 98,
      teaches: 'The wing’s bend, to scale, seen from the front, and how much of the spar’s strength it uses. The possible load grows with the square of the speed: pull gently when you are fast.',
      now: t => `${fix(100 * t.bending_share, 0)}%`,
      draw(g, c, w, h, t) {
        const mid = w / 2, y = 52, half = mid - 16, px = half / 0.745, rise = Math.tan((t.known.dihedral || 0) * DEG);
        const side = (sign, tip) => Array.from({ length: 13 }, (_, k) => { const s = k / 12; return [mid + sign * half * s, y - px * (rise * 0.745 * s + tip * s * s * (3 - s) / 2)]; });
        stroke(g, [...side(1, 0).slice(0).reverse(), ...side(-1, 0)], c.rule, 1.4);
        stroke(g, [...side(1, t.tip_left).reverse(), ...side(-1, t.tip_right)], c.ink, 2.6); // From ahead, its left is at the right
        dot(g, mid, y + 2, 3.5, c.ink);
        text(g, `Tips ${signed(500 * (t.tip_left + t.tip_right), 0)} mm`, 10, 9, c.ink2); text(g, `${fix(t.load_factor, 2)} g`, w - 10, 9, c.ink, { align: 'right', weight: 600 });
        const share = clamp(t.bending_share, 0, 1.2) / 1.2;
        g.fillStyle = c.rule; g.fillRect(10, 74, w - 20, 7); g.fillStyle = t.bending_share > 0.8 ? c.bad : c.a; g.fillRect(10, 74, (w - 20) * share, 7);
        stroke(g, [[10 + (w - 20) / 1.2, 71], [10 + (w - 20) / 1.2, 84]], c.bad, 1.6); text(g, 'limit', 6 + (w - 20) / 1.2, 90, c.ink2, { size: 10, align: 'right' });
      },
    },
    {
      id: 'motor', name: 'Motor and battery', h: 78,
      teaches: 'What the motor draws from the battery, and how much is left. The voltage sags under load. A full battery climbs faster than the Performance tab says, which counts with its mean voltage. Keep the last tenth for the landing.',
      now: t => `${fix(100 * t.charge_left, 0)}%`,
      draw(g, c, w, h, t) {
        g.fillStyle = c.rule; g.fillRect(10, 6, w - 20, 8); g.fillStyle = t.charge_left < 0.15 ? c.bad : c.good; g.fillRect(10, 6, (w - 20) * clamp(t.charge_left, 0, 1), 8);
        [['Throttle', `${fix(100 * t.throttle, 0)}%`], ['Speed', `${fix(t.rpm, 0)} rpm`], ['Thrust', `${fix(1000 * t.thrust / 9.80665, 0)} g`], ['Voltage', `${fix(t.voltage, 2)} V`], ['Current', `${fix(t.current, 2)} A`], ['Power', `${fix(t.power, 1)} W`]].forEach(([n, v], k) => {
          const x = 10 + (k % 3) * 88, y = 28 + Math.floor(k / 3) * 28;
          text(g, n, x, y, c.ink2, { size: 10.5 }); text(g, v, x, y + 13, c.ink, { size: 12.5, weight: 600 });
        });
      },
    },
    {
      id: 'map', name: 'Map', h: 190,
      teaches: 'The flight seen from above, north up: orange where the airplane gained energy, blue where it lost energy. The cross marks the launch point.',
      now: t => `${fix(t.distance, 0)} m away`,
      draw(g, c, w, h, t, S) {
        const past = S.recent(180), all = [{ x: 0, y: 0 }, ...past, t, ...(S.target ? [S.target] : [])], size = S.scale('map', 1.2 * Math.max(15, ...all.map(p => Math.max(Math.abs(p.x), Math.abs(p.y) * w / h))), [20, 40, 80, 160, 320, 640, 1280]), px = w / 2 / size, X = x => w / 2 + x * px, Y = y => h / 2 - y * px;
        for (const r of steps(-size, size, size / 2)) { stroke(g, [[X(r), 0], [X(r), h]], c.rule, 0.6); stroke(g, [[0, Y(r)], [w, Y(r)]], c.rule, 0.6); }
        stroke(g, [[X(0) - 6, Y(0)], [X(0) + 6, Y(0)]], c.ink, 1.5); stroke(g, [[X(0), Y(0) - 6], [X(0), Y(0) + 6]], c.ink, 1.5);
        if (S.target) { g.beginPath(); g.arc(X(S.target.x), Y(S.target.y), Math.max(3, S.target.r * px), 0, 7); g.strokeStyle = c.good; g.lineWidth = 1.6; g.stroke(); }
        for (let k = 1; k < past.length; k++) stroke(g, [[X(past[k - 1].x), Y(past[k - 1].y)], [X(past[k].x), Y(past[k].y)]], past[k].vario > 0 ? c.b : c.a, 1.8);
        g.save(); g.translate(X(t.x), Y(t.y)); g.rotate(t.heading * DEG); g.beginPath(); g.moveTo(0, -8); g.lineTo(5, 6); g.lineTo(0, 3); g.lineTo(-5, 6); g.closePath(); g.fillStyle = c.ink; g.fill(); g.restore();
        text(g, 'N', w - 12, 11, c.ink, { weight: 700, align: 'center' });
        stroke(g, [[10, h - 9], [10 + size / 2 * px, h - 9]], c.ink, 2); text(g, `${fix(size / 2, 0)} m`, 14 + size / 2 * px, h - 9, c.ink2, { size: 10.5 });
      },
    },
  ];

  return { Pfd, PANES, PANE_WIDTH: W, Canvas, colors, fix, signed, clamp, draw: { text, stroke, dot, axes, steps, inside } };
})());
