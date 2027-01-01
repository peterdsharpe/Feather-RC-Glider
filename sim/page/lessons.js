// The lessons, in a flight school's order. A lesson sets the day and the start, says each moment what to do (`hint`), knows when it is
// over (`over`), and judges by numbers (`judge`: rows of [what, yours, asked, good]). `s` is the flight: s.log, ten moments a second;
// s.known, the airplane's own curve at this density; s.m, the lesson's own notes, new with each try. `help`: the only help with the sticks that it can be
// flown with, and `why`. `least`: trimmed for least sink, and not for wind and the motor. `again`: what changes once it has been passed. flight.js runs them.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).LESSONS = (function () {
  const { fix, clamp } = window.FeatherParts;
  const mean = (q, k) => (q.length ? q.reduce((s, p) => s + p[k], 0) / q.length : NaN);
  const down = t => t.phase >= 2;
  const most = (q, k) => q.reduce((s, p) => Math.max(s, Math.abs(p[k])), 0);
  const CALM = { hour: 6.5, wind_speed: 0, turbulence: 0, thermals: 0 };
  const m1 = v => `${fix(v, 1)} m`, ms = v => `${fix(v, 2)} m/s`, s0 = v => `${fix(v, 0)} s`, deg = v => `${fix(v, 0)}°`;
  // The hint for a speed that should be held
  const speed = (t, want, within) => (t.airspeed < want - within ? 'Too slow: stick a little forward (↑).' : t.airspeed > want + within ? 'Too fast: stick a little back (↓).' : null);
  // How long all of it was right, without a break: for lessons that ask to hold something
  const held = (s, t, good) => { s.m.held = good ? (s.m.held || 0) + (t.time - (s.m.last ?? t.time)) : 0; s.m.last = t.time; s.m.best = Math.max(s.m.best || 0, s.m.held); return s.m.held; };

  return [
    {
      id: 'glide', name: 'First glide', aim: 'Launch Feather level, and let it glide straight ahead until it lands.',
      watch: 'The airspeed. A good launch is just as fast as the airplane glides.', weather: CALM, start: { height: 1.8, pitch: -3 }, least: true, view: 'pilot', last: 40,
      hint: (t, s) => (t.time < 1.5 ? 'Hands off: let it find its speed.' : Math.abs(t.bank) > 12 ? `It leans ${t.bank > 0 ? 'right: a touch of left (←)' : 'left: a touch of right (→)'}.` : speed(t, s.known.least.V, 0.35) || 'Good. Small corrections, then let go again.'),
      over: t => down(t),
      judge: (s, t) => {
        const far = Math.hypot(t.x, t.y), air = s.log.filter(p => p.phase === 1), lean = most(air.slice(5), 'bank');
        return [['Glided', m1(far), 'at least 14 m', far >= 14], ['Steepest bank', deg(lean), 'under 20°', lean < 20], ['In the air', s0(t.time), '', true]];
      },
    },
    {
      id: 'speed', name: 'Speed and least sink', aim: 'Hold the speed of least sink for 20 seconds.',
      watch: 'The S on the airspeed scale, and the orange dot on “Sink over airspeed”. The stick sets the speed: back is slower. After each change, wait for the speed to settle.', weather: CALM, start: { height: 45 }, least: true, view: 'chase', last: 150, open: ['sink'],
      hint: (t, s) => speed(t, s.known.least.V, 0.18) || `Good. Hold it: ${fix(20 - (s.m.held || 0), 0)} s more.`,
      step: (t, s) => clamp(held(s, t, Math.abs(t.airspeed - s.known.least.V) < 0.2) / 20, 0, 1),
      over: (t, s) => s.m.held >= 20 || down(t),
      judge: s => { const p = s.log.slice(-200), sink = mean(p, 'own_sink'), best = s.known.least.sink; return [['Held for', s0(s.m.best || 0), '20 s', s.m.best >= 20], ['Mean sink in it', ms(sink), `under ${ms(1.25 * best)}`, sink < 1.25 * best]]; },
    },
    {
      id: 'wind', name: 'Best glide into the wind', aim: 'Use 20 m of height to glide as far as you can into the wind.',
      watch: 'The dashed line on “Sink over airspeed”. In a headwind it touches the curve at a higher speed: fly at that speed.', weather: { hour: 7.5, wind_speed: 1.4, turbulence: 0.3, thermals: 0 }, start: { height: 32 }, view: 'chase', last: 200, open: ['sink'],
      hint: (t, s) => {
        const into = Math.abs(((t.heading * Math.PI / 180 - Math.atan2(-t.wind_x, -t.wind_y) + 9 * Math.PI) % (2 * Math.PI)) - Math.PI) * 180 / Math.PI;
        return into > 25 ? 'Turn into the wind: the small arrow at the horizon should point down.' : (s.known.go && speed(t, s.known.go.V, 0.3)) || `Good. ${fix(20 - (s.log[0].above_launch - t.above_launch), 0)} m of height left.`;
      },
      step: (t, s) => clamp((s.log[0].above_launch - t.above_launch) / 20, 0, 1),
      over: (t, s) => s.log[0].above_launch - t.above_launch >= 20 || down(t),
      judge: (s, t) => {
        const a = s.log[0], wind = Math.max(0.05, mean(s.log, 'wind')), lost = Math.max(1, a.above_launch - t.above_launch), along = ((t.x - a.x) * -t.wind_x + (t.y - a.y) * -t.wind_y) / Math.max(0.05, Math.hypot(t.wind_x, t.wind_y));
        const could = Math.max(...s.known.curve.map(p => (p.V - wind) / p.sink));
        return [['Distance upwind', m1(along), '', true], ['Distance per meter of height', m1(along / lost), `at least ${m1(0.75 * could)}`, along / lost >= 0.75 * could], ['Best possible', m1(could), '', true]];
      },
    },
    {
      id: 'turns', name: 'Steady turns', aim: 'Circle twice at a steady bank of 20 to 30°, without losing more height than you must.',
      watch: 'The bank angle, and the airspeed: a turn needs a little more of it than straight flight.', weather: CALM, start: { height: 50 }, least: true, view: 'chase', last: 150, open: ['sink'],
      hint: (t, s) => { const b = Math.abs(t.bank); return b < 17 ? 'More bank: stick into the turn (→ or ←).' : b > 33 ? 'Less bank: stick out of the turn for a moment.' : speed(t, s.known.turn.least, 0.45) || `Steady: keep the stick there. ${fix(Math.max(0, 720 - Math.abs(s.m.turned || 0)) / 360, 1)} circles to go.`; },
      step: (t, s) => { const h = t.heading; if (s.m.was != null) { const d = ((h - s.m.was + 540) % 360) - 180; s.m.turned = Math.abs(t.bank) > 10 ? (s.m.turned || 0) + d : 0; } s.m.was = h; return clamp(Math.abs(s.m.turned || 0) / 720, 0, 1); },
      over: (t, s) => Math.abs(s.m.turned || 0) >= 720 || down(t),
      judge: (s, t) => {
        const p = s.log.filter(q => Math.abs(q.bank) > 10), b = mean(p.map(q => ({ b: Math.abs(q.bank) })), 'b'), off = Math.sqrt(mean(p.map(q => ({ d: (Math.abs(q.bank) - b) ** 2 })), 'd'));
        const sink = p.length > 1 ? (p[0].energy - t.energy) / (t.time - p[0].time) : NaN, best = s.known.least.sink * Math.cos(b * Math.PI / 180) ** -1.5;
        return [['Circles', fix(Math.abs(s.m.turned || 0) / 360, 1), '2', Math.abs(s.m.turned || 0) >= 715], ['Mean bank', `${deg(b)} ± ${deg(off)}`, '17 to 33°, within ± 6°', b > 17 && b < 33 && off < 6], ['Mean sink', ms(sink), `under ${ms(1.5 * best)}`, sink < 1.5 * best]];
      },
    },
    {
      id: 'stall', name: 'Stall and recovery', aim: 'Stall the wing three times, and recover each time with little height lost.', help: 1, why: '“Assisted” prevents stalls, so this lesson uses “Damped”.',
      watch: 'The red part of the airspeed scale, and “Along the span”: where the blue line passes the red one, the wing is stalled.', weather: CALM, start: { height: 70 }, least: true, view: 'chase', last: 200, open: ['span'],
      hint: (t, s) => (s.m.in ? 'Stalled: stick forward (↑), level the wings, and let it gather speed.' : t.airspeed > 1.25 * s.known.stall ? `Pull the stick back slowly (↓), and keep pulling. ${s.m.falls ? `${s.m.falls.length} of 3 done.` : ''}` : 'Nearly there. Keep pulling (↓).'),
      step: (t, s) => {
        const m = s.m; m.falls = m.falls || [];
        const gone = t.stalled_left + t.stalled_right > 1.1; // Of 2: a part of the flow is always off at so small a size
        if (!m.in && gone) m.in = { from: t.energy, time: t.time };
        else if (m.in && !gone && t.airspeed > 1.05 * s.known.stall && t.time - m.in.time > 0.5) { m.falls.push(m.in.from - t.energy); m.in = null; }
        return m.falls.length / 3;
      },
      over: (t, s) => (s.m.falls || []).length >= 3 || down(t),
      judge: s => { const q = s.m.falls || [], worst = Math.max(...q, 0); return [['Stalls recovered', String(q.length), '3', q.length >= 3], ['Most height lost in one', m1(worst), 'under 1.5 m', q.length > 0 && worst < 1.5]]; },
    },
    {
      id: 'climb', name: 'Climb and glide', aim: 'Climb to 40 m with the motor, close the throttle, and settle into a glide.',
      watch: 'The nose rises as the motor starts: ease it down (↑). With “Assisted” Feather climbs straight; otherwise it circles to the right, unless you hold the wings level (← →) and keep the stick a little forward. Level off before you close the throttle. Climb at 60%: only “Assisted” holds full power.', weather: CALM, start: { height: 1.8, pitch: 5 }, view: 'chase', last: 150, open: ['motor', 'energy'],
      hint: (t, s) => (s.m.top ? (speed(t, s.trimmed, 0.9) || 'Good: let go of the stick. It finds its glide by itself.') : t.above_launch > 40 ? 'High enough: level the nose, and close the throttle.' : t.throttle < 0.5 ? 'Open the throttle: hold Space.' : t.airspeed < 2.2 ? 'Too steep: stick forward (↑).' : t.airspeed > 5.2 ? 'Too flat: stick back (↓).' : `Climbing. ${fix(40 - t.above_launch, 0)} m to go.`),
      step: (t, s) => { if (!s.m.top && t.above_launch > 38 && t.throttle < 0.05) s.m.top = { time: t.time, used: t.charge_used }; if (s.m.top) held(s, t, Math.abs(t.airspeed - s.trimmed) < 0.45); return s.m.top ? 0.7 + 0.03 * (s.m.held || 0) : clamp(0.7 * t.above_launch / 40, 0, 0.7); },
      over: (t, s) => s.m.held >= 10 || down(t),
      judge: s => { const p = s.log.filter(q => q.throttle > 0.3), v = p.length > 1 ? (p[p.length - 1].z - p[0].z) / (p[p.length - 1].time - p[0].time) : NaN; return [['Reached 40 m', s.m.top ? `after ${s0(s.m.top.time)}` : 'no', 'yes', !!s.m.top], ['Mean climb', ms(v), 'at least 0.5 m/s', v >= 0.5], ['Charge used', s.m.top ? `${fix(s.m.top.used, 1)} mAh` : '–', '', true], ['Steady glide after', s0(s.m.held || 0), '10 s', s.m.held >= 10]]; },
    },
    {
      id: 'thermal', name: 'Finding a thermal', aim: 'Gain 20 m in rising air, without the motor. The green mark on the heading scale leads you to it.', lift: true, guide: true,
      watch: 'The hollow mark beside “Energy rate”: it shows whether the air itself rises. When it goes up, wait two seconds and circle. While the lift grows, bank less; when it fades, bank more. Key X draws the air’s motion.', weather: { hour: 10.5, wind_speed: 0.5, turbulence: 0.5, thermals: 1 }, start: { height: 100 }, view: 'chase', last: 800, open: ['energy', 'map'],
      hint: (t, s) => { const p = s.recent(4), was = mean(p.slice(0, 15), 'netto'), now = mean(p.slice(-12), 'netto'), turns = Math.abs(t.bank) > 12; return t.throttle > 0.05 ? 'Without the motor: close the throttle.' : s.thermal && !(now > 0.3) ? 'Steer to the green mark on the heading scale: the air rises there.' : now > 0.12 && !turns ? 'Rising air: circle here.' : turns && now > was + 0.12 ? 'The lift grows: a little less bank.' : turns && now < was - 0.12 ? 'The lift fades: more bank, back to where it was strong.' : turns && now > 0.1 ? 'Good: keep circling.' : turns && now < -0.1 ? 'Sinking air: fly straight, and look elsewhere.' : 'Fly straight, and watch for rising air: over dry, sunny ground, and downwind of it.'; },
      step: (t, s) => { s.m.low = Math.min(s.m.low ?? t.energy, t.energy); if (t.throttle > 0.05) s.m.low = t.energy; s.m.gain = Math.max(s.m.gain || 0, t.energy - s.m.low); return clamp(s.m.gain / 20, 0, 1); },
      over: (t, s) => s.m.gain >= 20 || down(t),
      judge: s => [['Height gained', m1(s.m.gain || 0), '20 m', s.m.gain >= 20], ['Best 10 s', ms(s.log.length > 100 ? Math.max(...s.log.slice(100).map((p, k) => (p.energy - s.log[k].energy) / 10)) : NaN), '', true]],
    },
    {
      id: 'land', name: 'Landing on the spot', aim: 'Land within 10 m of the middle of the ring, into the wind, without the motor.',
      again: { aim: 'You have landed within 10 m. Now within 5 m of the middle of the ring.', target: 5 },
      watch: 'The green mark on the heading scale: it points to the ring. Compare your height with the distance left: Feather glides far, so come in low. Level off at knee height.', weather: { hour: 9, wind_speed: 1, turbulence: 0.4, thermals: 0 }, start: { height: 10, downwind: 70 }, view: 'chase', last: 150, target: 10, open: ['map'],
      hint: (t, s) => {
        const x = s.target.x - t.x, y = s.target.y - t.y, far = Math.max(0.5, Math.hypot(x, y)), g = s.known.glide, headwind = -(t.wind_x * x + t.wind_y * y) / far;
        const off = Math.abs(((Math.atan2(x, y) * 180 / Math.PI - t.heading + 540) % 360 + 360) % 360 - 180), reach = Math.max(0, t.height - 0.4) * Math.max(0.3, g.V - headwind) / g.sink; // [m] As far as it glides over the ground
        if (t.height < 1.2) return 'Level off, wings level, and let it settle.';
        if (off > 90 && far > 0.5 * s.target.r) return t.height > 4 ? 'You are past it: turn back.' : 'You are past it, and low: land straight ahead.';
        return reach > 1.15 * far + 4 ? 'Too high: make an S-turn, or fly faster.' : reach < 0.95 * far ? `Low: straight to the ring at ${fix(s.known.go ? s.known.go.V : g.V, 1)} m/s.` : 'Good. Keep the green mark in the middle.';
      },
      over: t => down(t) && t.ground_speed < 0.15,
      judge: (s, t) => {
        const off = Math.hypot(t.x - s.target.x, t.y - s.target.y), hit = s.log.findIndex(p => p.phase >= 2), p = s.log[Math.max(0, hit - 1)], v = p ? Math.hypot(p.vx, p.vy) : NaN; // The last moment in the air
        return [['From the middle', m1(off), `under ${s.target.r} m`, off <= s.target.r], ['Ground speed at touchdown', ms(v), 'under 3 m/s', v < 3], ['Airplane', t.phase === 3 ? `broken: ${s.sim.damage().replace(/ [\d.]+(, .*)?$/, '')}` : 'whole', 'whole', t.phase !== 3]];
      },
    },
    {
      id: 'soar', name: 'Soaring', aim: 'Stay up for five minutes from 100 m, without the motor. The green mark on the heading scale leads you to rising air.', lift: true, guide: true, minutes: 5,
      again: { aim: 'You have stayed up for five minutes. Now ten, without the motor, and without the green mark after the first thermal.', guide: false, minutes: 10, last: 620 },
      watch: 'The hollow mark beside “Energy rate”. In rising air, circle at the speed of least sink. In sinking air, fly faster until you are out of it.', weather: { hour: 10.5, wind_speed: 0.5, turbulence: 0.5, thermals: 1 }, start: { height: 100 }, view: 'chase', last: 320, open: ['energy', 'map'],
      hint: (t, s) => (t.throttle > 0.05 ? 'Without the motor: close the throttle.' : t.netto > 0.15 ? 'Rising air: circle, and stay in it.' : s.thermal ? 'Steer to the green mark on the heading scale: the air rises there.' : t.netto < -0.2 ? 'Sinking air: fly a little faster, and out of it.' : `${fix(Math.max(0, s.lesson.minutes - t.time / 60), 1)} minutes to go. In still air your height would last ${fix(Math.max(0, t.height) / s.known.least.sink / 60, 1)}.`),
      step: (t, s) => clamp(t.time / 60 / s.lesson.minutes, 0, 1),
      over: (t, s) => t.time >= 60 * s.lesson.minutes || down(t),
      judge: (s, t) => { const run = s.log.some(p => p.throttle > 0.05), asked = s.lesson.minutes; return [['In the air', `${fix(t.time / 60, 1)} min`, `${asked} min`, t.time >= 60 * asked], ['Motor', run ? 'used' : 'not used', 'not used', !run], ['Mean sink', ms((s.log[0].energy - t.energy) / t.time), '', true]]; },
    },
  ];
})();
