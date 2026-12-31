// The lessons, in a flight school's order. A lesson sets the day and the start, says each moment what to do (`hint`), knows when it is
// over (`over`), and judges by numbers (`judge`: rows of [what, yours, asked, good]). `s` is the flight: s.log, ten moments a second;
// s.known, the airplane's own curve at this density; s.m, the lesson's own notes, new with each try. flight.js runs them.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).LESSONS = (function () {
  const { fix, clamp } = window.FeatherParts;
  const mean = (q, k) => (q.length ? q.reduce((s, p) => s + p[k], 0) / q.length : NaN);
  const down = t => t.phase >= 2;
  const most = (q, k) => q.reduce((s, p) => Math.max(s, Math.abs(p[k])), 0);
  const CALM = { hour: 6.5, wind_speed: 0, turbulence: 0, thermals: 0 };
  const m1 = v => `${fix(v, 1)} m`, ms = v => `${fix(v, 2)} m/s`, s0 = v => `${fix(v, 0)} s`, deg = v => `${fix(v, 0)}°`;
  // The hint for a speed that should be held
  const speed = (t, want, within) => (t.airspeed < want - within ? 'Too slow: a little forward on the stick.' : t.airspeed > want + within ? 'Too fast: a little back on the stick.' : null);
  // How long all of it was right, without a break: for lessons that ask to hold something
  const held = (s, t, good) => { s.m.held = good ? (s.m.held || 0) + (t.time - (s.m.last ?? t.time)) : 0; s.m.last = t.time; s.m.best = Math.max(s.m.best || 0, s.m.held); return s.m.held; };

  return [
    {
      id: 'glide', name: 'First glide', aim: 'Throw Feather level, and let it glide straight ahead until it lands.',
      watch: 'The airspeed. A good throw is as fast as the airplane glides, no faster.', weather: CALM, start: { height: 1.8, pitch: -3 }, view: 'pilot', last: 40,
      hint: (t, s) => (t.time < 1.5 ? 'Hands off: let it settle.' : Math.abs(t.bank) > 12 ? `It leans ${t.bank > 0 ? 'right: a touch of left' : 'left: a touch of right'}.` : speed(t, s.known.least.V, 0.35) || 'Good. Small corrections, then let go again.'),
      over: t => down(t),
      judge: (s, t) => {
        const far = Math.hypot(t.x, t.y), air = s.log.filter(p => p.phase === 1), lean = most(air.slice(5), 'bank');
        return [['Glided', m1(far), 'at least 14 m', far >= 14], ['Most bank', deg(lean), 'under 20°', lean < 20], ['In the air', s0(t.time), '', true]];
      },
    },
    {
      id: 'speed', name: 'Speed and least sink', aim: 'Hold the speed of least sink for 20 seconds.',
      watch: 'The S on the airspeed scale, and the point on “Sink over airspeed”. The stick sets the speed: back is slower. Wait after each change.', weather: CALM, start: { height: 45 }, view: 'chase', last: 150, open: ['sink'],
      hint: (t, s) => speed(t, s.known.least.V, 0.18) || `Right. Hold it: ${fix(20 - (s.m.held || 0), 0)} s more.`,
      step: (t, s) => clamp(held(s, t, Math.abs(t.airspeed - s.known.least.V) < 0.2) / 20, 0, 1),
      over: (t, s) => s.m.held >= 20 || down(t),
      judge: s => { const p = s.log.slice(-200), sink = mean(p, 'own_sink'), best = s.known.least.sink; return [['Held for', s0(s.m.best || 0), '20 s', s.m.best >= 20], ['Mean sink in it', ms(sink), `under ${ms(1.25 * best)}`, sink < 1.25 * best]]; },
    },
    {
      id: 'wind', name: 'Best glide into the wind', aim: 'Glide as far as you can into the wind on 20 m of height.',
      watch: 'The dashed line on “Sink over airspeed”. Against the wind it touches the curve at a higher speed: fly that.', weather: { hour: 7.5, wind_speed: 1.4, turbulence: 0.3, thermals: 0 }, start: { height: 32 }, view: 'chase', last: 200, open: ['sink'],
      hint: (t, s) => {
        const into = Math.abs(((t.heading * Math.PI / 180 - Math.atan2(-t.wind_x, -t.wind_y) + 9 * Math.PI) % (2 * Math.PI)) - Math.PI) * 180 / Math.PI;
        return into > 25 ? 'Turn into the wind: the arrow by the horizon should point down.' : (s.known.go && speed(t, s.known.go.V, 0.3)) || `Good. ${fix(20 - (s.log[0].above_launch - t.above_launch), 0)} m of height left.`;
      },
      step: (t, s) => clamp((s.log[0].above_launch - t.above_launch) / 20, 0, 1),
      over: (t, s) => s.log[0].above_launch - t.above_launch >= 20 || down(t),
      judge: (s, t) => {
        const a = s.log[0], wind = Math.max(0.05, mean(s.log, 'wind')), lost = Math.max(1, a.above_launch - t.above_launch), along = ((t.x - a.x) * -t.wind_x + (t.y - a.y) * -t.wind_y) / Math.max(0.05, Math.hypot(t.wind_x, t.wind_y));
        const could = Math.max(...s.known.curve.map(p => (p.V - wind) / p.sink));
        return [['Over the ground, upwind', m1(along), '', true], ['For each meter of height', m1(along / lost), `at least ${m1(0.75 * could)}`, along / lost >= 0.75 * could], ['The airplane could', m1(could), '', true]];
      },
    },
    {
      id: 'turns', name: 'Steady turns', aim: 'Circle twice at a steady 20° of bank, and lose no more height than the turn costs.',
      watch: 'The bank. The turn needs a little back stick to hold the speed, and the same bank all round.', weather: CALM, start: { height: 50 }, view: 'chase', last: 150, open: ['sink'],
      hint: (t, s) => { const b = Math.abs(t.bank); return b < 14 ? 'More bank: rudder toward the turn.' : b > 28 ? 'Less bank: rudder against the turn for a moment.' : speed(t, s.known.least.V * Math.sqrt(t.turning), 0.4) || `Steady. ${fix(Math.max(0, 720 - Math.abs(s.m.turned || 0)) / 360, 1)} circles to go.`; },
      step: (t, s) => { const h = t.heading; if (s.m.was != null) { const d = ((h - s.m.was + 540) % 360) - 180; s.m.turned = Math.abs(t.bank) > 10 ? (s.m.turned || 0) + d : 0; } s.m.was = h; return clamp(Math.abs(s.m.turned || 0) / 720, 0, 1); },
      over: (t, s) => Math.abs(s.m.turned || 0) >= 720 || down(t),
      judge: (s, t) => {
        const p = s.log.filter(q => Math.abs(q.bank) > 10), b = mean(p.map(q => ({ b: Math.abs(q.bank) })), 'b'), off = Math.sqrt(mean(p.map(q => ({ d: (Math.abs(q.bank) - b) ** 2 })), 'd'));
        const sink = p.length > 1 ? (p[0].energy - t.energy) / (t.time - p[0].time) : NaN, best = s.known.least.sink * Math.cos(b * Math.PI / 180) ** -1.5;
        return [['Circles', fix(Math.abs(s.m.turned || 0) / 360, 1), '2', Math.abs(s.m.turned || 0) >= 715], ['Mean bank', `${deg(b)} ± ${deg(off)}`, '15 to 28°, within ± 6°', b > 15 && b < 28 && off < 6], ['Mean sink', ms(sink), `under ${ms(1.5 * best)}`, sink < 1.5 * best]];
      },
    },
    {
      id: 'stall', name: 'Stall and recovery', aim: 'Stall the wing three times, and recover each time with little height lost.',
      watch: 'The red on the airspeed scale, and “Along the span”: where the line passes the dashed one, the flow has left the wing.', weather: CALM, start: { height: 70 }, view: 'chase', last: 200, open: ['span'],
      hint: (t, s) => (s.m.in ? 'Stalled: ease the stick forward, wings level by rudder, and let it gather speed.' : t.airspeed > 1.25 * s.known.stall ? `Pull back slowly, and keep pulling. ${s.m.falls ? `${s.m.falls.length} of 3 done.` : ''}` : 'Nearly there: feel it go soft. Keep pulling.'),
      step: (t, s) => {
        const m = s.m; m.falls = m.falls || [];
        const gone = t.stalled_left + t.stalled_right > 1.1; // Of 2: a part of the flow is always off at so small a size
        if (!m.in && gone) m.in = { from: t.energy, time: t.time };
        else if (m.in && !gone && t.airspeed > 1.05 * s.known.stall && t.time - m.in.time > 0.5) { m.falls.push(m.in.from - t.energy); m.in = null; }
        return m.falls.length / 3;
      },
      over: (t, s) => (s.m.falls || []).length >= 3 || down(t),
      judge: s => { const q = s.m.falls || [], worst = Math.max(...q, 0); return [['Stalls recovered', String(q.length), '3', q.length >= 3], ['Most energy height lost in one', m1(worst), 'under 1.5 m', q.length > 0 && worst < 1.5]]; },
    },
    {
      id: 'climb', name: 'Climb and glide', aim: 'Climb to 50 m on the motor, close the throttle, and settle into a glide.',
      watch: 'The motor pulls the nose up. Hold it down to about 4 m/s in the climb, and level off before you close the throttle.', weather: CALM, start: { height: 1.8, pitch: 5 }, view: 'chase', last: 150, open: ['motor', 'energy'],
      hint: (t, s) => (s.m.top ? (speed(t, s.known.least.V, 0.35) || 'Good: hold this glide.') : t.above_launch > 50 ? 'High enough: nose level, throttle closed.' : t.throttle < 0.5 ? 'Open the throttle: hold Space, or E for a set power.' : t.airspeed < 2.8 ? 'Too steep: forward on the stick.' : t.airspeed > 5.4 ? 'Too flat: back on the stick.' : `Climbing. ${fix(50 - t.above_launch, 0)} m to go.`),
      step: (t, s) => { if (!s.m.top && t.above_launch > 48 && t.throttle < 0.05) s.m.top = { time: t.time, used: t.charge_used }; if (s.m.top) held(s, t, Math.abs(t.airspeed - s.known.least.V) < 0.45); return s.m.top ? 0.7 + 0.03 * (s.m.held || 0) : clamp(0.7 * t.above_launch / 50, 0, 0.7); },
      over: (t, s) => s.m.held >= 10 || down(t),
      judge: s => { const p = s.log.filter(q => q.throttle > 0.3), v = p.length > 1 ? (p[p.length - 1].z - p[0].z) / (p[p.length - 1].time - p[0].time) : NaN; return [['Reached 50 m', s.m.top ? `after ${s0(s.m.top.time)}` : 'no', 'yes', !!s.m.top], ['Mean climb', ms(v), 'at least 1 m/s', v >= 1], ['Charge used', s.m.top ? `${fix(s.m.top.used, 1)} mAh` : '–', '', true], ['Steady glide after', s0(s.m.held || 0), '10 s', s.m.held >= 10]]; },
    },
    {
      id: 'thermal', name: 'Finding a thermal', aim: 'Gain 20 m in rising air, without the motor. The green mark on the heading scale leads you to a thermal.', lift: true,
      watch: 'The variometer’s hollow mark: what the air does. When it goes up, wait two seconds and circle. Then widen the circle where it is weak, and tighten it where it is strong. “Show the air” (X) draws what you are looking for.', weather: { hour: 11.5, wind_speed: 0.6, turbulence: 0.6, thermals: 1 }, start: { height: 80 }, view: 'chase', last: 420, open: ['energy', 'map'],
      hint: (t, s) => { const p = s.recent(4), was = mean(p.slice(0, 15), 'netto'), now = mean(p.slice(-12), 'netto'), turns = Math.abs(t.bank) > 12; return t.throttle > 0.05 ? 'The motor does not count here: close the throttle.' : s.thermal && !(now > 0.3) ? 'Steer to the green mark on the heading scale: the air rises there.' : now > 0.12 && !turns ? 'It rises here: circle.' : turns && now > was + 0.12 ? 'Stronger: a little less bank, to move this way.' : turns && now < was - 0.12 ? 'Weaker: more bank, back to where it was strong.' : turns && now > 0.1 ? 'Good: keep circling.' : turns && now < -0.1 ? 'Sinking air: straight on, and look elsewhere.' : 'Fly straight and watch for the air to rise: over dry, sunny ground, and downwind of it.'; },
      step: (t, s) => { s.m.low = Math.min(s.m.low ?? t.energy, t.energy); if (t.throttle > 0.05) s.m.low = t.energy; s.m.gain = Math.max(s.m.gain || 0, t.energy - s.m.low); return clamp(s.m.gain / 20, 0, 1); },
      over: (t, s) => s.m.gain >= 20 || down(t),
      judge: s => [['Height gained', m1(s.m.gain || 0), '20 m', s.m.gain >= 20], ['Best 10 s', ms(Math.max(...s.log.map((p, k) => (k >= 100 ? (p.energy - s.log[k - 100].energy) / 10 : -9)))), '', true]],
    },
    {
      id: 'land', name: 'Landing on the spot', aim: 'Land inside the ring, into the wind, without the motor.',
      watch: 'The green mark on the heading scale: the ring is there. And your height against the distance left. Feather glides far: come in low, S-turn if you are high, and level off at knee height.', weather: { hour: 9, wind_speed: 1, turbulence: 0.4, thermals: 0 }, start: { height: 12, downwind: 70 }, view: 'chase', last: 150, target: 5, open: ['map'],
      hint: (t, s) => { const far = Math.hypot(t.x - s.target.x, t.y - s.target.y), can = Math.max(1, t.height - 0.5) * s.known.best * 0.75; return t.height < 1.2 ? 'Level off, wings level, and let it settle.' : can > 1.5 * far + 8 ? 'High: turn away for a moment, or make an S.' : can < 0.8 * far ? 'Low: straight for the ring, at the speed of the best glide.' : 'On the way. Keep the ring where it is in your view.'; },
      over: t => down(t) && t.ground_speed < 0.15,
      judge: (s, t) => { const off = Math.hypot(t.x - s.target.x, t.y - s.target.y), hit = s.log.find(p => p.phase === 2), v = hit ? Math.hypot(hit.vx, hit.vy) : NaN; return [['From the middle', m1(off), 'under 5 m', off <= 5], ['Speed at touchdown', ms(v), 'under 3 m/s', v < 3], ['Airplane', t.phase === 3 ? `broken: ${s.sim.damage().replace(/ [\d.]+(, .*)?$/, '')}` : 'whole', 'whole', t.phase !== 3]]; },
    },
    {
      id: 'soar', name: 'Ten minutes in the morning', aim: 'Stay up for ten minutes from 80 m, without the motor.',
      watch: 'Everything so far. Still air alone brings you down before ten minutes are over: every bit of rising air counts. Fly at least sink in lift, and faster through sink.', weather: { hour: 8.8, wind_speed: 0.4, turbulence: 0.5, thermals: 0.8 }, start: { height: 80 }, view: 'chase', last: 620, open: ['energy', 'map', 'sink'],
      hint: (t, s) => (t.throttle > 0.05 ? 'The motor does not count here: close the throttle.' : t.netto > 0.15 ? 'Rising air: circle and stay in it.' : t.netto < -0.2 ? 'Sinking air: a little faster, and out of it.' : `${fix((600 - t.time) / 60, 1)} minutes to go. You have height for about ${fix(Math.max(0, t.height) / s.known.least.sink / 60, 1)} in still air.`),
      step: t => clamp(t.time / 600, 0, 1),
      over: t => t.time >= 600 || down(t),
      judge: (s, t) => { const run = s.log.some(p => p.throttle > 0.05); return [['In the air', `${fix(t.time / 60, 1)} min`, '10 min', t.time >= 600], ['Motor', run ? 'used' : 'not used', 'not used', !run], ['Mean sink', ms((s.log[0].energy - t.energy) / t.time), '', true]]; },
    },
  ];
})();
