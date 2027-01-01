// The sheets over the world: how to throw, weather, controls and their setting up, options, lessons, the debrief. They extend the flight
// of flight.js.
'use strict';
(function () {
  const { Flight, SPEEDS, GYRO, HELP, UNITS, KEEP, sun, clock, most } = window.FeatherSimulator, { Controls, LESSONS, fix, signed, clamp } = window.FeatherParts, { keep } = Controls;
  const DEG = Math.PI / 180;
  // A slider with its name, value and what it does. `show`: the value as text
  const slider = (id, label, value, min, max, step, show, help) => `<label class="row"><span>${label}</span><input type="range" data-set="${id}" min="${min}" max="${max}" step="${step}" value="${value}"><output>${show(value)}</output>${help ? `<small>${help}</small>` : ''}</label>`;
  const tick = (id, label, on, help) => `<p><label><input type="checkbox" data-tick="${id}" ${on ? 'checked' : ''}> ${label}</label>${help ? `<br><small>${help}</small>` : ''}</p>`;
  const choices = (name, list, now) => `<span class="seg" role="group">${list.map(([v, text, title]) => `<button type="button" data-${name}="${v}" aria-pressed="${String(now) === String(v)}" ${title ? `title="${title}"` : ''}>${text}</button>`).join('')}</span>`;

  Object.assign(Flight.prototype, {
    sheet(name) {
      this.tip(null); // Not over the sheet
      const same = this.sheetName === name;
      this.shut();
      if (same) return;
      const el = this.sheetBox = document.createElement('div');
      el.className = `glass sheet ${name === 'debrief' ? 'wide' : ''}`;
      this.sheetName = name;
      this.stage.append(el);
      this.box.querySelectorAll('[data-sheet]').forEach(b => b.classList.toggle('on', b.dataset.sheet === name));
      if (!this.ready && name !== 'weather' && (!this.paused || /^Paused/.test(this.bigTold))) { this.pause(true); this.big(''); this.pausedFor = true; }
      const draw = () => { el.innerHTML = `<button type="button" class="close" data-do="close" title="Key Esc">Close</button>`; this[`${name}Sheet`](el, draw); };
      draw();
      el.scrollTop = 0;
    },
    shut() {
      if (this.sheetBox) { this.sheetBox.remove(); this.stage.focus({ preventScroll: true }); } // The keys are the flight's again, and not the button's
      this.setup = this.sheetBox = this.sheetName = null;
      this.box.querySelectorAll('[data-sheet].on').forEach(b => b.classList.remove('on'));
      if (this.pausedFor) { this.pausedFor = false; if (this.paused) this.pause(true); }
    },
    // A sheet's inputs: `f(id, value, output)` as they move
    listen(el, f) {
      el.querySelectorAll('[data-set]').forEach(q => { q.oninput = () => { const text = f(q.dataset.set, +q.value); if (text != null) q.parentNode.querySelector('output').textContent = text; }; });
      el.querySelectorAll('[data-tick]').forEach(q => { q.onchange = () => f(q.dataset.tick, q.checked); });
    },

    ///// How to throw

    launchSheet(el) {
      const s = { ...this.start, speed: this.start.speed || Math.round(10 * this.thrown.speed) / 10 }, W = 460, H = 190, hand = [90, 118], px = 62; // [px per m/s]
      el.insertAdjacentHTML('beforeend', `<h2>How to launch</h2><p>Drag from the hand: the longer the arrow, the faster the launch. A good one is level, and as fast as the airplane glides. Let go to launch. You face the wind, now ${fix(this.thrown.wind, 1)} m/s at your hand${this.thrown.gusts > 0.15 ? `, with gusts of ${fix(2 * this.thrown.gusts, 1)} m/s: launch a little faster` : ''}.</p>
        <svg class="throw" viewBox="0 0 ${W} ${H}"><path d="M0 172H${W}" stroke="var(--rule)" stroke-width="2"/><circle cx="66" cy="78" r="9" fill="var(--context)"/><path d="M66 88V134M66 134L56 170M66 134L76 170M66 98L${hand}" stroke="var(--context)" stroke-width="5" stroke-linecap="round" fill="none"/><g data-glider></g><text x="${W - 10}" y="22" text-anchor="end" data-throw></text></svg>
        ${slider('speed', 'Speed', s.speed, 1.2, 5, 0.1, v => `${fix(v, 1)} m/s`)}${slider('pitch', 'Angle', s.pitch, -20, 30, 1, v => `${signed(v, 0)}°`)}
        <h3>Or start in the air</h3><div class="choices">${choices('height', [[1.8, 'From the hand'], [20, '20 m'], [50, '50 m'], [100, '100 m'], [200, '200 m']], s.height)}</div>
        <div class="choices"><button type="button" data-do="throw"><b>${s.height > 3 ? 'Fly' : 'Launch'}</b></button></div>`);
      const svg = el.querySelector('svg'), show = () => {
        const a = s.pitch * DEG, l = s.speed * px, [x, y] = hand, tip = [x + l * Math.cos(a), y - l * Math.sin(a)];
        svg.querySelector('[data-glider]').innerHTML = `<path d="M${hand}L${tip}" stroke="var(--b)" stroke-width="3" stroke-dasharray="6 4"/><g transform="translate(${tip}) rotate(${-s.pitch})"><path d="M-6 -7L2 4L10 -4L4 -9Z" fill="var(--b)" transform="rotate(45)"/></g><g transform="translate(${x} ${y - 7}) rotate(${-s.pitch})"><path d="M16 0H-52" stroke="var(--ink)" stroke-width="2.4"/><path d="M10 -4H-9L-7 -7H8Z" fill="var(--a)"/><path d="M-52 0L-60 -11H-52L-44 0Z" fill="var(--a)"/></g>`;
        svg.querySelector('[data-throw]').textContent = `${fix(s.speed, 1)} m/s, ${signed(s.pitch, 0)}°`;
        for (const [k, v, t] of [['speed', s.speed, `${fix(s.speed, 1)} m/s`], ['pitch', s.pitch, `${signed(s.pitch, 0)}°`]]) { const q = el.querySelector(`[data-set=${k}]`); q.value = v; q.parentNode.querySelector('output').textContent = t; }
      };
      const again = () => { this.lesson = null; this.start = { ...s }; this.prepare(); };
      show();
      this.listen(el, (k, v) => { s[k] = v; show(); again(); });
      el.querySelectorAll('[data-height]').forEach(b => { b.onclick = () => { s.height = +b.dataset.height; again(); this.sheet('launch'); this.sheet('launch'); }; });
      let held = false;
      const at = e => { const r = svg.getBoundingClientRect(), x = (e.clientX - r.left) / r.width * W - hand[0], y = hand[1] - (e.clientY - r.top) / r.height * H; s.speed = Math.round(10 * clamp(Math.hypot(x, y) / px, 1.2, 5)) / 10; s.pitch = Math.round(clamp(Math.atan2(y, Math.max(1, x)) / DEG, -20, 30)); s.height = 1.8; show(); };
      svg.onpointerdown = e => { held = true; svg.setPointerCapture(e.pointerId); at(e); };
      svg.onpointermove = e => held && at(e);
      svg.onpointerup = () => { if (held) { held = false; again(); this.throwIt(); } };
    },

    ///// The weather

    weatherSheet(el, draw) {
      const w = this.weather, fields = JSON.parse(this.sim.weather_fields()), presets = JSON.parse(this.sim.weather_presets()), of = JSON.stringify;
      const said = presets.find(p => Object.entries(p[1]).every(([k, v]) => of(w[k]) === of(v)));
      const unit = f => ({ deg: '°', 'deg C': ' °C', '': '' })[f.unit] ?? ` ${f.unit}`, show = f => v => `${fix(v, f.step >= 1 ? 0 : f.step < 0.1 ? 2 : 1)}${unit(f)}`;
      const wide = 480, X = h => 14 + h / 24 * (wide - 28), Y = up => 96 - up * 1.2, points = Array.from({ length: 97 }, (_, k) => k / 4).map(h => [X(h), Y(sun(h, w.day).up)]);
      const now = () => { const s = sun(w.hour, w.day); return `<circle cx="${X(w.hour)}" cy="${Y(s.up)}" r="8" fill="${s.up > 0 ? '#f0a020' : 'var(--context)'}" stroke="var(--bg)" stroke-width="2"/><text x="${clamp(X(w.hour), 60, wide - 60)}" y="${s.up > 45 ? Y(s.up) + 24 : Y(s.up) - 13}" text-anchor="middle" style="paint-order: stroke; stroke: var(--bg); stroke-width: 5px">${clock(w.hour)}, ${s.up > 0 ? `${fix(s.up, 0)}° high in the ${['north', 'northeast', 'east', 'southeast', 'south', 'southwest', 'west', 'northwest'][Math.round(s.from / 45) % 8]}` : 'below the horizon'}</text>`; };
      el.insertAdjacentHTML('beforeend', `<h2>Weather and time of day</h2><div class="choices">${presets.map(([n, , what], k) => `<button type="button" data-preset="${k}" title="${what}" aria-pressed="${said === presets[k]}">${n}</button>`).join('')}</div><p><small>${said ? said[2] : 'Your own weather.'}</small></p>
        <h3>The sun</h3><svg class="throw" viewBox="0 0 ${wide} 128"><path d="M0 96H${wide}" stroke="var(--rule)" stroke-width="1.5"/><path d="M${points.map(p => p.map(v => v.toFixed(1)).join(' ')).join('L')}" fill="none" stroke="var(--ink3)" stroke-width="1.5" stroke-dasharray="4 4"/>${[0, 6, 12, 18, 24].map(h => `<text x="${X(h)}" y="122" text-anchor="middle">${h} h</text>`).join('')}<g data-sun>${now()}</g></svg>
        <p><small>Drag the sun. ${(fields.find(f => f.name === 'hour') || {}).help || ''}</small></p>
        ${fields.filter(f => f.name !== 'hour').map(f => slider(f.name, f.label, w[f.name] ?? 0, f.min, f.max, f.step, show(f), f.help)).join('')}`);
      const put = some => { this.setWeather(some); keep('weather', this.weather); };
      let due;
      const soon = some => { Object.assign(this.weather, some); clearTimeout(due); due = setTimeout(() => put({}), 60); }; // The air takes a moment to make: not for every step of a slider
      this.listen(el, (k, v) => { soon({ [k]: v }); const f = fields.find(q => q.name === k); if (k === 'day') setTimeout(draw, 80); return show(f)(v); });
      el.querySelectorAll('[data-preset]').forEach(b => { b.onclick = () => { put(presets[+b.dataset.preset][1]); if (this.ready) this.prepare(); draw(); }; });
      const svg = el.querySelector('svg');
      let held = false;
      const at = e => { const r = svg.getBoundingClientRect(); soon({ hour: Math.round(12 * clamp(((e.clientX - r.left) / r.width * wide - 14) / (wide - 28) * 24, 0, 23.95)) / 12 }); el.querySelector('[data-sun]').innerHTML = now(); };
      svg.onpointerdown = e => { held = true; svg.setPointerCapture(e.pointerId); at(e); };
      svg.onpointermove = e => held && at(e);
      svg.onpointerup = () => { held = false; };
    },

    ///// The controls

    controlsSheet(el, draw) {
      const C = this.controls, s = C.set, pads = C.pads(), names = { elevator: 'elevator', rudder: 'turn', throttle: 'throttle' }, at = C.layout().map(q => names[q] || 'nothing');
      el.insertAdjacentHTML('beforeend', `<h2>Controls</h2>
        <h3>Help with the sticks</h3>${choices('help', HELP.map(([n, what], k) => [k, n, what]), this.helped)}<p><small>${HELP[this.helped][1]}</small></p>
        ${slider('trim', 'Trim speed', +this.trimmed.toFixed(2), 2.1, 5, 0.05, v => `${fix(v, 2)} m/s`, 'The speed that the airplane flies when you let go of the stick. “Held” holds it. Otherwise key T trims the elevator for it, and the period and comma keys trim by hand. Least sink is slower, but there gusts stall it, and the motor lifts the nose further.')}
        ${slider('gyro', 'Gyro sensitivity', this.prefs.gyro ?? GYRO, 0, 125, 5, v => fix(v, 0), 'Of “Damped”. The stabilizer SR3X on Feather’s receiver board (MXL-RX62E-G) has it from 0 to 125, in two sets that a switch on the transmitter chooses between: 45 and 65 are usual to begin with. How far 100 moves the surfaces is not published. Here it is 0.6% of full stick for each degree per second, as in FlightStab, a similar stabilizer whose code is public.')}
        <h3>Joystick, gamepad, or RC transmitter</h3>
        ${pads.length ? pads.map((p, k) => `<p><b>${this.kit.esc(Controls.name(p.id))}</b> ${C.devices[p.id] ? 'is set up.' : p.mapping === 'standard' ? 'works as it is.' : 'is not set up yet.'} <button type="button" data-setup="${k}">${C.devices[p.id] || p.mapping === 'standard' ? 'Set it up again' : 'Set it up'}</button>${C.devices[p.id] ? ` <button type="button" data-turn="elevator" data-pad="${k}">Reverse elevator</button> <button type="button" data-turn="rudder" data-pad="${k}">Reverse turn</button>` : ''}</p>${C.map(p) ? this.buttonsOf(p, k) : ''}`).join('') : '<p>None found. Plug it into USB, then move a stick or press a button: the browser shows it only after that. An RC transmitter must be in joystick mode (with EdgeTX or OpenTX, choose “USB Joystick (HID)” when you plug it in).</p>'}
        <h3>Which stick does what</h3><p>${choices('mode', [1, 2, 3, 4].map(m => [m, `Mode ${m}`]), s.mode)}</p><p>Turn with ${choices('stick', [['aileron', 'the aileron stick'], ['rudder', 'the rudder stick']], s.turn)}</p><p><small>Left stick: up and down ${at[0]}, sideways ${at[1]}. Right stick: up and down ${at[2]}, sideways ${at[3]}. This is for gamepads and for the sticks on a touch screen. Feather has no ailerons: its V-tail turns it.</small></p>
        ${slider('rate', 'Full travel', s.rate, 0.3, 1, 0.05, v => `${fix(100 * v, 0)}%`, 'How far the control surfaces move at full stick.')}${slider('expo', 'Expo', s.expo, 0, 0.9, 0.05, v => `${fix(100 * v, 0)}%`, 'Makes the stick gentler near the middle, and the same at full stick.')}${slider('deadZone', 'Dead zone', s.deadZone, 0, 0.15, 0.01, v => `${fix(100 * v, 0)}%`, 'For sticks that do not quite return to the middle.')}
        <h3>Mouse</h3><p>Hold the right button and move the mouse: it is the stick, as far as you move it from where you pressed. <button type="button" data-do="mouse">Fly by mouse</button> (C) does the same without holding a button. Esc or C ends it. Meanwhile the wheel is the throttle; otherwise it zooms.</p>
        <h3>Keys</h3><table>${[['↑ ↓ ← →, or W A S D', 'The stick: ↓ is back, nose up'], ['Space', 'Motor at 60% while held'], ['E, Q', 'Throttle up, down. Only “Held” holds full power: otherwise the airplane can pass its top speed within seconds'], ['. ,', 'Trim nose up, down'], ['T', 'Trim the elevator for the trim speed'], ['Enter', 'Launch'], ['P, O', 'Pause; one step forward'], ['B', 'Go back in time while held'], ['1 to 4, V', 'Views'], ['+ −', 'Zoom'], ['X', 'Show the air'], ['F', 'Show the forces'], ['C', 'Fly by mouse'], ['H', 'Instruments on or off'], ['L, J', 'Lessons, debrief'], ['N', 'Sound'], ['M', 'Full screen']].map(([k, v]) => `<tr><td><kbd>${k}</kbd></td><td>${v}</td></tr>`).join('')}</table>`);
      this.listen(el, (k, v) => { if (k === 'trim') { this.trimSpeed = v; this.trimTo(v); return `${fix(v, 2)} m/s`; } if (k === 'gyro') { this.prefs.gyro = v; this.sim.set_help(this.helped, this.trimmedFor, v); this.save(); return fix(v, 0); } s[k] = v; C.save(); return `${fix(100 * v, 0)}%`; });
      const on = (name, f) => el.querySelectorAll(`[data-${name}]`).forEach(b => { b.onclick = () => { f(b.dataset[name], b); draw(); }; });
      on('mode', v => { s.mode = +v; C.save(); this.rethumb(); }); on('stick', v => { s.turn = v; C.save(); this.rethumb(); });
      on('turn', (q, b) => { const m = C.devices[pads[+b.dataset.pad].id][q]; m.way *= -1; C.save(); });
      el.querySelectorAll('[data-help]').forEach(b => { b.onclick = e => { e.stopPropagation(); this.help(+b.dataset.help); if (this.ready) this.prepare(); draw(); }; });
      el.querySelectorAll('[data-setup]').forEach(b => { b.onclick = () => { this.setup = new Controls.Setup(C, pads[+b.dataset.setup].id); this.setupShown = null; }; });
      el.querySelectorAll('[data-button]').forEach(q => { q.onchange = () => { const p = pads[+q.dataset.pad], m = { ...C.map(p), buttons: { ...C.map(p).buttons } }; if (q.value === '') delete m.buttons[q.dataset.button]; else m.buttons[q.dataset.button] = +q.value; C.devices[p.id] = m; C.save(); }; });
      const seen = pads.map(p => p.id).join();
      clearInterval(this.looking);
      this.looking = setInterval(() => { if (this.sheetName !== 'controls' || this.setup) return clearInterval(this.looking); if (C.pads().map(p => p.id).join() !== seen) draw(); }, 700); // Plugged in while the sheet is open
    },
    buttonsOf(pad, k) {
      const m = this.controls.map(pad).buttons || {};
      if (!pad.buttons.length) return '';
      return `<p><small>Buttons: ${[['launch', 'launch'], ['view', 'view'], ['back', 'back 5 s'], ['pause', 'pause'], ['trim', 'trim speed']].map(([q, text]) => `<label>${text} <select data-button="${q}" data-pad="${k}"><option value="">–</option>${pad.buttons.map((_, i) => `<option value="${i}" ${m[q] === i ? 'selected' : ''}>${i + 1}</option>`).join('')}</select></label>`).join(' ')}</small></p>`;
    },
    rethumb() { if (this.thumbs) { this.thumbs(); this.thumbs = this.controls.thumbs(this.over); } },
    // The device's setting up, a step each frame
    stepSetup() {
      const S = this.setup, how = S.step(), pad = S.pad(), el = this.sheetBox;
      if (!el) return;
      const key = `${S.at}|${how}`;
      if (key !== this.setupShown) {
        this.setupShown = key;
        el.innerHTML = `<button type="button" class="close" data-do="close" title="Key Esc">Close</button><h2>Setting up ${this.kit.esc(Controls.name(S.id))}</h2><meter min="0" max="1" value="${S.share}" style="width:100%"></meter><p class="hint" style="font-size:18px">${how === 'lost' ? 'It is gone. Plug it in again.' : S.ask.text}</p>${how === 'round' ? '<p><button type="button" data-ready><b>Done</b></button></p>' : ''}<p><small>What it says now:</small></p><div data-axes></div>`;
        const ready = el.querySelector('[data-ready]');
        if (ready) ready.onclick = () => { S.done(); this.setup = null; this.sheet('controls'); this.sheet('controls'); };
      }
      if (pad) el.querySelector('[data-axes]').innerHTML = pad.axes.map((v, k) => `<div class="row"><span>Axis ${k + 1}</span><progress max="2" value="${clamp(v + 1, 0, 2)}" style="width:100%"></progress><output>${fix(v, 2)}</output></div>`).join('');
    },

    ///// Options

    optionsSheet(el, draw) {
      const p = this.prefs;
      el.insertAdjacentHTML('beforeend', `<h2>Options</h2>
        <h3>Shown in the world</h3>${tick('air', 'The air (X)', p.air, 'Streaks that drift with the air, each as long as its last 1.5 seconds: orange where the air rises, blue where it sinks.')}${tick('wind', 'The wind', p.wind, 'Arrows at the airplane’s height, one meter long for each m/s.')}${tick('forces', 'The forces (F)', p.forces, 'Lift of the wing, the tail and the body (green) and weight (white), one meter long for each newton. Drag (red) and thrust (yellow), ten meters for each newton. Also how the load is spread along the span, and what the air does to the surface:')}${this.forcesChoices()}${tick('trail', 'The trail', p.trail, 'The path of the last two minutes: orange where the airplane gained energy, blue where it lost energy.')}
        <h3>Time</h3>${choices('pace', SPEEDS.map(v => [v, `${v}×`]), this.pace)}
        <h3>View</h3>${tick('zoom', 'In the view from the ground, zoom in on the airplane automatically', p.zoom)}
        <h3>Picture</h3>${choices('picture', [['', 'Automatic'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], p.picture)}<p><small><span data-now>${this.pictured()}</span><br>${p.picture ? 'The number of pixels follows' : 'The level and the number of pixels follow'} what your graphics card can draw in time. The ground stays as detailed as when the simulator started: to change that, end it and start again.</small></p>
        <h3>Sound</h3>${slider('volume', 'Volume', p.volume, 0, 1, 0.05, v => `${fix(100 * v, 0)}%`)}${tick('vario', 'A tone for the energy rate', p.vario, 'Like a variometer in a glider: it beeps while the airplane gains energy, faster and higher the more it gains, and hums low when it loses much.')}
        <h3>Instruments</h3>${this.panes.map(q => tick(`pane-${q.id}`, q.name, p.panes[q.id], q.teaches)).join('')}
        <p><button type="button" data-do="end">End the simulator</button></p>`);
      this.listen(el, (k, v) => {
        if (k.startsWith('pane-')) this.panes.find(q => q.id === k.slice(5)).open(v);
        else if (k === 'zoom') { p.zoom = v; this.sim.set_auto_zoom(v); }
        else if (k === 'volume') { p.volume = this.sound.volume = v; if (this.sound.on) this.sound.start(); this.save(); return `${fix(100 * v, 0)}%`; }
        else if (k === 'vario') p.vario = this.sound.vario = v;
        else this.showIn(k, v);
        this.save();
      });
      el.querySelectorAll('[data-pace]').forEach(b => { b.onclick = () => { this.pace = +b.dataset.pace; draw(); }; });
      el.querySelectorAll('[data-picture]').forEach(b => { b.onclick = () => { p.picture = b.dataset.picture; this.sim.hold_pace(p.picture, most(this.canvas.width, this.canvas.height)); this.watch(); this.save(); draw(); }; });
    },

    ///// Lessons

    lessonsSheet(el) {
      el.insertAdjacentHTML('beforeend', `<h2>Lessons</h2><p>They build on one another. Each sets the weather and the start, tells you what to do while you fly, and measures the result.</p>${LESSONS.map(l => (this.passed[l.id] ? { ...l, ...l.again } : l)).map((l, k) => `<div class="lesson"><b>${this.passed[l.id] ? '<span class="passed" title="Passed">✓</span>' : k + 1}</b><span><b>${l.name}</b></span><button type="button" data-lesson="${l.id}">Start</button><small>${l.aim}</small></div>`).join('')}`);
    },

    ///// The debrief

    debriefSheet(el) {
      const q = this.log, n = q.length;
      if (n < 20) return el.insertAdjacentHTML('beforeend', '<h2>Debrief</h2><p>Nothing to show yet: fly for a few seconds first.</p>');
      const { chart, theme, plotDiv } = this.kit, t = theme(), last = q[n - 1], air = q.filter(p => p.phase === 1), time = q.map(p => p.time);
      const mean = k => air.reduce((s, p) => s + p[k], 0) / Math.max(1, air.length), top = q.reduce((a, p) => (p.height > a.height ? p : a));
      // The five seconds that gained the most, and those that lost the most
      const over = 50, spans = air.map((p, k) => (k >= over ? { p, rate: (p.energy - air[k - over].energy) / (p.time - air[k - over].time) } : null)).filter(Boolean);
      const best = spans.reduce((a, s) => (!a || s.rate > a.rate ? s : a), null), worst = spans.reduce((a, s) => (!a || s.rate < a.rate ? s : a), null);
      const say = (s, what) => (s ? `<li><b>${signed(s.rate, 2)} m/s</b> in the five seconds up to ${fix(s.p.time, 0)} s: ${what(s.p)}</li>` : '');
      const why = p => { const parts = [[p.push, 'the motor'], [Math.abs(p.netto), p.netto > 0 ? 'rising air' : 'sinking air'], [p.drain, p.airspeed > 1.35 * this.known.least.V ? 'the drag of flying fast' : Math.abs(p.bank) > 35 ? 'the drag of a steep turn' : 'drag']]; return parts.reduce((a, b) => (b[0] > a[0] ? b : a))[1]; };
      el.insertAdjacentHTML('beforeend', `<h2>Debrief</h2><div class="cards">${[['In the air', `${fix(air.length / 10, 0)} s`], ['Greatest height', `${fix(top.height, 1)} m`], ['Mean airspeed', `${fix(mean('airspeed'), 2)} m/s`], ['Speed of least sink', `${fix(this.known.least.V, 2)} m/s`], ['Lost to drag', `${fix(mean('drain'), 2)} m/s`], ['From the air', `${signed(mean('netto'), 2)} m/s`], ['From the motor', `${signed(mean('push'), 2)} m/s`], ['Charge used', `${fix(last.charge_used, 0)} mAh`]].map(([a, b]) => `<div class="card"><h3>${a}</h3><div class="big">${b}</div></div>`).join('')}</div>
        <ul class="plain">${say(best, p => (best.rate > 0 ? `the largest gain, by ${p.push > 0.2 ? 'the motor' : 'rising air'}` : 'the smallest loss'))}${say(worst, p => (worst.rate < 0 ? `the largest loss, mainly by ${why(p)}` : 'the smallest gain'))}</ul><div data-over></div><h3>The track</h3><div data-track></div><p><button type="button" data-do="csv">Save the flight as CSV</button></p>`);
      const line = (k, color, name, dash) => ({ type: 'scatter', mode: 'lines', x: time, y: q.map(p => p[k]), line: { color, width: 1.8, dash }, name, hovertemplate: `%{y:.2f}<extra>${name}</extra>` });
      const mark = [best, worst].filter(Boolean).map((s, k) => ({ type: 'line', yref: 'domain', x0: s.p.time, x1: s.p.time, y0: 0, y1: 1, line: { color: k ? t.a : t.b, width: 1, dash: 'dot' } }));
      chart(plotDiv(el.querySelector('[data-over]')), { xtitle: 'Time [s]', panelPx: 130, mr: 20, x: { range: [0, last.time] }, panels: [
        { title: 'Height above the ground, and energy height above the launch (dashed) [m]', traces: [line('height', t.a, 'Height'), line('energy', t.b, 'Energy height', 'dash')], y: {}, shapes: mark },
        { title: 'Airspeed [m/s]', traces: [line('airspeed', t.a, 'Airspeed')], y: {}, shapes: [] },
        { title: 'Energy rate [m/s], and the part from the air (dashed)', traces: [line('vario', t.b, 'Energy rate'), line('netto', t.a, 'Air', 'dash')], y: {}, shapes: [] },
        { title: 'Bank [°]', traces: [line('bank', t.a, 'Bank')], y: {}, shapes: [] },
      ] });
      const box = plotDiv(el.querySelector('[data-track]')), axis = extra => ({ gridcolor: t.rule || '#8884', zerolinecolor: t.ctx, color: t.ink2, ...extra });
      Plotly.react(box, [
        { type: 'scatter', mode: 'markers', x: q.map(p => p.x), y: q.map(p => p.y), marker: { size: 4, color: q.map(p => p.vario), cmin: -0.6, cmax: 0.6, colorscale: [[0, '#1f77d0'], [0.5, '#a9b0b8'], [1, '#e06a10']], colorbar: { title: { text: 'Energy<br>rate<br>[m/s]' }, thickness: 12, tickfont: { color: t.ink2 } } }, text: q.map(p => `${fix(p.time, 0)} s, ${fix(p.height, 0)} m high`), hovertemplate: '%{text}<extra></extra>', name: 'Track' },
        { type: 'scatter', mode: 'markers+text', x: [0], y: [0], text: ['launch'], textposition: 'top center', marker: { symbol: 'x', size: 9, color: t.ink }, textfont: { color: t.ink }, hoverinfo: 'skip' },
      ], { height: 380, margin: { l: 52, r: 10, t: 10, b: 44 }, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', font: { color: t.ink2, size: 12 }, showlegend: false, xaxis: axis({ title: { text: 'East [m]' } }), yaxis: axis({ title: { text: 'North [m]' }, scaleanchor: 'x' }) }, this.kit.CONFIG);
    },
    csv() {
      const head = KEEP.map(k => (UNITS[k] ? `${k} [${UNITS[k]}]` : k)).join(','), rows = this.log.map(p => KEEP.map(k => +(+p[k]).toFixed(4)).join(','));
      const a = document.createElement('a');
      a.href = URL.createObjectURL(new Blob([[head, ...rows].join('\n')], { type: 'text/csv' }));
      a.download = 'feather-flight.csv';
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
    },
  });
})();
