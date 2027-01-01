// The simulator in its tab, once it is loaded: the canvas, the instruments over it, the sheets, and the lessons. It asks the module
// (sim/app/src/simulator.rs) for each picture and for the flight's numbers.
'use strict';
window.FeatherSimulator = (function () {
  const { Controls, Pfd, PANES, PANE_WIDTH, Canvas, colors, fix, signed, clamp, Sound, LESSONS } = window.FeatherParts;
  const { read, keep } = Controls, DEG = Math.PI / 180;
  const VIEWS = [['pilot', 'Ground', 'From where you stand'], ['chase', 'Chase', 'From behind the airplane'], ['onboard', 'Onboard', 'From the airplane'], ['orbit', 'Around', 'Close to the airplane: drag to go round it']];
  // What the build steps trim it for in wind and under power [m/s, at sea level]: at least sink, gusts stall it (sim/tables/hands_off.py)
  const TRIMMED = 3;
  // The control modes: who holds the airplane, the pilot or the help (sim/app/src/assist.rs)
  const HELP = [
    ['None', 'Your sticks move the tail directly, as on the real transmitter. Key T.'],
    ['Damped', 'As the real airplane with its gyro switched on: it calms gusts and swoops. It does not level the wings. Key T.'],
    ['Aided', 'Let go, and it glides straight and level by itself. Left and right set the bank, up and down the speed.'],
  ];
  const GYRO = 65; // The sensitivity of its gyro (sim/flight/src/gyro.rs)
  const SPEEDS = [0.1, 0.25, 0.5, 1, 2, 4];
  // The first weather that a newcomer gets: an early morning in July, nearly calm
  const KEEP = ['time', 'x', 'y', 'z', 'height', 'above_launch', 'airspeed', 'ground_speed', 'vx', 'vy', 'vz', 'bank', 'pitch', 'heading', 'alpha', 'beta', 'load_factor', 'cl', 'cd', 'lift_to_drag', 'energy', 'vario', 'netto', 'drain', 'push', 'own_sink', 'elevator', 'rudder', 'throttle', 'rpm', 'charge_used', 'wind_x', 'wind_y', 'wind', 'bending_share', 'stalled_left', 'stalled_right', 'phase'];
  const IN_HAND = Object.fromEntries(['airspeed', 'vario', 'netto', 'drain', 'push', 'own_sink', 'cl', 'cd', 'lift_to_drag', 'beta', 'load_factor', 'alpha', 'bending_share', 'tip_left', 'tip_right'].map(k => [k, NaN]));
  const UNITS = { time: 's', x: 'm east', y: 'm north', z: 'm', height: 'm', above_launch: 'm', airspeed: 'm/s', ground_speed: 'm/s', vx: 'm/s', vy: 'm/s', vz: 'm/s', bank: 'deg', pitch: 'deg', heading: 'deg', alpha: 'deg', beta: 'deg', load_factor: 'g', energy: 'm', vario: 'm/s', netto: 'm/s', drain: 'm/s', push: 'm/s', own_sink: 'm/s', rpm: 'rev/min', charge_used: 'mAh', wind_x: 'm/s', wind_y: 'm/s', wind: 'm/s' };

  // Toward the sun, as render::scene::sun_direction: elevation and azimuth [deg]
  function sun(hour, day, latitude = 0.81838) {
    const dec = Math.asin(0.39795 * Math.cos(0.98563 * (day - 173) * DEG)), a = 15 * (hour - 12) * DEG, [sd, cd, sl, cl] = [Math.sin(dec), Math.cos(dec), Math.sin(latitude), Math.cos(latitude)];
    const x = -cd * Math.sin(a), y = sd * cl - cd * sl * Math.cos(a), z = sd * sl + cd * cl * Math.cos(a);
    return { up: Math.asin(z) / DEG, from: (Math.atan2(x, y) / DEG + 360) % 360 };
  }
  const clock = h => `${Math.floor(h)}:${String(Math.floor(60 * (h % 1) + 1e-6)).padStart(2, '0')}`;

  class Flight {
    constructor(box, { design, kit, ended }, sim, canvas, card, table) {
      Object.assign(this, { box, design, kit, ended, sim, canvas, card, table });
      this.prefs = read('prefs', { view: 'chase', help: 2, sound: true, volume: 0.8, vario: true, air: false, forces: false, along: 'lift', wall: 'pressure', trail: true, picture: '', cards: {}, map: null, ground: false });
      this.dihedral = (design.params || {}).wing_dihedral;
      this.never = ((design.package || {}).never || {}).speed; // [m/s at sea level] Never faster, as the Summary has it
      this.weather = this.ownWeather();
      this.passed = read('lessons', {});
      this.start = { pitch: -3, height: 1.8 };
      this.born = performance.now();
      this.pace = 1; this.paused = false; this.ready = true; // Ready: in the pilot's hand
      this.scales = {}; this.ends = {}; this.times = {}; this.log = []; this.m = {}; this.t = {}; this.smooth = {};
      this.names = this.constructor.names;
      this.c = colors(box);
      this.sound = new Sound();
      Object.assign(this.sound, { volume: this.prefs.volume, vario: this.prefs.vario });
      this.build();
      this.controls = new Controls(this.stage);
      this.bind();
      this.polars = new Map();
      for (const k of ['air', 'forces', 'trail']) this.showIn(k, this.prefs[k]);
      sim.set_weather(JSON.stringify(this.weather));
      this.view(this.prefs.view);
      this.noise(this.prefs.sound);
      this.prepare();
      if (!this.prefs.knows && !this.thumbs) this.keys(true); // Once, to whoever is new
      this.resized();
      box.scrollIntoView({ block: 'start' });
      this.frame = requestAnimationFrame(t => this.tick(t));
    }
    save() { keep('prefs', this.prefs); }
    $(q) { return this.box.querySelector(q); }

    ///// What there is on the screen

    build() {
      const { box } = this;
      box.className = 'viewer fly flying';
      box.innerHTML = `
        <div class="bar top"><span class="seg" role="group" aria-label="Views">${VIEWS.map(([k, n, what], i) => `<button type="button" data-view="${k}" title="${what}. Key ${i + 1}">${n}</button>`).join('')}</span>
          <span class="seg"><button type="button" data-do="again">Restart</button><button type="button" data-do="pause" title="Key P">Pause</button><button type="button" data-do="back" title="Go back five seconds in time. Key B: hold it to go further">Back 5 s</button><select data-pace title="How fast time goes">${SPEEDS.map(v => `<option value="${v}"${v === 1 ? ' selected' : ''}>${v}×</option>`).join('')}</select></span>
          <span class="seg"><button type="button" data-sheet="lessons" title="Key L">Lessons</button><button type="button" data-sheet="weather">Weather</button><button type="button" data-sheet="debrief" title="Key J">Debrief</button></span>
          <span class="seg"><button type="button" data-do="air" title="How the air moves: orange where it rises, blue where it sinks. Key R">Air</button><button type="button" data-do="forces" title="What the air does to the airplane, and where. Key F">Forces</button><button type="button" data-do="trail" title="The path of the last two minutes: orange where the airplane gained energy, blue where it lost energy">Trail</button></span>
          <span class="seg"><button type="button" data-do="keys" title="Key K">Keys</button><button type="button" data-sheet="settings" title="Joystick, trim, picture, volume">Settings</button><button type="button" data-do="sound" title="Key N">Sound on</button></span>
          <span class="keep"><button type="button" data-do="fold" aria-expanded="true">Hide controls</button><button type="button" data-do="full" title="Key M">Full screen</button></span></div>
        <div class="stage" tabindex="0" role="application" aria-label="Flight simulator">
          <div class="over"><div class="tell"></div><div class="rail"></div><div class="glass shades"><i></i>air sinks <i></i>rises</div>
            <div class="glass sticks"></div><div class="glass pfd"><div class="zones"></div><div class="line"></div></div></div></div>`;
      this.stage = this.$('.stage');
      this.stage.prepend(this.canvas);
      this.canvas.style.cssText = '';
      this.over = this.$('.over'); this.tellBox = this.$('.tell'); this.rail = this.$('.rail');
      this.pfd = new Pfd();
      this.$('.pfd').prepend(this.pfd.canvas.el);
      const zones = this.$('.zones');
      for (const [x, y, w, h, name, what] of this.pfd.zones) { const i = document.createElement('i'); i.style.cssText = `left:${8 + x}px;top:${6 + y}px;width:${w}px;height:${h}px`; i.dataset.tip = `${name}|${what}`; zones.append(i); }
      this.sticks = new Canvas(136, 70);
      this.$('.sticks').append(this.sticks.el, Object.assign(document.createElement('div'), { className: 'trimmed' }));
      this.$('.sticks').insertAdjacentHTML('beforeend', this.modes());
      this.panes = PANES.map(p => {
        const el = document.createElement('div'), canvas = new Canvas(PANE_WIDTH, p.h);
        el.className = `glass pane ${p.id}`;
        el.innerHTML = `<button type="button" aria-expanded="true" title="Fold it">${p.name}<span></span></button>`;
        el.append(canvas.el);
        if (p.id === 'map') el.insertAdjacentHTML('beforeend', '<div class="zoom"><button type="button" data-map="1.4" title="Show more of it">−</button><button type="button" data-map="0.714" title="Show it larger">+</button><button type="button" data-map="0" title="Zoom to the last 20 seconds of the flight">Auto</button><span></span><button type="button" data-track="air" title="The track in the air, without the wind’s drift">Air</button><button type="button" data-track="ground" title="The track over the ground">Ground</button></div>');
        el.insertAdjacentHTML('beforeend', `<p>${p.teaches}</p>`);
        const chip = Object.assign(document.createElement('button'), { type: 'button', className: 'glass', title: p.name, innerHTML: `${p.short}<span></span>` }); // What is left of it when it is folded
        chip.setAttribute('aria-expanded', false);
        this.rail.append(el);
        const pane = { ...p, el, canvas, chip, head: el.querySelector('span'), value: chip.querySelector('span'), show: on => { pane.shown = on; el.hidden = !on; chip.hidden = on; this.fitted = null; }, open: on => { pane.show(on); this.prefs.cards[p.id] = on; this.save(); } };
        el.firstElementChild.onclick = () => pane.open(false);
        chip.onclick = () => pane.open(true);
        const text = el.querySelector('p'); // The sentence shows with a click on the drawing, and stays away otherwise
        text.hidden = true;
        canvas.el.onclick = () => { text.hidden = !text.hidden; this.fitted = null; };
        canvas.el.title = 'Click for what it teaches';
        pane.show(this.paneOpen(p.id));
        return pane;
      });
      this.rail.append(this.chips = Object.assign(document.createElement('div'), { className: 'chips' }));
      this.chips.append(...this.panes.map(p => p.chip));
      this.$('[data-map="0"]').setAttribute('aria-pressed', !this.prefs.map);
      this.trackBy(this.prefs.ground);
      this.spanPane = this.panes.find(p => p.id === 'span');
    }
    // The open diagrams share the height that there is: each gets what it would like, or all of them less by the same share of what they can spare; in a low window
    // they are also drawn smaller
    fit() {
      const open = this.panes.filter(p => p.shown), key = `${this.size}|${innerHeight}|${innerWidth}`;
      if (this.fitted === key) return;
      this.fitted = key;
      const at = share => { for (const p of open) p.canvas.tall(Math.round(p.h[0] + share * (p.h[1] - p.h[0]))); return this.rail.scrollHeight - this.rail.clientHeight; };
      let [low, high] = [0, 1];
      this.rail.classList.remove('more');
      this.rail.style.zoom = '';
      for (const zoom of [0.9, 0.8]) if (at(0) > 0 && innerWidth > 1100) this.rail.style.zoom = zoom;
      if (at(1) > 0) { for (let k = 0; k < 6; k++) { const mid = (low + high) / 2; if (at(mid) > 0) high = mid; else low = mid; } if (at(low) > 0) this.rail.classList.add('more'); }
    }

    paneOpen(id) { return innerWidth > 1100 && !!this.prefs.cards[id]; } // Folded where they would hide the airplane, until they are clicked
    // A tip under the pointer: data-tip="Name|Sentence"
    tip(target, x, y) {
      if (target === this.tipped) return;
      this.tipped = target;
      if (this.tipBox) this.tipBox.remove();
      this.tipBox = null;
      if (!target) return;
      const [name, what] = target.dataset.tip.split('|'), b = this.tipBox = document.createElement('div'), r = this.stage.getBoundingClientRect();
      b.className = 'glass tip'; b.innerHTML = `<b>${name}</b><br>${what}`;
      this.stage.append(b);
      // Over it; or beside the card that it is on, if that has other choices
      const at = target.getBoundingClientRect(), card = target.closest('.forces, .sticks, .sheet'), edge = card && card.getBoundingClientRect(), left = !card ? x - r.left - b.offsetWidth / 2 : edge.left - r.left > r.width / 3 ? edge.left - r.left - b.offsetWidth - 8 : edge.right - r.left + 8;
      b.style.left = `${clamp(left, 6, r.width - b.offsetWidth - 6)}px`;
      b.style.top = `${clamp(at.top - r.top - (card ? 8 : b.offsetHeight + 8), 6, Math.max(6, r.height - b.offsetHeight - 6))}px`;
    }

    // The card at the top left: what is asked now
    tell(html) { if (this.told !== html) { this.told = html; this.tellBox.innerHTML = html ? `<div class="glass">${html}</div>` : ''; } }
    big(html) { let b = this.$('.middle'); if (!html) { if (b) b.remove(); this.bigTold = null; return; } if (this.bigTold === html) return; this.bigTold = html; if (!b) { b = document.createElement('div'); b.className = 'glass middle'; this.stage.append(b); } b.innerHTML = html; }

    ///// Launching

    // In the hand, before the throw; a lesson's start may be in the air
    prepare() {
      if (!this.known) this.sense(0);
      const s = this.lesson ? { pitch: -3, ...this.lesson.start } : this.start, [east, north, gusts] = this.sim.air_at_hand();
      // As a pilot throws: into the wind
      this.gusts = gusts;
      this.heading = Math.hypot(east, north) > 0.05 ? (Math.atan2(-east, -north) / DEG + 360) % 360 : 60; // (No wind: along the valley)
      const lift = this.lesson && this.lesson.lift ? this.sim.wait_for_lift(s.height) : [];
      if (lift.length) this.heading = lift[0]; // Toward a thermal that is there
      this.thermal = lift.length ? { x: lift[1] * Math.sin(lift[0] * DEG), y: lift[1] * Math.cos(lift[0] * DEG) } : null;
      this.hold(true);
      this.pause(false);
      if (this.keyed) this.keys(false);
      Object.assign(this, { done: false, log: [], m: {}, smooth: {}, landed: 0, began: null, guided: 0, lift: null, target: null, best: null });
      this.sim.launch(s.height, this.thrown, s.height > 3 ? -4 : s.pitch, this.heading);
      if (this.lesson && this.lesson.target) {
        const h = this.heading * DEG, far = s.downwind || 60;
        this.target = { x: Math.sin(h) * far, y: Math.cos(h) * far, r: this.lesson.target };
      }
      if (this.sim.mark) this.sim.mark(this.target ? this.target.x : 0, this.target ? this.target.y : 0, this.target ? this.target.r : 0);
      this.controls.throttle = 0;
      this.big('');
      this.sense(0);
      this.sense(0);
      if (!(Math.abs(this.trimmedFor - this.trimmed) < 0.05)) this.trimTo(); // Else the pilot's own trim stays
      this.ask();
    }
    // The speed of the throw [m/s]: as fast as it glides, and faster in gusts
    get thrown() { return ((this.lesson && this.lesson.start) || this.start).speed || this.trimmed + Math.min(1, 1.5 * this.gusts); }
    // Who holds the airplane, the pilot or the help: beside his sticks
    modes() { return `<span class="seg modes" role="group" aria-label="Control mode">${HELP.map(([n, what], k) => `<button type="button" data-help="${k}" data-tip="${n}|${what}">${n}</button>`).join('')}</span>`; }
    // In his hand or not: there is nothing yet to start anew, to pause, or to go back in
    hold(on) { this.ready = on; for (const what of ['again', 'pause', 'back']) this.$(`.top [data-do=${what}]`).disabled = on; }
    // The card before the throw
    ask() {
      const L = this.lesson, own = L && L.help != null;
      this.tell(`${L ? `<h3>${L.name}</h3><p>${L.aim}</p><p class="aim"><b>Watch:</b> ${L.watch}</p>` : ''}<div class="bar"><button type="button" class="launch" data-do="throw"><b>${L && L.start.height > 3 ? 'Fly' : 'Launch'}</b> ${this.thumbs ? '' : Flight.cap('motor', 'Space')}</button>${L ? '<button type="button" data-do="leave">Leave the lesson</button>' : ''}</div>${own ? `<p><small>${L.why}</small></p>` : ''}${this.thumbs ? this.modes() : ''}`);
      this.press();
    }
    press() { this.box.querySelectorAll('[data-help]').forEach(b => b.setAttribute('aria-pressed', +b.dataset.help === this.helped)); }
    throwIt() {
      if (!this.ready) return;
      this.hold(false);
      this.pause(false);
      this.shut();
      if (this.keyed) this.keys(false);
      this.tell('');
      this.stage.focus({ preventScroll: true });
      this.frames = 0;
      if (this.thumbs && innerHeight < 500) this.full(true); // A phone that lies: the sticks would be below its screen
      this.prefs.throws = (this.prefs.throws || 0) + 1;
      this.save();
      this.short = !this.lesson && !this.mousy && this.prefs.throws <= 4 ? 12 : 0; // [s] For how long a newcomer sees what the keys do
      if (this.short) this.tell(this.thumbs ? '<p>Left thumb: up is more motor. Right thumb: sideways turns, up is faster, down is slower.</p>' : this.controls.pad && this.controls.pad.known ? `<p>${Flight.cap('motor', 'Space')} hold: climb</p>` : `<p class="caps">${Flight.cap('motor', 'Space')}<span>hold: climb</span>${Flight.cap('steer', '←')}${Flight.cap('steer', '→')}<span>turn</span>${Flight.cap('steer', '↑')}<span>nose down</span>${Flight.cap('steer', '↓')}<span>nose up</span></p>`);
      if (this.lesson && this.lesson.open) for (const p of this.panes) p.show(this.lesson.open.includes(p.id)); // Those that it is about; the pilot's own come back after it
    }

    ///// Numbers

    // The airplane's own curve at this air's density and a bank, by the flight model (sim/flight/examples/polars.rs), or else by the design's
    // analysis: that of the nearest density, with its speeds brought to this one, and between ordinary and very smooth air as the wing meets it
    // (`smooth`, 0 to 1). At a bank that it cannot hold: null
    polar(bank, density, smooth = Math.round(10 * (this.smooth.smooth || 0)) / 10) {
      const key = `${bank}|${density.toFixed(2)}|${smooth}`;
      if (!this.polars.has(key)) {
        const P = this.table, i = P.densities.reduce((a, d, k) => (Math.abs(d - density) < Math.abs(P.densities[a] - density) ? k : a), 0), s = Math.sqrt(P.densities[i] / density);
        const b = P.banks.indexOf(bank), other = new Map(smooth && P.smooth ? (P.smooth[i][b] || []).map(q => [q[0], q]) : []); // Both at the same speeds
        const mixed = (P.polars[i][b] || []).filter(q => !other.size || other.has(q[0])).map(q => (other.size ? q.map((v, k) => v + smooth * (other.get(q[0])[k] - v)) : q));
        const rows = mixed.map(([V, sink, CL, CD, elevator]) => ({ V: V * s, sink: sink * s, CL, CD, elevator }));
        this.polars.set(key, rows.length > 3 ? rows : null);
      }
      return this.polars.get(key);
    }
    learn(t) {
      const curve = this.polar(0, t.density), least = curve.reduce((a, q) => (q.sink < a.sink ? q : a)), glide = curve.reduce((a, q) => (q.V / q.sink > a.V / a.sink ? q : a));
      const bank = 5 * Math.round(Math.abs(this.smooth.bank || 0) / 5), headwind = -((this.smooth.wx || 0) * Math.sin(t.heading * DEG) + (this.smooth.wy || 0) * Math.cos(t.heading * DEG)); // Against the nose: in a strong wind it goes backward over the ground
      const air = this.smooth.air || 0; // None, where the air rises faster than it sinks
      const go = air >= least.sink ? null : curve.filter(q => q.V > headwind + 0.15).reduce((a, q) => (!a || (q.V - headwind) / (q.sink - air) > (a.V - headwind) / (a.sink - air) ? q : a), null);
      // The speeds of the turn that it flies now, between those of the table's banks; steeper than it can hold, by the load alone
      const banks = this.table.banks.filter(b => this.polar(b, t.density)), now = Math.abs(this.smooth.bank || 0), k = banks.findIndex(b => b >= now), [a, b] = k < 0 ? [banks.at(-1), banks.at(-1)] : [banks[Math.max(0, k - 1)], banks[k]];
      const more = Math.sqrt(Math.max(1, Math.cos(b * DEG) * t.turning)), f = b > a ? clamp((now - a) / (b - a), 0, 1) : 0;
      const at = pick => { const [u, v] = [a, b].map(q => pick(this.polar(q, t.density)).V); return (k < 0 ? more : 1) * (u + (v - u) * f); };
      const turn = { least: at(c => c.reduce((a, q) => (q.sink < a.sink ? q : a))), glide: at(c => c.reduce((a, q) => (q.V / q.sink > a.V / a.sink ? q : a))), stall: 0.985 * at(c => c[0]) };
      this.known = { curve, turn, least, glide, stall: curve[0].V * 0.985, best: glide.CL / glide.CD, go: go && { V: go.V, sink: go.sink, wind: headwind }, rises: air >= least.sink, banked: bank >= 10 ? { bank, curve: this.polar(bank, t.density) } : null, dihedral: this.dihedral, never: (this.never || 99) * Math.sqrt(1.225 / t.density) };
    }
    sense(dt) {
      const v = this.sim.telemetry(), t = this.t, names = this.names, s = this.smooth;
      for (let k = 0; k < names.length; k++) t[names[k]] = v[k];
      if (this.began == null) this.began = t.time;
      t.time -= this.began; // Of this flight, and not of the day
      const ease = (key, value, slow) => (s[key] = s[key] == null || !dt ? value : s[key] + (value - s[key]) * (1 - Math.exp(-dt / slow)));
      ease('bank', t.bank, 0.6); ease('smooth', t.smooth, 3); ease('wx', t.wind_x, 3); ease('wy', t.wind_y, 3);
      [t.blown_x, t.blown_y] = [s.blown_x, s.blown_y] = ['x', 'y'].map(k => (s[`blown_${k}`] || 0) + (s[`w${k}`] || 0) * dt); // How far the wind has carried the air since the launch [m]
      t.air = ease('air', t.air_climb, 1.5); // What the diagram of the sink is moved by
      // Energy by the speed through the air, as a total-energy variometer has it: by the speed over the ground it would swing in every circle in a wind
      t.energy = t.above_launch + t.airspeed ** 2 / 19.6133;
      t.drain = ease('drain', -t.drag_loss_rate, 0.5); t.push = ease('push', t.thrust_gain_rate, 0.5); t.netto = ease('netto', t.air_climb, 0.6);
      t.vario = t.push + t.netto - t.drain;
      for (const k of ['cd_wing_profile', 'cd_induced', 'cd_tail', 'cd_body']) t[k] = ease(k, t[k], 1.5); // Gusts make them jump
      t.own_sink = t.drain;
      t.turning = 1 / Math.max(0.2, Math.cos(Math.min(75, Math.abs(s.bank)) * DEG));
      t.wind = Math.hypot(t.wind_x, t.wind_y);
      t.elevator = this.controls ? this.controls.now.elevator : 0; t.rudder = this.controls ? this.controls.now.rudder : 0;
      if (this.spanPane.shown && this.every('span', 100)) { const q = this.sim.span(); t.span = q.length ? Array.from({ length: q.length / 3 }, (_, k) => ({ y: q[3 * k], alpha: q[3 * k + 1], stall: q[3 * k + 2] })) : null; }
      const mark = this.target || this.thermal;
      const guide = this.lesson && this.lesson.guide && !this.ready;
      if (this.thermal && Math.hypot(this.thermal.x - t.x, this.thermal.y - t.y) < 6) { this.lift = this.thermal; this.thermal = null; } // Found: from here on the energy rate leads
      if (guide && t.time > this.guided + 2) { // Out of the lift, the mark leads back to it, or to the best within reach
        this.guided = t.time;
        const q = this.recent(5), was = this.thermal || this.lift, at = this.sim.lift_near(was && was.x, was && was.y), lifts = q.length > 20 && q.reduce((s, p) => s + p.netto, 0) / q.length > 0.12;
        this.lift = at.length ? { x: at[0], y: at[1] } : null;
        this.thermal = lifts ? null : this.lift;
      }
      t.toward = mark ? Math.atan2(mark.x - t.x, mark.y - t.y) / DEG : null;
      this.learn(t);
      t.known = this.known;
    }
    recent(seconds) { const from = this.t.time - seconds; let k = this.log.length; while (k && this.log[k - 1].time >= from) k--; return this.log.slice(k); }
    // A scale that grows at once and shrinks only when the value is well below: by `levels`, or by thirds
    scale(id, value, levels) {
      if (!Number.isFinite(value)) value = 0;
      const up = levels || Array.from({ length: 24 }, (_, k) => 0.1 * 10 ** (k / 6)), now = this.scales[id];
      if (now == null || value > now || value < 0.55 * now) this.scales[id] = up.find(v => v >= value) || up[up.length - 1];
      return this.scales[id];
    }
    // The two ends of a diagram's axis: `base`, and as far beyond it as the `values` go, within `most`. It goes there gently, and back more slowly
    reach(id, base, values, most) {
      const was = this.ends[id] || (this.ends[id] = { at: this.last, ends: [...base] }), dt = clamp((this.last - was.at) / 1000, 0, 0.1), room = 0.07 * (base[1] - base[0]);
      const seen = values.filter(Number.isFinite).map(v => clamp(v, ...most)), to = [Math.min(base[0], ...seen.map(v => v - room)), Math.max(base[1], ...seen.map(v => v + room))];
      was.at = this.last;
      was.ends = was.ends.map((v, k) => v + (to[k] - v) * (1 - Math.exp(-dt / ((k ? to[k] > v : to[k] < v) ? 0.5 : 2.5))));
      return was.ends;
    }
    // How far the map shows round the airplane [m]: the pilot's own, or what the last 20 seconds took. So a circle fills it, and a straight glide shows where it goes
    mapped(t) {
      const to = this.prefs.map || clamp(1.25 * Math.max(...this.recent(20).map(p => this.tracked(p, t)).map(([x, y]) => Math.hypot(x - t.x, y - t.y)), 0), 12, 400), was = this.ends.map || (this.ends.map = { at: this.last, size: to });
      was.size *= (to / was.size) ** (1 - Math.exp(-clamp((this.last - was.at) / 1000, 0, 0.1) / (this.prefs.map ? 0.12 : 1)));
      was.at = this.last;
      return was.size;
    }
    // Where a place of the track is on the map: in the air it has drifted with it since
    tracked(p, t) { return this.prefs.ground ? [p.x, p.y] : [p.x + t.blown_x - p.blown_x, p.y + t.blown_y - p.blown_y]; }
    trackBy(ground) { this.prefs.ground = ground; this.rail.querySelectorAll('[data-track]').forEach(b => b.setAttribute('aria-pressed', (b.dataset.track === 'ground') === ground)); this.save(); }
    // Larger or smaller by so much, or by itself again
    zoomMap(by) {
      this.prefs.map = by ? clamp((this.ends.map ? this.prefs.map || this.ends.map.size : 40) * by, 5, 2000) : null;
      this.rail.querySelector('[data-map="0"]').setAttribute('aria-pressed', !this.prefs.map);
      this.save();
    }

    ///// The loop

    // Whether `ms` have gone by since the last time that this said yes for `what`
    every(what, ms) { const now = this.last; if (now - (this.times[what] ?? -1e9) < ms - 4) return false; this.times[what] = now; return true; } // (4: what a refresh may come early)
    tick(now) {
      if (this.gone) return;
      this.frame = requestAnimationFrame(t => this.tick(t));
      if (!this.stage.clientWidth || this.stage.offsetParent === null) return this.away(now);
      if (!this.sim.due(now)) return;
      const began = performance.now(), dt = Math.min((now - (this.last || now)) / 1000, 0.1);
      this.last = now;
      if (this.left) { this.left = 0; this.box.scrollIntoView({ block: 'start' }); this.stage.focus({ preventScroll: true }); if (this.prefs.sound) this.sound.start(); } // Back from another tab of the page: the keys are the flight's again
      this.resized();
      const u = this.controls.update(dt, what => this.act(what)), running = !this.ready && !this.paused;
      if (this.setup) this.stepSetup();
      if (this.aimed) this.aims();
      this.sim.controls(u.elevator, u.rudder, u.throttle);
      if (this.rewinding && !this.ready) { this.owed = (this.owed || 0) + 4 * dt; if (this.owed >= 0.1) { this.goBack(this.owed); this.owed = 0; } this.sense(0); } // Four times as fast as it went
      else if (running) this.on(dt * this.pace);
      this.sim.set_speed(running ? this.pace : 0);
      this.sim.draw(dt);
      if (!running) this.sense(0);
      const t = this.t;
      if (this.sound.on) { const e = this.sim.listener(); this.sound.update(t, { x: e[0], y: e[1], z: e[2], vx: e[3], vy: e[4], vz: e[5], right: [e[6], e[7], e[8]] }, this.viewed, running && this.pace <= 1.01); }
      if (!this.over.hidden) this.instruments(t);
      if (this.every('picture', 500)) this.watch();
      if (this.gone) return; // It ended there: the graphics card was lost
      this.sim.worked(performance.now() - began); // It keeps the picture to what the computer can draw in time (sim/app/src/pace.rs)
    }

    // Time passes: the flight goes on, is written down, and followed
    on(dt) {
      this.sim.advance(dt);
      this.sense(dt);
      const t = this.t;
      if (!this.log.length || t.time - this.log[this.log.length - 1].time >= 0.0999) this.log.push({ ...Object.fromEntries(KEEP.map(k => [k, t[k]])), air: t.air, blown_x: t.blown_x, blown_y: t.blown_y });
      this.follow(t, dt);
    }

    // How the picture goes; and once, if the graphics card is too slow even for the plainest: what a visitor may do about it
    watch() {
      const p = this.picture = JSON.parse(this.sim.pace()), said = this.$('[data-now]');
      if (said) said.textContent = this.pictured();
      if (p.lost) return this.end(null, null, `lost: ${p.level}`);
      if (p.wrong && !this.pictureWrong) { this.pictureWrong = true; if (performance.now() - this.born < 20000) return this.end(null, null, `picture: ${p.wrong}`); } // Later, something small may be missing: let him fly on
      if (!p.slow || this.ready || this.prefs.told_slow) return;
      this.prefs.told_slow = true;
      this.save();
      const el = document.createElement('div');
      el.className = 'glass slow';
      el.innerHTML = `<button type="button" class="close" title="Close">Close</button><p><b>The simulator runs slowly on this graphics card.</b> If this is a laptop, plug it in: on its battery the graphics card is held back.${/Windows/.test(navigator.userAgent) ? ' If it has a second, faster graphics card, tell Windows 11 to use it: Settings, System, Display, Graphics, this browser (or “Add desktop app”), “GPU preference”, “High performance”. In older versions: Options, High performance. Then close all of the browser’s windows and open it again.' : ''}</p>`;
      el.querySelector('button').onclick = () => { el.remove(); this.stage.focus({ preventScroll: true }); };
      this.stage.append(el);
    }
    pictured() { const p = this.picture; return `Now ${p.level}, ${p.width} × ${p.height} of ${this.canvas.width} × ${this.canvas.height} pixels, ${fix(p.rate, 0)} a second${this.card ? `. Your browser names the graphics card “${this.card}”` : ''}.`; }
    resized() {
      const r = Math.max(1, devicePixelRatio), w = Math.round(this.stage.clientWidth * r), h = Math.round(this.stage.clientHeight * r), size = `${w}x${h}`;
      if (this.size === size) return;
      this.size = size;
      this.box.style.setProperty('--bar', `${this.$('.top').offsetHeight}px`); // In a narrow window it takes more than one row
      const wide = innerWidth > 1100;
      if (this.wide != null && wide !== this.wide && !(this.lesson && this.lesson.open)) for (const p of this.panes) p.show(this.paneOpen(p.id));
      this.wide = wide;
      if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; }
      this.sim.resize(w, h, most(w, h));
    }
    // The tab was left: it stands still, and after a minute it frees the graphics card
    away(now) {
      if (!this.left) { this.left = now; if (!this.ready) this.pause(true); this.sound.stop(); }
      if (now - this.left > 60000) this.end('The simulator closed because you were on another tab for a minute. Your settings are kept.');
    }

    // What the flight comes to: landings, breaks, the lesson
    follow(t, dt) {
      const L = this.lesson, was = this.phase;
      this.phase = t.phase;
      if (t.phase >= 2 && was === 1) this.sound.knock(t.phase === 3 ? 'crack' : 'touch', clamp(Math.abs((this.log[this.log.length - 3] || t).vz) + 0.3, 0.3, 2));
      this.landed = t.phase >= 2 && t.ground_speed < 0.15 ? this.landed + dt : 0;
      if (L) {
        const share = L.step ? L.step(t, this) : 0;
        if (this.frames++ % 30 === 0) this.hint = L.hint(t, this) || this.hint;
        this.tell(`<h3>${L.name}</h3><p class="aim">${L.aim}</p><p class="hint"></p>${L.step ? '<meter min="0" max="1"></meter>' : ''}<button type="button" data-do="leave">Leave the lesson</button>`);
        const hint = this.$('.tell .hint'), meter = this.$('.tell meter'); // Only what changes is written, so that the button can be clicked
        if (hint.told !== this.hint) hint.innerHTML = hint.told = this.hint || '';
        if (meter) meter.value = share;
        if (L.over(t, this) || t.time > L.last || this.landed > 1.5) this.judge(t);
      } else if (this.short && t.time > this.short) { this.short = 0; this.tell(''); } else if (this.landed > 1.2 || (t.phase === 3 && this.landed > 0.4)) {
        this.paused = this.done = true;
        this.short = 0;
        this.tell('');
        this.lend();
        const far = Math.hypot(t.x, t.y);
        const broke = this.sim.damage().split(', ').filter(Boolean).map(q => q.replace(/ [\d.]+$/, '')); // The first is what gave way, and the rest follows
        this.big(`<b>${broke.length ? `Broken: the ${broke[0]}` : 'Landed'}</b>${broke.length > 1 ? `, then the ${broke.slice(1, 3).join(' and the ')}` : ''}<br>${fix(far, 0)} m from where you stand, after ${fix(t.time, 0)} s<br><button type="button" data-do="again"><b>Launch again</b> ${Flight.cap('motor', 'Space')}</button><button type="button" data-do="back">Back 5 s</button><button type="button" data-sheet="debrief">Debrief</button>`);
      }
    }
    judge(t) {
      const L = this.lesson, rows = L.judge(this, t), good = rows.every(r => r[3]), next = LESSONS[LESSONS.findIndex(l => l.id === L.id) + 1];
      this.paused = this.done = true;
      this.lend();
      if (good) { this.passed[L.id] = true; keep('lessons', this.passed); }
      this.tell('');
      this.big(`<b class="${good ? 'passed' : ''}">${L.name}: ${good ? 'passed' : 'not yet'}</b><table>${rows.map(r => `<tr><th>${r[0]}</th><td class="num">${r[1]}</td><td>${r[2] ? `asked: ${r[2]}` : ''}</td><td class="${r[3] ? 'passed' : 'bad'}">${r[2] ? (r[3] ? '✓' : '✗') : ''}</td></tr>`).join('')}</table>
        <button type="button" data-do="again">${good ? 'Again' : `<b>Try again</b> ${Flight.cap('motor', 'Space')}`}</button>${good && next ? `<button type="button" data-lesson="${next.id}"><b>Next: ${next.name}</b></button>` : ''}<button type="button" data-sheet="debrief">Debrief</button><button type="button" data-do="leave">Fly freely</button>`);
    }
    instruments(t) {
      if (this.ready || t.phase >= 2) t = { ...t, ...IN_HAND, span: null }; // Before the launch and after the landing it does not fly, whatever the flow over it is
      const c = this.c, plain = this.picture && this.picture.level === 'low' ? 50 : 0, texts = this.every('texts', 200);
      this.fit();
      if (this.every('pfd', plain)) this.pfd.draw(t, c);
      const due = this.every('panes', 50 + plain);
      for (const p of this.panes) if (p.shown && (due || p.each && !plain)) p.draw(p.canvas.begin(), c, PANE_WIDTH, p.canvas.h, t, this); // The map moves as the airplane does
      if (this.every('sticks', plain || 33)) this.drawSticks();
      if (texts) {
        if (this.forced) this.tellForces();
        for (const p of this.panes) p.head.textContent = p.value.textContent = p.now(t);
        this.tellTrim();
        const line = [`<span title="Time in flight">${Math.floor(t.time / 60)}:${String(Math.floor(t.time % 60)).padStart(2, '0')}</span>`, `<span title="Height above the launch point">launch <b>${signed(t.above_launch, 1)} m</b></span>`, `<span title="Height above the sea">sea <b>${fix(t.altitude, 0)} m</b></span>`, `<span title="Angle of attack">α <b>${fix(t.alpha, 1)}°</b></span>`, this.thumbs ? `<span>battery <b>${fix(100 * t.charge_left, 0)}%</b></span>` : '', this.pace !== 1 ? `<span><b>${this.pace}×</b> time</span>` : ''].join('');
        if (line !== this.lined) this.$('.pfd .line').innerHTML = this.lined = line;
      }
    }
    // Both sticks as the mode has them: the filled dot is the pilot's, the ring what the airplane gets
    drawSticks() {
      const { g, c } = { g: this.sticks.begin(), c: this.c }, { stroke, dot, text } = window.FeatherParts.draw, C = this.controls, at = C.layout(), f = this.sim.flown();
      const flown = { elevator: f[0], rudder: f[1], throttle: f[2] };
      [34, 102].forEach((x, k) => {
        const [v, h] = [at[2 * k], at[2 * k + 1]], R = 24, y = 28;
        g.strokeStyle = c.ink3; g.lineWidth = 1; g.beginPath(); g.roundRect(x - R - 4, y - R - 3, 2 * R + 8, 2 * R + 6, 8); g.stroke();
        stroke(g, [[x - R, y], [x + R, y]], c.rule, 1); stroke(g, [[x, y - R], [x, y + R]], c.rule, 1);
        const place = s => [x + (h ? s[h] : 0) * R, y + (v === 'throttle' ? 1 - 2 * s.throttle : v ? s[v] : 0) * R];
        const [a, b] = place(flown);
        if (this.helped) { g.beginPath(); g.arc(a, b, 5, 0, 7); g.strokeStyle = c.a; g.lineWidth = 1.6; g.stroke(); }
        dot(g, ...place(C.now), 4, c.b);
        text(g, [v, h].filter(Boolean).map(q => q[0].toUpperCase() + q.slice(1)).join(', '), x, 65, c.ink2, { size: 9, align: 'center' });
      });
    }
    tellTrim() {
      const C = this.controls;
      const trim = `Trim ${signed(100 * C.trim.elevator, 0)}%${C.pad ? `<br>${C.pad.known ? '' : '<button type="button" data-sheet="settings">Set up '}${this.kit.esc(C.pad.name.slice(0, 24))}${C.pad.known ? '' : '</button>'}` : ''}`;
      if (trim !== this.trimTold) this.$('.trimmed').innerHTML = this.trimTold = trim;
    }

    ///// What the pilot asks for

    act(what) {
      const say = {
        throw: () => this.throwIt(), launch: () => (this.ready ? this.throwIt() : this.prepare()), again: () => this.prepare(),
        pause: () => this.pause(!this.paused), back: () => { this.goBack(5); if (!this.ready) this.pause(false); },
        sound: () => this.noise(!this.prefs.sound), full: () => this.full(!this.before), view: () => this.view(VIEWS[(VIEWS.findIndex(v => v[0] === this.viewed) + 1) % 4][0]),
        fold: () => { const folded = this.box.classList.toggle('folded'), b = this.$('[data-do=fold]'); b.textContent = folded ? 'Show controls' : 'Hide controls'; b.setAttribute('aria-expanded', !folded); },
        leave: () => { this.lesson = null; this.shut(); this.help(this.prefs.help); this.view(this.prefs.view); for (const p of this.panes) p.show(this.paneOpen(p.id)); this.setWeather(this.ownWeather()); this.prepare(); },
        trim: () => this.trimTo(), close: () => this.shut(), mouse: () => (this.controls.mouse.on ? document.exitPointerLock() : this.flyByMouse()),
        keys: () => this.keys(!this.keyed), csv: () => this.csv(), air: () => this.showIn('air', !this.prefs.air), trail: () => this.showIn('trail', !this.prefs.trail), forces: () => this.showIn('forces', !this.prefs.forces), end: () => this.end(),
      };
      if (say[what]) say[what]();
    }
    pause(on) {
      if (on && (this.ready || this.done)) return;
      this.paused = on;
      if (on) this.lend(); else if (!this.ready) this.take();
      this.box.classList.toggle('paused', on);
      this.$('[data-do=pause]').textContent = on ? 'Go on' : 'Pause';
      this.big(on ? 'Paused<br><button type="button" data-do="pause"><b>Go on</b> <kbd class="motor">Space</kbd></button>' : '');
    }
    goBack(seconds) {
      if (this.ready || !this.sim.rewind) return;
      this.sim.rewind(seconds);
      const v = this.sim.telemetry(), time = v[this.names.indexOf('time')] - this.began;
      while (this.log.length && this.log[this.log.length - 1].time > time) this.log.pop();
      const last = this.log[this.log.length - 1];
      if (last) [this.smooth.blown_x, this.smooth.blown_y] = [last.blown_x, last.blown_y];
      this.landed = 0;
      this.done = false;
      this.big('');
    }
    // `own`: the pilot's choice, and not that of a lesson, which lasts as long as the lesson does
    view(name, own = true) { this.viewed = name; if (own) this.prefs.view = name; this.sim.set_view(name); this.box.querySelectorAll('[data-view]').forEach(b => b.setAttribute('aria-pressed', b.dataset.view === name)); this.save(); }
    help(level, own = true) {
      this.helped = level;
      if (own && !(this.lesson && this.lesson.help != null)) this.prefs.help = level;
      this.controls.reach = level === 2 ? 1 : 0.6; // A key is all or nothing: too much for the surfaces themselves
      this.press();
      if (this.known) this.trimTo();
      if (this.known && this.ready) { this.sim.hold(this.thrown); this.sense(0); this.ask(); } // It is still in his hand
      this.save();
      if (this.sheetName === 'settings') this.redraw(); // It shows the speed that this trims for
    }
    showIn(what, on) { this.prefs[what] = on; this.sim.show(what, on); if (what === 'forces') this.forcesCard(on); if (what === 'air') this.box.classList.toggle('airy', on); const b = this.$(`.top [data-do=${what}]`); if (b) b.setAttribute('aria-pressed', on); this.save(); }
    noise(on) { this.prefs.sound = on; this.save(); if (on) this.sound.start(); else this.sound.stop(); this.$('[data-do=sound]').textContent = on ? 'Sound off' : 'Sound on'; }
    // The speed to fly at with the stick let go: the pilot's, or that of the build steps; of least sink where the help holds it, and in lessons about it
    get trimmed() { return this.trimSpeed || (this.helped === 2 || (this.lesson && this.lesson.least) ? this.known.least.V : TRIMMED * Math.sqrt(1.225 / this.t.density)); }
    // The elevator trim for it; what holds the speed by itself needs none
    trimTo(speed = this.trimmed) {
      const q = this.known.curve, k = q.findIndex(p => p.V >= speed), a = q[Math.max(0, k - 1)], b = q[Math.max(0, k)], s = b.V > a.V ? (speed - a.V) / (b.V - a.V) : 0;
      this.trimmedFor = speed;
      this.controls.trim.elevator = this.helped === 2 ? 0 : clamp(a.elevator + (b.elevator - a.elevator) * s, -0.8, 0.8);
      this.sim.set_help(this.helped, speed, this.prefs.gyro ?? GYRO);
    }
    setWeather(some) {
      this.weather = { ...this.weather, ...some };
      try { this.sim.set_weather(JSON.stringify(this.weather)); } catch (e) { console.warn(e); }
      this.polars.clear();
    }
    teach(id) {
      const L = LESSONS.find(l => l.id === id);
      this.lesson = this.passed[id] ? { ...L, ...L.again } : L; // Passed once, some ask for more
      this.help(L.help ?? this.prefs.help, false);
      const day = JSON.parse(this.sim.weather());
      this.setWeather({ ...day, turbulence: 1, thermals: 1, ...this.lesson.weather });
      if (this.lesson.view) this.view(this.lesson.view, false);
      this.shut();
      this.prepare();
    }
    // While the mouse is the stick: how far it is pushed, by a crosshair about the middle
    aim(on) {
      if (this.aimed) this.aimed.remove();
      this.aimed = null;
      if (!on) return;
      this.tip(null); // The pointer is no longer there
      const el = this.aimed = document.createElement('div');
      el.className = 'cross';
      el.innerHTML = `<svg viewBox="-20 -20 40 40"><path d="M-4 0H4M0-4V4"/></svg><svg viewBox="-20 -20 40 40" data-cross><circle r="9"/><path d="M0-17V-5M0 17V5M-17 0H-5M17 0H5"/></svg>${this.controls.mouse.on ? `<p class="glass caps">${Flight.cap('motor', 'click')}<span>hold: climb</span>${Flight.cap('motor', 'wheel')}<span>power</span>${Flight.cap('mouse', 'C')}<span>free the mouse</span></p>` : ''}`;
      this.stage.append(el);
    }
    aims() { const { mouse } = this.controls, far = Math.min(260, 0.4 * this.stage.clientHeight); this.aimed.querySelector('[data-cross]').style.transform = `translate(${mouse.rudder * far}px, ${mouse.elevator * far}px)`; }
    ownWeather() { return { ...JSON.parse(this.sim.weather()), ...read('weather', JSON.parse(this.sim.weather_presets())[0][1]) }; }
    flyByMouse() { if (this.stage.requestPointerLock) { const p = this.stage.requestPointerLock(); if (p && p.catch) p.catch(() => {}); } }
    // The mouse that flies is free for what is to be clicked (a landing, a pause, a sheet), and then flies again
    lend() { if (this.controls.mouse.on) { this.lent = true; document.exitPointerLock(); } }
    take() { if (this.mousy && !this.controls.mouse.on) this.flyByMouse(); }

    bind() {
      const { box, stage, controls } = this, { signal } = this.off = new AbortController();
      const on = (target, types, f, o) => types.split(' ').forEach(type => target.addEventListener(type, f, { signal, ...o }));
      on(box, 'click', e => {
        const b = e.target.closest('button');
        if (!b) return;
        const q = b.dataset;
        if (q.view) this.view(q.view); else if (q.do) this.act(q.do); else if (q.sheet) this.sheet(q.sheet); else if (q.lesson) this.teach(q.lesson); else if (q.map) this.zoomMap(+q.map); else if (q.track) this.trackBy(q.track === 'ground'); else if (q.help) this.help(+q.help);
        if (!q.sheet && !b.closest('.sheet')) stage.focus({ preventScroll: true }); // So that Space is the motor's again
      });
      const pace = this.$('[data-pace]');
      on(pace, 'change', () => { this.pace = +pace.value; stage.focus({ preventScroll: true }); });
      on(stage, 'pointermove', () => { if (document.activeElement === pace) stage.focus({ preventScroll: true }); }); // The same speed chosen again is no change
      on(box, 'pointerup', e => { if (e.target.matches('input')) setTimeout(() => stage.focus({ preventScroll: true })); }); // A slider let go: the keys are the flight's
      const visible = () => { const r = stage.getBoundingClientRect(); return r.height && r.bottom > 0.3 * r.height && r.top < innerHeight - 0.3 * r.height; };
      const named = e => ({ ShiftLeft: 'shiftleft', ControlLeft: 'controlleft' }[e.code] || e.key.toLowerCase());
      // With left Ctrl, which is the throttle's, the other keys are the flight's too, and the browser's again when it does not fly
      const ours = e => (!e.ctrlKey || controls.moves(named(e)) || controls.down.has('controlleft') && !this.ready && !this.paused) && !e.metaKey && !e.altKey && visible() && !(e.target.closest && e.target.closest('input, select, textarea')) && (document.activeElement === document.body || box.contains(document.activeElement));
      on(document, 'keydown', e => {
        if (e.key === 'Escape') { if (this.keyed) this.keys(false); else if (this.setup || this.$('.sheet')) this.shut(); else if (this.before) this.full(false); else return; e.preventDefault(); e.stopPropagation(); return; }
        if (!ours(e)) return;
        const k = named(e), onButton = document.activeElement && document.activeElement.tagName === 'BUTTON';
        if (k === 'enter' || (onButton && k === ' ')) return;
        const once = !e.repeat, view = VIEWS[(/^(?:Digit|Numpad)(\d)$/.exec(e.code) || [, k])[1] - 1]; // (With Shift held, 1 is another sign)
        this.lit(k, true);
        // Space throws it, goes on, or begins anew, whichever is next; in flight it is the motor's key
        if (k === ' ' && once && (this.done || this.paused)) { e.preventDefault(); if (this.done) return this.prepare(); this.shut(); return this.pause(false); }
        if (k === ' ' && once && this.ready) this.throwIt();
        if (controls.keyDown(k)) return e.preventDefault();
        if (k === 'b') { this.rewinding = true; this.big(''); if (once) this.goBack(1); if (this.paused) this.pause(false); }
        else if (k === '.' || k === '>') controls.trimBy(1); else if (k === ',' || k === '<') controls.trimBy(-1);
        else if (k === '+' || k === '=') this.sim.look(0, 0, 1.15); else if (k === '-' || k === '_') this.sim.look(0, 0, 1 / 1.15);
        else if (k === 'o') { if (!this.ready && !this.done) { if (!this.paused) this.pause(true); this.big(''); this.sim.advance(1 / 60); } }
        else if (!once) { if (e.ctrlKey) e.preventDefault(); return; }
        else if (view) this.view(view[0]);
        else if (k === 'p') this.act('pause'); else if (k === 'v') this.act('view'); else if (k === 'm') this.act('full'); else if (k === 'n') this.act('sound'); else if (k === 't') this.help(this.helped === 1 ? 0 : 1); else if (k === '/') this.trimTo(); else if (k === 'c') this.act('mouse');
        else if (k === 'x') controls.throttle = 0; else if (k === 'z') controls.throttle = 1;
        else if (k === 'r') this.act('air'); else if (k === 'f') this.act('forces'); else if (k === 'k') this.act('keys');
        else if (k === 'h') this.over.hidden = !this.over.hidden;
        else if (k === 'l') this.sheet('lessons'); else if (k === 'j') this.sheet('debrief');
        else return;
        e.preventDefault();
      }, { capture: true });
      on(document, 'keyup', e => { const k = named(e); controls.keyUp(k); this.lit(k, false); if (k === 'b') this.rewinding = false; });
      // Ctrl is the throttle's, and with W it would close the page: then the browser asks first. (No page can keep that key from it, but in Chrome's full screen: `full`)
      on(window, 'beforeunload', e => { if (controls.down.has('controlleft')) { controls.letGo(); if (!this.ready) e.preventDefault(); } });
      on(window, 'blur', () => { controls.letGo(); this.rewinding = false; });
      on(document, 'visibilitychange', () => { if (document.hidden) { controls.letGo(); this.pause(true); this.sound.stop(); } else { this.last = 0; if (this.prefs.sound && !this.left) this.sound.start(); } });
      on(document, 'pointerdown keydown', () => { if (this.prefs.sound && !this.sound.on && !this.left) this.sound.start(); }, { capture: true }); // Where the browser waited for it
      on(document, 'fullscreenchange', () => { if (!document.fullscreenElement) this.full(false); });
      on(document, 'pointerlockchange', () => {
        const on = controls.mouse.on = document.pointerLockElement === stage;
        if (!on) controls.dropMouse();
        if (on || !this.lent) this.mousy = on;
        this.lent = false;
        if (on && (this.paused || this.sheetBox)) return this.lend(); // From when it goes on
        this.aim(on);
      });
      on(matchMedia('(prefers-color-scheme: dark)'), 'change', () => { this.c = colors(box); });

      // The picture: drag looks round, the right button is the stick while it is held, two fingers zoom
      const down = new Map();
      let apart = 0;
      on(this.canvas, 'pointerdown', e => {
        stage.focus({ preventScroll: true });
        try { this.canvas.setPointerCapture(e.pointerId); } catch { /* Gone already */ }
        down.set(e.pointerId, [e.clientX, e.clientY]);
        if (e.button === 2) { controls.mouse.held = true; this.aim(true); }
        if (e.pointerType === 'touch') this.touched();
      });
      on(document, 'pointermove', e => {
        if (controls.mouse.on) return controls.moveMouse(e.movementX, e.movementY);
        const target = e.target.closest && e.target.closest('[data-tip]');
        this.tip(e.pointerType === 'mouse' && box.contains(target) ? target : null, e.clientX);
        const p = down.get(e.pointerId);
        if (!p) return;
        const dx = e.clientX - p[0], dy = e.clientY - p[1];
        down.set(e.pointerId, [e.clientX, e.clientY]);
        if (controls.mouse.held) return controls.moveMouse(dx * 1.6, dy * 1.6);
        if (down.size > 1) { const [a, b] = [...down.values()], d = Math.hypot(a[0] - b[0], a[1] - b[1]); if (apart) this.sim.look(0, 0, d / apart); apart = d; return; }
        const per = (this.viewed === 'pilot' || this.viewed === 'onboard' ? 0.0022 : 0.005);
        this.sim.look(per * dx, -per * dy, 1);
      });
      on(document, 'pointerup pointercancel', e => { down.delete(e.pointerId); apart = 0; if (controls.mouse.held && e.button === 2) { controls.dropMouse(); this.aim(false); } controls.mouse.motor = false; });
      on(stage, 'pointerdown', e => { if (!controls.mouse.on || e.button) return; if (this.ready) this.throwIt(); controls.mouse.motor = true; });
      on(this.canvas, 'contextmenu', e => e.preventDefault());
      on(this.canvas, 'dblclick', () => this.sim.set_view(this.viewed));
      on(stage, 'wheel', e => {
        const map = e.target.closest('.map canvas');
        if (e.target.closest('.sheet, .rail') && !map) return;
        e.preventDefault();
        const step = clamp(e.deltaY * (e.deltaMode === 1 ? 16 : 1), -240, 240);
        if (map) return this.zoomMap(Math.exp(0.0016 * step));
        if (controls.mouse.on || controls.mouse.held) controls.throttle = clamp(controls.throttle - step / 1200, 0, 1); else this.sim.look(0, 0, Math.exp(-0.0012 * step));
      }, { passive: false });
      if (matchMedia('(pointer: coarse)').matches && !matchMedia('(any-pointer: fine)').matches) this.touched();
      this.help(this.prefs.help);
    }

    // A finger: two sticks to hold
    touched() { if (!this.thumbs) { this.thumbs = this.controls.thumbs(this.over); this.box.classList.add('thumbs'); } }

    // As the 3D view's (explorer/viewer.js): over the page, and over the whole screen where the browser can
    full(on) {
      const { box, before } = this, button = this.$('[data-do=full]');
      if (on === !!before) return;
      if (!on && document.fullscreenElement === box) { document.exitFullscreen(); return; }
      this.before = on ? { x: scrollX, y: scrollY } : null;
      box.classList.toggle('full', on);
      button.textContent = on ? 'Leave full screen' : 'Full screen';
      button.title = on ? 'Key M or Esc' : 'Key M';
      if (this.keyed) this.keys(true); // Its own button for it goes, or comes
      this.stage.focus({ preventScroll: true });
      if (on && this.thumbs && !box.classList.contains('folded')) this.act('fold'); // A phone's screen is small enough
      if (on) {
        if (box.requestFullscreen) box.requestFullscreen().then(() => { if (!this.before) return document.exitFullscreen(); if (navigator.keyboard && navigator.keyboard.lock) navigator.keyboard.lock(['KeyW']).catch(() => {}); }, () => { /* Not allowed here: over the page, then */ });
        return;
      }
      scrollTo(before.x, before.y);
    }

    // `text`: why, if it was not asked for; `failed`: what `start` would have thrown
    end(text, button, failed) { this.dispose(); this.ended(text, button, failed); }
    dispose() {
      if (this.gone) return;
      this.gone = true;
      cancelAnimationFrame(this.frame);
      this.off.abort();
      this.sound.close();
      if (document.pointerLockElement) document.exitPointerLock();
      if (this.sim.close) this.sim.close();
      this.sim.free();
    }
  }

  // The most of the picture's side as rendered over the canvas's: more pixels than 2560 x 1440 are not worth their time
  const most = (w, h) => Math.min(1, Math.sqrt(2560 * 1440 / (w * h)));
  // The graphics card as the browser names it, if it does. WebGPU's word may be blank (Firefox), and WebGL's tells no more than the family
  function cardOf({ description, vendor = '', architecture = '' }) {
    const gl = description || vendor ? null : document.createElement('canvas').getContext('webgl'), told = gl && gl.getExtension('WEBGL_debug_renderer_info');
    const name = description || `${vendor} ${architecture}`.trim() || (gl ? String(gl.getParameter(told ? told.UNMASKED_RENDERER_WEBGL : gl.RENDERER)).replace(/^ANGLE \([^,]*, ?|(\(0x[0-9A-F]+\) ?)?Direct3D.*$/gi, '').trim() : '');
    if (gl) gl.getExtension('WEBGL_lose_context')?.loseContext();
    return name;
  }

  // Most of the start is the graphics driver's: it compiles some eighty pipelines, one after another if they are asked for as wgpu does. Asked for
  // by their asynchronous call they are compiled side by side. wgpu gets a stand-in for each, that every `setPipeline` looks into: what is needed
  // before it is there is made at once. `featherPipelines()` waits for all of them. Not on Intel's: in 5 of 57 starts Chrome's graphics process
  // came down with a corrupted heap, and in none of 97 with one after another.
  function sideBySide() {
    const made = [];
    for (const kind of ['Render', 'Compute']) {
      const name = `create${kind}Pipeline`, make = GPUDevice.prototype[name], P = window[`GPU${kind}PassEncoder`].prototype, set = P.setPipeline;
      if (make.ours) continue;
      GPUDevice.prototype[name] = function (what) {
        const it = { now: () => (it.pipeline ||= make.call(this, what)) };
        made.push(this[`${name}Async`](what).then(p => { it.pipeline ||= p; }, () => {})); // Its error comes again with `now`
        return it;
      };
      GPUDevice.prototype[name].ours = true;
      P.setPipeline = function (it) { set.call(this, it.now ? it.now() : it); };
    }
    if (!window.featherPipelines) window.featherPipelines = () => Promise.all(made.splice(0));
  }

  // Rejects when the module comes down, which then says no more, or when the graphics card is lost that is asked for next; until `signal`
  function loss(signal) {
    return new Promise((_, failed) => {
      const all = GPUAdapter.prototype, ask = all.requestDevice;
      let device;
      for (const type of ['error', 'unhandledrejection']) {
        addEventListener(type, e => {
          const why = e.error || e.reason;
          if (!(why instanceof WebAssembly.RuntimeError)) return;
          if (device) device.destroy();
          failed(`picture: ${why.message}`);
        }, { signal });
      }
      all.requestDevice = async function (...how) {
        all.requestDevice = ask;
        device = await ask.apply(this, how);
        device.lost.then(why => { if (!why || why.reason !== 'destroyed') failed('lost: '); }); // (Not by us)
        return device;
      };
    });
  }

  function oneColor(canvas) {
    const small = document.createElement('canvas');
    [small.width, small.height] = [64, 36];
    const g = small.getContext('2d', { willReadFrequently: true });
    g.drawImage(canvas, 0, 0, 64, 36);
    const all = g.getImageData(0, 0, 64, 36).data, low = [255, 255, 255], high = [0, 0, 0];
    for (let i = 0; i < all.length; i++) if (i % 4 < 3) { low[i % 4] = Math.min(low[i % 4], all[i]); high[i % 4] = Math.max(high[i % 4], all[i]); }
    return high.every((v, k) => v - low[k] < 8);
  }

  // The module started, and the flight on the page. `files`: a Map of names to promises of bytes, pictures and the module, which may still be on their way;
  // `tell(share)` as it goes; once `gone()`, all stops and the graphics card is free. Throws `picture: ...` where the browser cannot draw it, and
  // `lost: ` where the graphics driver stopped
  async function start(box, { files, design, kit, ended, tell, gone }) {
    const module = window.featherModule(), info = ((await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) || {}).info || {};
    if (info.vendor !== 'intel') sideBySide();
    await module({ module_or_path: await files.get('app.wasm') });
    files.delete('app.wasm');
    const steady = await files.get('page-polars.json'), p = design.polar;
    const table = steady ? JSON.parse(new TextDecoder().decode(steady)) : { densities: [1.225], banks: [0], polars: [[p.speed.map((V, k) => [V, p.sink_rate[k], p.CL[k], p.CL[k] / p.LD[k], 0]).filter(q => Number.isFinite(q[1]))]] };
    files.delete('page-polars.json');
    const canvas = document.createElement('canvas'), stage = box.querySelector('.stage'), r = Math.max(1, devicePixelRatio);
    [canvas.width, canvas.height] = [Math.round(stage.clientWidth * r), Math.round(stage.clientHeight * r)];
    const small = matchMedia('(pointer: coarse)').matches && !matchMedia('(any-pointer: fine)').matches; // A phone or tablet
    const make = async () => {
      const sim = await module.Simulator.create(canvas, files, most(canvas.width, canvas.height), read('once', {}).picture || read('prefs', {}).picture || '', small, async share => { if (gone()) throw 'stopped'; tell(share); await new Promise(next => setTimeout(next)); });
      keep('once', {});
      // A browser may refuse a part of the picture without a word, and show the instruments over nothing
      sim.draw(0);
      const wrong = gone() ? 'stopped' : oneColor(canvas) && 'picture: the whole canvas has one color';
      if (wrong) { sim.close(); sim.free(); throw wrong; }
      return sim;
    };
    // What fails because the graphics card is lost may fail a moment before the browser says so
    const made = new AbortController(), sim = await Promise.race([loss(made.signal), make().catch(e => new Promise((_, failed) => setTimeout(failed, 500, e)))]).finally(() => made.abort());
    Flight.names = module.Simulator.telemetry_names().split(' ');
    const viewer = new Flight(box, { design, kit, ended }, sim, canvas, kit.esc(cardOf(info)), table);
    performance.mark('feather flies');
    viewer.stays = true; // Not drawn anew while it flies
    box.viewer = viewer;
    return viewer;
  }
  return { start, Flight, GYRO, UNITS, KEEP, sun, clock, most };
})();
