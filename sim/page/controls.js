// What the pilot moves: keys, mouse, touch, and joysticks or RC transmitters, each made into the same two sticks. Elevator: back is +1;
// rudder: right is +1; throttle from 0 to 1.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).Controls = (function () {
  const clamp = (v, a = -1, b = 1) => Math.max(a, Math.min(b, v));
  const read = (key, or) => { try { return { ...or, ...JSON.parse(localStorage.getItem(`feather-sim.${key}`) || '{}') }; } catch { return { ...or }; } };
  const keep = (key, value) => { try { localStorage.setItem(`feather-sim.${key}`, JSON.stringify(value)); } catch { /* Not allowed here: it lasts until the page is closed */ } };

  // Which stick has what, as RC pilots number them: [left: up and down, sideways; right: up and down, sideways]
  const MODES = {
    1: ['elevator', 'rudder', 'throttle', 'aileron'],
    2: ['throttle', 'rudder', 'elevator', 'aileron'],
    3: ['elevator', 'aileron', 'throttle', 'rudder'],
    4: ['throttle', 'aileron', 'elevator', 'rudder'],
  };
  const KEYS = {
    elevator: { arrowdown: 1, s: 1, arrowup: -1, w: -1 }, rudder: { arrowright: 1, d: 1, arrowleft: -1, a: -1 }, throttle: { shiftleft: 1, e: 1, pageup: 1, controlleft: -1, q: -1, pagedown: -1 },
  };
  const CLIMB = 0.6; // The throttle of the motor's key: at more, the airplane does not hold itself (sim/tables/hands_off.py), and the build steps climb at this
  const FULL_MOUSE = 260; // [px] From the middle to a full stick
  const TRIM = 0.02;

  class Controls {
    constructor(stage) {
      this.stage = stage;
      this.set = read('controls', { mode: 2, turn: 'aileron', expo: 0.3, rate: 1, deadZone: 0 });
      this.devices = read('devices', {});
      this.down = new Set();
      this.key = { elevator: 0, rudder: 0 };
      this.mouse = { on: false, held: false, elevator: 0, rudder: 0, motor: false };
      this.touch = { elevator: 0, rudder: 0 };
      this.pad = null; // The device in use: { id, elevator, rudder, throttle, named }
      this.throttle = 0;
      this.reach = 1; // How far a key pushes the stick
      this.motor = false; // Its key is held
      this.trim = { elevator: 0, rudder: 0 };
      this.now = { elevator: 0, rudder: 0, throttle: 0 };
      this.pressed = new Set();
    }
    save() { keep('controls', this.set); keep('devices', this.devices); }

    // The stick that turns the airplane: where the ailerons' is, as most who fly without ailerons have it, or the rudder's
    layout() { return MODES[this.set.mode].map(q => (q === this.set.turn ? 'rudder' : q === 'aileron' || q === 'rudder' ? null : q)); }

    ///// Joysticks

    // What each stick does on this device: as it was set up, or, on one of the standard layout, as the mode has it
    map(pad) {
      const own = this.devices[pad.id];
      if (own) return own;
      if (pad.mapping !== 'standard') return null;
      const at = this.layout(), axis = [1, 0, 3, 2], out = {};
      at.forEach((q, k) => { if (q === 'elevator' || q === 'rudder') out[q] = { axis: axis[k], low: -1, middle: 0, high: 1, way: 1 }; });
      out.throttle = { button: 7 }; // The right trigger: a gamepad's sticks spring back to the middle
      out.buttons = { launch: 0, view: 3, back: 2 };
      return out;
    }
    // A device's name without its numbers
    static name(id) { return id.replace(/\s*\((STANDARD GAMEPAD )?Vendor.*$/i, '').trim().slice(0, 40) || 'Joystick'; }
    static value(pad, m) {
      if (!m) return null;
      if (m.button != null) return pad.buttons[m.button] ? pad.buttons[m.button].value : 0;
      const v = pad.axes[m.axis];
      if (v == null) return null;
      const off = v - m.middle;
      return clamp(m.way * off / Math.max(0.05, off > 0 ? m.high - m.middle : m.middle - m.low));
    }
    shape(v) { // The dead middle, then softer about it and full at the end
      const { deadZone: dead, expo } = this.set, a = Math.max(0, Math.abs(v) - dead) / (1 - dead);
      return Math.sign(v) * ((1 - expo) * a + expo * a ** 3);
    }
    pads() { return [...(navigator.getGamepads ? navigator.getGamepads() : [])].filter(p => p && p.connected && p.axes.length > 1); }

    ///// Each frame

    // `dt` [s], `act(name)` for buttons
    update(dt, act) {
      const pads = this.pads(), pad = pads.find(p => this.pad && p.id === this.pad.id) || pads.find(p => this.map(p)) || pads[0], m = pad && this.map(pad);
      this.pad = pad ? { id: pad.id, name: Controls.name(pad.id), known: !!m } : null;
      const stick = { elevator: 0, rudder: 0 };
      if (m) {
        for (const q of ['elevator', 'rudder']) stick[q] = this.shape(Controls.value(pad, m[q]) || 0);
        const t = Controls.value(pad, m.throttle);
        if (t != null) {
          const open = m.throttle.button != null ? t : clamp((t + 1) / 2, 0, 1);
          if (this.padThrottle == null || Math.abs(open - this.padThrottle) > 0.004) { if (this.padThrottle != null || m.throttle.button == null) this.throttle = open < 0.03 ? 0 : open; this.padThrottle = open; }
        }
        for (const [what, k] of Object.entries(m.buttons || {})) {
          const on = pad.buttons[k] && pad.buttons[k].pressed;
          if (on && !this.pressed.has(what)) act(what);
          this.pressed[on ? 'add' : 'delete'](what);
        }
      } else this.padThrottle = null;
      // A key moves the stick as a hand would: out in a third of a second, and back sooner
      const want = q => [...this.down].reduce((s, k) => s + (KEYS[q][k] || 0), 0);
      for (const q of ['elevator', 'rudder']) {
        const w = this.reach * clamp(want(q)), v = this.key[q], back = w === 0 || w * v < 0, step = (back ? 6 : 2.6) * dt;
        this.key[q] = Math.abs(w - v) <= step ? w : v + Math.sign(w - v) * step;
      }
      this.throttle = clamp(this.throttle + want('throttle') * 0.8 * dt, 0, 1);
      for (const q of ['elevator', 'rudder']) this.now[q] = clamp(this.set.rate * (stick[q] + this.key[q] + this.mouse[q] + this.touch[q]) + this.trim[q]);
      this.now.throttle = this.motor || this.mouse.motor ? Math.max(CLIMB, this.throttle) : this.throttle;
      return this.now;
    }

    ///// Keys, mouse, touch

    moves(k) { return k === ' ' || Object.values(KEYS).some(m => k in m); }
    keyDown(k) {
      if (k === ' ') this.motor = true;
      else if (this.moves(k)) this.down.add(k);
      else return false;
      return true;
    }
    keyUp(k) { if (k === ' ') this.motor = false; this.down.delete(k); }
    dropMouse() { Object.assign(this.mouse, { held: false, elevator: 0, rudder: 0, motor: false }); }
    letGo() { this.down.clear(); this.motor = false; this.dropMouse(); Object.assign(this.touch, { elevator: 0, rudder: 0 }); }
    moveMouse(dx, dy) { // Toward you is back
      this.mouse.rudder = clamp(this.mouse.rudder + dx / FULL_MOUSE);
      this.mouse.elevator = clamp(this.mouse.elevator + dy / FULL_MOUSE);
    }
    trimBy(steps) { this.trim.elevator = clamp(this.trim.elevator + steps * TRIM, -0.8, 0.8); }

    // Two sticks under the thumbs, as the mode has them. The throttle's stays where it is left
    thumbs(parent) {
      const boxes = ['left', 'right'].map((side, k) => {
        const box = document.createElement('div'), knob = document.createElement('i');
        box.className = `touch ${side}`;
        box.append(knob);
        parent.append(box);
        const [v, h] = [this.layout()[2 * k], this.layout()[2 * k + 1]];
        const show = () => { const y = v === 'throttle' ? 1 - 2 * this.throttle : v ? this.touch[v] : 0, x = h ? this.touch[h] : 0; knob.style.transform = `translate(${46 * x}px, ${46 * y}px)`; };
        const put = e => {
          const r = box.getBoundingClientRect(), x = clamp((e.clientX - r.left - r.width / 2) / 50), y = clamp((e.clientY - r.top - r.height / 2) / 50);
          if (h) this.touch[h] = this.shape(x);
          if (v === 'throttle') this.throttle = clamp((1 - y) / 2, 0, 1); else if (v) this.touch[v] = this.shape(y);
          show();
        };
        box.onpointerdown = e => { e.preventDefault(); e.stopPropagation(); try { box.setPointerCapture(e.pointerId); } catch { /* Gone already */ } box.held = e.pointerId; put(e); };
        box.onpointermove = e => { if (box.held === e.pointerId) put(e); };
        box.onpointerup = box.onpointercancel = () => { box.held = null; if (h) this.touch[h] = 0; if (v && v !== 'throttle') this.touch[v] = 0; show(); };
        show();
        return box;
      });
      return () => boxes.forEach(b => b.remove());
    }
  }

  // Setting a device up: one stick after another is asked for, and what moved is taken. `step()` each frame
  const ASKS = [
    { text: 'Let go of the sticks, and close the throttle (its stick all the way toward you).', rest: true },
    { text: 'Pull the elevator stick all the way toward you, and hold it.', what: 'elevator', way: 1 },
    { text: 'Let go.', rest: true },
    { text: 'Push the stick that turns the airplane all the way to the right, and hold it.', what: 'rudder', way: 1 },
    { text: 'Let go.', rest: true },
    { text: 'Open the throttle all the way (its stick away from you), and hold it.', what: 'throttle', way: 1 },
    { text: 'Close the throttle.', closed: true },
    { text: 'Move every stick once round its whole edge, then press the button here.', round: true },
  ];
  class Setup {
    constructor(controls, id) { Object.assign(this, { controls, id, at: 0, since: 0, low: null, high: null, rest: null, map: { buttons: {} }, first: performance.now() }); }
    get ask() { return ASKS[this.at]; }
    get share() { return this.at / ASKS.length; }
    pad() { return this.controls.pads().find(p => p.id === this.id); }
    // 'ask', 'lost', or 'round' when it waits for the button
    step(now = performance.now()) {
      const pad = this.pad();
      if (!pad) return 'lost';
      const axes = [...pad.axes], ask = this.ask;
      this.low = axes.map((v, k) => Math.min(v, this.low ? this.low[k] : v));
      this.high = axes.map((v, k) => Math.max(v, this.high ? this.high[k] : v));
      const still = this.last && axes.every((v, k) => Math.abs(v - this.last[k]) < 0.02);
      if (!still) { this.since = now; this.last = axes; }
      const held = now - this.since > 600 && now - this.first > 900;
      if (ask.round) return 'round';
      const taken = Object.values(this.map).map(m => m.axis);
      const next = () => { this.at++; this.since = this.first = now; };
      if (ask.rest) {
        if (held && (!this.rest || axes.every((v, k) => Math.abs(v - this.rest[k]) < 0.25))) { this.rest = this.rest || axes; next(); }
      } else if (ask.closed) {
        if (held && Math.abs(axes[this.map.throttle.axis] - this.rest[this.map.throttle.axis]) < 0.25) next();
      } else if (held) {
        const moved = axes.map((v, k) => (taken.includes(k) ? 0 : v - this.rest[k])), k = moved.reduce((a, v, i) => (Math.abs(v) > Math.abs(moved[a]) ? i : a), 0);
        if (Math.abs(moved[k]) > 0.35) {
          this.map[ask.what] = { axis: k, middle: this.rest[k], low: 0, high: 0, way: Math.sign(moved[k]) };
          next();
        }
      }
      return 'ask';
    }
    done() {
      for (const q of ['elevator', 'rudder', 'throttle']) {
        const m = this.map[q];
        [m.low, m.high] = [this.low[m.axis], this.high[m.axis]];
        if (q === 'throttle') m.middle = (m.low + m.high) / 2;
      }
      this.controls.devices[this.id] = this.map;
      this.controls.padThrottle = null;
      this.controls.save();
    }
  }

  return Object.assign(Controls, { Setup, MODES, clamp, read, keep });
})();
