// What a pilot would hear, made by Web Audio from noise and tones: no recordings. Everything of the airplane goes through a delay of
// its distance over the speed of sound, which brings the Doppler shift with it.
'use strict';
(window.FeatherParts = window.FeatherParts || {}).Sound = (function () {
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v)), C = 340;
  const rnd = (a, b) => a + Math.random() * (b - a);

  class Sound {
    constructor() { this.on = this.wanted = false; this.vario = true; this.volume = 0.8; }

    // A browser that has seen no click or key yet lets it wait for one: then asked again
    async start() {
      if (!this.ctx) this.build();
      this.wanted = true;
      await this.ctx.resume();
      if (!this.wanted || !this.ctx) return;
      this.on = true;
      this.master.gain.setTargetAtTime(this.volume, this.ctx.currentTime, 0.1);
    }
    stop() {
      this.on = this.wanted = false;
      if (!this.ctx) return;
      this.master.gain.setTargetAtTime(0, this.ctx.currentTime, 0.03);
      setTimeout(() => { if (!this.on && this.ctx) this.ctx.suspend(); }, 250);
    }
    close() { if (this.ctx) this.ctx.close(); this.ctx = null; this.on = this.wanted = false; }

    build() {
      const x = this.ctx = new AudioContext({ latencyHint: 'interactive' });
      const gain = (v, to) => { const g = x.createGain(); g.gain.value = v; if (to) g.connect(to); return g; };
      const filter = (type, f, q, to) => { const b = x.createBiquadFilter(); b.type = type; b.frequency.value = f; b.Q.value = q; b.connect(to); return b; };
      const limit = x.createDynamicsCompressor();
      limit.threshold.value = -10; limit.connect(x.destination);
      this.master = gain(0, limit);
      // Noise: white, and with less of the high (each octave as strong as the next)
      const white = x.createBuffer(1, 5 * x.sampleRate, x.sampleRate), pink = x.createBuffer(1, 7 * x.sampleRate, x.sampleRate);
      const w = white.getChannelData(0), p = pink.getChannelData(0);
      for (let k = 0; k < w.length; k++) w[k] = 2 * Math.random() - 1;
      for (let k = 0, a = 0, b = 0, c = 0; k < p.length; k++) { const n = 2 * Math.random() - 1; a = 0.99765 * a + n * 0.099046; b = 0.963 * b + n * 0.2965164; c = 0.57 * c + n * 1.0526913; p[k] = 0.2 * (a + b + c + n * 0.1848); }
      const loop = (buffer, to, rate = 1) => { const s = x.createBufferSource(); s.buffer = buffer; s.loop = true; s.playbackRate.value = rate; s.connect(to); s.start(0, Math.random() * buffer.duration); return s; };
      this.white = white;

      // The valley answers: two seconds of fading noise between the cliffs
      const echo = x.createBuffer(2, 2.6 * x.sampleRate, x.sampleRate);
      for (let ch = 0; ch < 2; ch++) { const e = echo.getChannelData(ch); let low = 0; for (let k = 0; k < e.length; k++) { const t = k / x.sampleRate; low += 0.25 * ((2 * Math.random() - 1) - low); e[k] = low * Math.exp(-t / 0.6) * (t < 0.12 ? 0.15 : 1); } }
      this.valley = x.createConvolver(); this.valley.buffer = echo; this.valley.connect(gain(0.5, this.master));

      // The airplane's own bus
      this.pan = x.createStereoPanner(); this.pan.connect(this.master);
      this.far = filter('lowpass', 16000, 0.3, this.pan); // The air swallows the high notes over a distance
      this.delay = x.createDelay(4); this.delay.connect(this.far);
      this.craft = gain(1, this.delay);
      // Air over the wing: a hiss about a pitch that goes with the speed; separated flow rumbles lower
      this.hiss = gain(0, this.craft); this.hissAt = filter('bandpass', 900, 0.7, this.hiss); loop(white, this.hissAt);
      this.rumble = gain(0, this.craft); this.rumbleAt = filter('bandpass', 160, 0.9, this.rumble); loop(pink, this.rumbleAt);
      // The film between the ribs flutters: noise in bursts, some 38 a second
      this.film = gain(0, this.craft); const shake = gain(0.5, this.film); this.flap = x.createOscillator(); this.flap.type = 'triangle'; this.flap.frequency.value = 38; this.flap.connect(shake.gain); this.flap.start(); loop(white, filter('bandpass', 2300, 0.8, shake));
      // Propeller: two blades, their passing and its harmonics, and the noise they shed; the motor: its magnets over its teeth
      this.prop = gain(0, this.craft); const soft = filter('lowpass', 1800, 0.4, this.prop);
      this.blades = x.createOscillator(); this.blades.setPeriodicWave(x.createPeriodicWave(new Float32Array(9), new Float32Array([0, 1, 0.62, 0.4, 0.3, 0.2, 0.15, 0.1, 0.07]))); this.blades.connect(soft); this.blades.start();
      this.shed = gain(0, this.craft); this.shedAt = filter('bandpass', 1500, 0.6, this.shed); loop(white, this.shedAt);
      this.whine = gain(0, this.craft); this.magnets = x.createOscillator(); this.magnets.type = 'triangle'; this.magnets.connect(this.whine); this.magnets.start();

      // The listener's own: wind in the ears, and in the grass
      this.ears = gain(0, this.master); this.earsAt = filter('lowpass', 260, 0.5, this.ears); loop(pink, this.earsAt, 0.8);
      this.grass = gain(0, this.master); loop(white, filter('highpass', 2600, 0.3, filter('lowpass', 7500, 0.3, this.grass)));
      // Crickets of the meadow, by day in summer
      this.crickets = gain(0, this.master); const chirp = gain(0.5, this.crickets), beat = x.createOscillator(); beat.frequency.value = 17; beat.type = 'square'; beat.connect(chirp.gain); beat.start(); loop(white, filter('bandpass', 7200, 14, chirp));

      // The variometer: a tone that beeps in lift and drones in strong sink
      this.beeps = gain(0, this.master); this.tone = x.createOscillator(); this.tone.type = 'triangle'; this.tone.connect(this.beeps); this.tone.start();
      this.nextBeep = this.nextBell = this.nextBird = 0;
    }

    // One struck bell of a cow: the partials of a bent sheet of steel
    bell(at, f, loud, pan) {
      const x = this.ctx, out = x.createGain(), side = x.createStereoPanner();
      side.pan.value = pan; out.gain.value = loud; out.connect(side); side.connect(this.master); side.connect(this.valley);
      for (const [r, a, t] of [[1, 1, 0.5], [1.48, 0.6, 0.35], [2.09, 0.55, 0.3], [2.71, 0.3, 0.2], [3.92, 0.22, 0.12]]) {
        const o = x.createOscillator(), g = x.createGain();
        o.frequency.value = f * r; g.gain.setValueAtTime(0, at); g.gain.linearRampToValueAtTime(a * 0.3, at + 0.003); g.gain.exponentialRampToValueAtTime(1e-4, at + t);
        o.connect(g); g.connect(out); o.start(at); o.stop(at + t + 0.05);
      }
    }
    // A bird's phrase: short whistles that sweep
    bird(at, loud, pan) {
      const x = this.ctx, out = x.createGain(), side = x.createStereoPanner(), base = rnd(2600, 4600), n = 2 + Math.floor(rnd(0, 7)), gap = rnd(0.07, 0.19), sweep = rnd(-0.3, 0.35);
      side.pan.value = pan; out.gain.value = loud; out.connect(side); side.connect(this.master); side.connect(this.valley);
      for (let k = 0; k < n; k++) {
        const t = at + k * gap, o = x.createOscillator(), g = x.createGain(), f = base * rnd(0.9, 1.12), long = gap * rnd(0.45, 0.85);
        o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(f * (1 + sweep), t + long);
        g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(0.25, t + 0.012); g.gain.linearRampToValueAtTime(0, t + long);
        o.connect(g); g.connect(out); o.start(t); o.stop(t + long + 0.02);
      }
    }
    // A knock: the airplane on the grass, or balsa that breaks
    knock(kind, loud = 1) {
      if (!this.on) return;
      const x = this.ctx, at = x.currentTime;
      const burst = (f, q, long, a, when = 0) => { const s = x.createBufferSource(), b = x.createBiquadFilter(), g = x.createGain(); s.buffer = this.white; b.type = 'bandpass'; b.frequency.value = f; b.Q.value = q; g.gain.setValueAtTime(a * loud, at + when); g.gain.exponentialRampToValueAtTime(1e-4, at + when + long); s.connect(b); b.connect(g); g.connect(this.craft); s.start(at + when, Math.random() * 4); s.stop(at + when + long); };
      if (kind === 'crack') { for (const [when, a] of [[0, 1], [0.018, 0.7], [0.05, 0.4]]) burst(rnd(1400, 2600), 1.4, 0.07, 2.4 * a, when); burst(320, 1.2, 0.2, 1.6); }
      else { burst(140, 1, 0.16, 1.5); burst(3200, 0.5, 0.35, 0.5, 0.01); } // The pod, then the grass along it
    }

    // `t`: the flight's moment; `ear`: { x, y, z, vx, vy, vz, right: [x, y, z] }; `view`; `running`: time passes
    update(t, ear, view, running) {
      if (!this.on) return;
      const x = this.ctx, now = x.currentTime, to = (param, v, slow = 0.06) => param.setTargetAtTime(v, now, slow);
      const d = [t.x - ear.x, t.y - ear.y, t.z - ear.z], far = Math.hypot(...d), aboard = view === 'onboard', live = running ? 1 : 0;
      const near = 1 / Math.max(0.9, far); // Pressure falls as the distance
      to(this.delay.delayTime, clamp(far / C, 0, 3.9), 0.08);
      to(this.pan.pan, far > 0.3 ? clamp((d[0] * ear.right[0] + d[1] * ear.right[1] + d[2] * ear.right[2]) / far, -1, 1) * 0.85 : 0);
      to(this.far.frequency, clamp(16000 / (1 + far / 60), 1500, 16000));
      const V = t.phase === 1 ? t.airspeed : 0, stalled = clamp(t.stalled_left + t.stalled_right - 0.7, 0, 1), over = clamp(t.alpha / 9, 0, 2);
      to(this.hiss.gain, live * near * 0.03 * V ** 2.2 * (1 + 0.4 * over)); to(this.hissAt.frequency, 320 + 330 * V);
      to(this.rumble.gain, live * near * (0.02 + 0.5 * stalled) * V * 0.35); to(this.rumbleAt.frequency, 70 + 38 * V);
      to(this.film.gain, live * near * clamp(0.0016 * V ** 2.4 * (0.25 + stalled + clamp(V - 3.6, 0, 3)), 0, 0.6)); to(this.flap.frequency, 24 + 5 * V);
      const n = Math.max(0, t.rpm) / 60, r = Math.max(0, t.rpm) / 6000, load = clamp(t.thrust / 0.4, 0, 1.5);
      to(this.blades.frequency, Math.max(1, 2 * n), 0.03); to(this.prop.gain, live * near * 0.5 * r ** 2.4 * (0.4 + load));
      to(this.shedAt.frequency, 500 + 1500 * r); to(this.shed.gain, live * near * 0.28 * r ** 2.6 * (0.3 + load));
      to(this.magnets.frequency, clamp(7 * n, 1, 9000), 0.03); to(this.whine.gain, live * near * 0.05 * Math.min(1, r) * (0.4 + load));

      const riding = view === 'pilot' ? 0 : aboard ? 0.55 : 0.25, high = Math.max(0, ear.z - (t.z - t.height));
      const breeze = Math.hypot(t.wind_x - riding * ear.vx, t.wind_y - riding * ear.vy, t.wind_z) * (view === 'pilot' ? 0.75 : 1), gust = 0.75 + 0.25 * Math.sin(now * 0.7) + 0.2 * Math.sin(now * 1.9 + 1);
      to(this.ears.gain, live * clamp(0.016 * breeze ** 1.8 * gust, 0, 0.8), 0.25); to(this.earsAt.frequency, 140 + 60 * breeze, 0.25);
      to(this.grass.gain, live * clamp(0.0035 * Math.hypot(t.wind_x, t.wind_y) ** 1.6 * gust, 0, 0.12) / (1 + high / 6), 0.25);
      const hour = t.hour, sunny = clamp(Math.min(hour - 9, 20 - hour), 0, 1);
      to(this.crickets.gain, live * 0.018 * sunny / (1 + high / 9), 0.5);

      if (!running) { to(this.beeps.gain, 0, 0.02); return; }
      const v = t.vario;
      if (this.vario && t.phase === 1 && v > 0.04) { // Higher and quicker the stronger the climb
        if (now >= this.nextBeep) {
          const every = 0.62 / (1 + 2.6 * Math.min(v, 2)), f = 520 * 2 ** Math.min(v * 0.9, 1.9);
          this.tone.frequency.setValueAtTime(f, now); this.tone.frequency.linearRampToValueAtTime(f * 1.05, now + every / 2);
          this.beeps.gain.cancelScheduledValues(now); this.beeps.gain.setValueAtTime(0, now); this.beeps.gain.linearRampToValueAtTime(0.07, now + 0.012); this.beeps.gain.setValueAtTime(0.07, now + 0.5 * every); this.beeps.gain.linearRampToValueAtTime(0, now + 0.5 * every + 0.02);
          this.nextBeep = now + every;
        }
      } else if (this.vario && t.phase === 1 && v < -0.6) { to(this.tone.frequency, 330 + 120 * Math.max(v, -2)); to(this.beeps.gain, 0.03, 0.05); this.nextBeep = 0; }
      else if (now > this.nextBeep) to(this.beeps.gain, 0, 0.03);

      if (now > this.nextBell) { // A herd down the valley: each cow has her own bell
        const n = 1 + Math.floor(rnd(0, 4)), f = [523, 610, 688, 742, 851][Math.floor(rnd(0, 5))];
        for (let k = 0, at = now + 0.05; k < n; k++, at += rnd(0.22, 0.7)) this.bell(at, f * rnd(0.997, 1.003), rnd(0.012, 0.045), rnd(-0.9, 0.4));
        this.nextBell = now + rnd(0.5, hour > 5 && hour < 21 ? 4 : 14);
      }
      if (now > this.nextBird) {
        const dawn = Math.exp(-(((hour - 5.6) / 1.5) ** 2)), dusk = 0.6 * Math.exp(-(((hour - 20.3) / 1) ** 2)), day = hour > 5 && hour < 20.5 ? 0.12 : 0;
        const busy = Math.min(1, dawn + dusk + day);
        if (busy > 0.02) this.bird(now + 0.05, rnd(0.02, 0.09) * (0.4 + busy) / (1 + high / 80), rnd(-1, 1));
        this.nextBird = now + rnd(0.2, 1) / Math.max(0.06, busy);
      }
    }
  }
  return Sound;
})();
