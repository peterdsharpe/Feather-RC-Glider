// A stand-in for the simulator's module (sim/app): the same methods, a glider that goes straight, and no picture. For tests of sim/page.
let wasm_bindgen = (function () {
  const NAMES = 'time hour x y z height above_launch altitude vx vy vz airspeed ground_speed alpha beta bank pitch heading load_factor energy_height energy_rate drag_loss_rate thrust_gain_rate cl cd cd_wing_profile cd_induced cd_tail cd_body lift_to_drag thrust stalled_left stalled_right throttle rpm voltage current power charge_used charge_left bending_share tip_left tip_right wind_x wind_y wind_z density phase distance'.split(' ');
  class Simulator {
    static async create(canvas, coming, most, level, small, tell) { const files = new Map(); for (const [name, file] of coming) { files.set(name, await file); await tell(files.size / coming.size); } if (window.standInFails === 'refused') throw 'picture: WebGPU: Validation Error'; if (window.standInFails === 'lost') { (await (await navigator.gpu.requestAdapter()).requestDevice()).lose(); await new Promise(() => {}); }; const g = canvas.getContext('2d'); if (window.standInFails !== 'blank') { g.fillStyle = '#48f'; g.fillRect(0, 0, canvas.width, canvas.height / 2); g.fillStyle = '#4a4'; g.fillRect(0, canvas.height / 2, canvas.width, canvas.height); } window.standIn = Object.assign(new Simulator(), { files, level, sticks: [0, 0, 0], drawn: 0, past: [] }); window.standIn.launch(1.8, 2.4, 0, 0); return window.standIn; }
    static telemetry_names() { return NAMES.join(' '); }
    launch(height, speed) { Object.assign(this, { s: { time: 0, y: 0, z: height }, speed, low: false }); }
    controls(...sticks) { this.sticks = sticks; }
    advance(dt) { const s = this.s; s.time += dt; if (s.z > 0.05) { s.y += this.speed * dt; s.z = Math.max(0.05, s.z - 0.2 * dt * (this.low ? 3 : 1)); } }
    rewind(dt) { this.s.time = Math.max(0, this.s.time - dt); return 0; }
    draw() { this.drawn++; }
    telemetry() {
      const s = this.s, down = s.z <= 0.05, v = down ? 0 : this.speed;
      const t = { ...s, height: s.z, above_launch: s.z - 1.8, altitude: 1350 + s.z, hour: 7, vy: v, vz: down ? 0 : -0.2, airspeed: v, ground_speed: v, load_factor: 1, energy_height: s.z, energy_rate: -0.2, drag_loss_rate: -0.2, cl: 0.7, cd: 0.055, lift_to_drag: 12.7, density: 1.07, charge_left: 1, phase: down ? 2 : 1, distance: s.y };
      return Float32Array.from(NAMES, k => t[k] || 0);
    }
    weather() { return '{"hour": 10, "day": 196, "wind_speed": 0, "wind_from": 240}'; }
    weather_fields() { return JSON.stringify([{ name: 'hour', label: 'Time of day', unit: 'h', min: 4, max: 21, step: 0.25, help: '' }, { name: 'wind_speed', label: 'Wind', unit: 'm/s', min: 0, max: 8, step: 0.1, help: 'The mean wind.' }]); }
    weather_presets() { return JSON.stringify([['Dawn calm', { hour: 5.5, wind_speed: 0.2 }, 'The air stands.']]); }
    listener() { return new Float32Array(9); }
    hold_pace(own) { this.own = own; }
    lift_near() { return []; }
    wait_for_lift() { return []; }
    due() { return true; }
    pace() { return JSON.stringify({ level: 'high', width: 1200, height: 700, rate: 60, slow: !!this.slow, lost: !!this.lost }); }
    span() { return new Float32Array([-1, 5, 9, 1, 5, 9]); }
    forces() { return JSON.stringify({ lifts: [0.68, -0.02, 0], drags: [0.03, 0.02, 0.003, 0.002], thrust: 0, weight: 0.66, margin: 0.16, curtain: 0.2, wall: [-5, 5, 'rgb(8 29 110) 0.0%, rgb(127 34 4) 100.0%'] }); }
    set_forces(...what) { this.forced = what; }
    air_at_hand() { return new Float32Array([0, -0.5, 0.1]); }
    flown() { return Float32Array.from(this.sticks); }
    damage() { return ''; }
    close() { this.closed = true; }
    free() { this.freed = this.closed; }
  }
  for (const k of ['set_weather', 'set_view', 'hold', 'set_help', 'set_speed', 'worked', 'show', 'mark', 'resize', 'look']) Simulator.prototype[k] = () => {};
  return Object.assign(async () => {}, { Simulator });
})();
