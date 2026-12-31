// How the grass leans: a field of damped springs that the wind pushes, kept in a texture that wraps round the camera. Culms of 0.4 m swing at
// about 2 Hz and stop in a few swings (measured on cereals and grasses: 1 to 3 Hz, a tenth to a quarter of critical damping).

@group(1) @binding(0) var before: texture_2d<f32>;                             // Lean, x and y [rad], and its rate [rad/s]
@group(1) @binding(1) var after: texture_storage_2d<rgba16float, write>;

const LEAN_SIDE = 128.0; // [m]
const SWING = 12.0;      // [rad/s]

// The air close over the canopy breaks up into gusts of a metre or some, which the wind carries along, on top of the wind map's
fn breath(p: vec2f) -> f32 { return waves(p / 3.1, 21u) * 0.55 + waves(p / 1.3, 22u) * 0.35; }

@compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(before));
  let cell = (vec2f(id.xy) + 0.5) / size * LEAN_SIDE;
  let world = globals.eye.xy + (fract((cell - globals.eye.xy) / LEAN_SIDE + 0.5) - 0.5) * LEAN_SIDE;
  let mean = globals.wind.xy;
  let wind = wind_at(world);
  let speed = length(wind);
  let gust = breath(world - mean * 0.8 * globals.clock.x);
  let across = vec2f(-wind.y, wind.x) * waves((world - mean * globals.clock.x) / 2.3, 23u);
  let u = wind * (1.0 + gust) + 0.4 * across;
  let push = u * length(u) * 0.030; // What drag over stiffness makes of 3 m/s: about 15 degrees
  let rest = push / (1.0 + length(push) / 1.1);
  var s = textureLoad(before, id.xy, 0);
  let steps = 4;
  let dt = min(globals.eye_moved.w, 0.1) / f32(steps);
  for (var i = 0; i < steps; i++) {
    let v = s.zw + dt * (SWING * SWING * (rest - s.xy) - 0.36 * SWING * s.zw);
    s = vec4f(s.xy + dt * v, v);
  }
  // Where the camera jumped to, the texture holds another place's lean: it settles within a second
  textureStore(after, id.xy, clamp(s, vec4f(-8.0), vec4f(8.0)));
}
