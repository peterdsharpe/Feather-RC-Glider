// The mountains' shadow: for each place, under what height the sun's disc is all behind the land, and over what height it is all clear; and the
// share of the sky that the ground sees there.
@group(1) @binding(0) var coarse: texture_2d_array<f32>; // Heights of the squares of 3, 12 and 49 km about the origin
@group(1) @binding(1) var shade: texture_storage_2d_array<rgba16float, write>;
@group(1) @binding(2) var sky: texture_storage_2d<rgba8unorm, write>;

const HALF = vec3f(3072.0, 12288.0, 49152.0);
const SUN_RADIUS = 0.00465; // Of its disc [rad]

// Height of the land at a place, the mean over about `width` metres
fn land(p: vec2f, width: f32) -> f32 {
  let far = max(abs(p.x), abs(p.y));
  var k = 2;
  if (far < HALF.x * 0.98) { k = 0; } else if (far < HALF.y * 0.99) { k = 1; }
  let texel = 2.0 * HALF[k] / 1536.0;
  return textureSampleLevel(coarse, samp, p / (2.0 * HALF[k]) + 0.5, k, max(log2(width / texel), 0.0)).x;
}

@compute @workgroup_size(8, 8) fn sun(@builtin(global_invocation_id) id: vec3u) { shadow_at(id); }
// One slice of SLICES, by the frame's number
@compute @workgroup_size(8, 8) fn some(@builtin(global_invocation_id) id: vec3u) {
  let rows = (textureDimensions(shade).y / 8u + 15u) / 16u * 8u;
  shadow_at(id + vec3u(0u, (u32(globals.clock.y) % 16u) * rows, 0u));
}
fn shadow_at(id: vec3u) {
  let side = textureDimensions(shade).x;
  if (id.x >= side || id.y >= side) { return; }
  let half = select(HALF.x, HALF.z, id.z == 1u);
  let cell = 2.0 * half / f32(side);
  let p = (vec2f(id.xy) + 0.5) * cell - half;
  let l = globals.light.xyz;
  let flat_ = max(length(l.xy), 1e-4);
  let toward = l.xy / flat_;
  let up = atan2(l.z, flat_);
  let slope = vec2f(tan(max(up + SUN_RADIUS, -0.2)), tan(max(up - SUN_RADIUS, -0.2)));
  var top = vec2f(-1000.0);
  var t = max(cell, 6.0);
  while (t < 40000.0) {
    let h = land(p + toward * t, t * 0.02);
    // The ray may graze the ground only once it has left the cell it starts from
    top = max(top, vec2f(h) - slope * t);
    t += max(t * 0.045, 5.0);
    if (max(top.x, top.y) + slope.y * t > 2400.0) { break; } // Over the highest summit
  }
  textureStore(shade, id.xy, id.z, vec4f(top, 0.0, 0.0));
}

// How far the land about a place stands over it, over a ring's radius: 0.5 on a plane, more in a gully or a hollow, less on a crest
fn hollow(p: vec2f, z: f32, r: f32) -> f32 {
  var sum = 0.0;
  var rise = 0.0;
  for (var k = 0; k < 4; k++) {
    let a = (f32(k) + 0.25) * PI / 4.0;
    let d = r * vec2f(cos(a), sin(a));
    let up = land(p + d, r * 0.4);
    let down = land(p - d, r * 0.4);
    sum += up + down;
    rise = max(rise, abs(up - down) / (2.0 * r));
  }
  return saturate(0.5 + (sum / 8.0 - z) / (r * sqrt(1.0 + rise * rise)));
}

// Over flat ground a horizon at h all around leaves cos(h)^2 of the sky's light. And the hollows of some 7 m and of some 25 m
@compute @workgroup_size(8, 8) fn open(@builtin(global_invocation_id) id: vec3u) {
  let side = textureDimensions(sky).x;
  if (id.x >= side || id.y >= side) { return; }
  let p = (vec2f(id.xy) + 0.5) * 2.0 * HALF.x / f32(side) - HALF.x;
  let z = land(p, 1.0);
  var sum = 0.0;
  for (var k = 0; k < 12; k++) {
    let a = (f32(k) + 0.5) * PI / 6.0;
    let d = vec2f(cos(a), sin(a));
    var steepest = 0.0;
    for (var t = 8.0; t < 9000.0; t *= 1.25) { steepest = max(steepest, (land(p + d * t, t * 0.2) - z) / t); }
    sum += 1.0 / (1.0 + steepest * steepest);
  }
  textureStore(sky, id.xy, vec4f(sum / 12.0, hollow(p, z, 7.0), hollow(p, land(p, 8.0), 25.0), 1.0));
}
