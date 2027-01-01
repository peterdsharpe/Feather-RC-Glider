// What a lens and a shutter do: things out of focus as discs, moving things drawn out along their way.

@group(1) @binding(0) var picture: texture_2d<f32>;
@group(1) @binding(1) var motion: texture_2d<f32>;
@group(1) @binding(2) var depth: texture_depth_2d;

const SHUTTER = 0.0028; // 1/360 s

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

fn pixel_of(uv: vec2f) -> vec2i { return clamp(vec2i(uv * globals.size.xy), vec2i(0), vec2i(globals.size.xy) - 1); }
fn far_at(uv: vec2f) -> f32 { return globals.lens.z / max(textureLoad(depth, pixel_of(uv), 0), 1e-7); }
// Radius of the disc that a point at a distance becomes [px of the canvas]
fn disc(z: f32) -> f32 { return min(0.5 * globals.picture.w * abs(1.0 / globals.focus.x - 1.0 / z) * globals.out_size.y / (2.0 * globals.lens.x), 24.0); }

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let here = textureSampleLevel(picture, samp_point, v.uv, 0.0).rgb;
  let noise = noise_at(vec2u(v.position.xy));
  if (globals.picture.w > 0.0) {
    let z = far_at(v.uv);
    let own = disc(z);
    // As far as this place's own disc, or that of something nearer whose light falls here: looks spread wider would mostly miss, and leave grain
    var most = own;
    for (var k = 0; k < 8; k++) {
      let far = vec2f(24.0, 10.0)[k & 1] * globals.out_size.y / 1440.0;
      let a = (f32(k) + noise.y) * 0.785398;
      let zs = far_at(v.uv + far * vec2f(cos(a), sin(a)) * globals.out_size.zw);
      if (zs < z) { most = max(most, disc(zs)); }
    }
    if (most < 0.5) { return vec4f(here, 1.0); }
    let taps = clamp(i32(4.0 * most) + 3, 8, 24);
    var sum = here;
    var weight = 1.0;
    for (var k = 0; k < taps; k++) {
      let a = f32(k) * 2.39996323 + noise.x * 6.2832;
      let r = sqrt((f32(k) + 0.5) / f32(taps)) * most;
      let uv = v.uv + r * vec2f(cos(a), sin(a)) * globals.out_size.zw;
      let zs = far_at(uv);
      // What lies behind spreads no further than this place's own disc: the sharp edge in front of it stays clean
      let theirs = select(disc(zs), min(disc(zs), own), zs > z);
      let w = saturate(theirs - r + 0.5) / max(theirs * theirs * 0.1, 1.0);
      sum += textureSampleLevel(picture, samp, uv, 0.0).rgb * w;
      weight += w;
    }
    return vec4f(sum / weight, 1.0);
  }
  // The quickest motion near by, so that a moving thing blurs over its own edge too
  var shift = vec2f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let uv = v.uv + (vec2f(vec2i(x, y)) + noise.xy - 0.5) * 3.0 * globals.out_size.zw;
    let m = textureLoad(motion, pixel_of(uv), 0).xy;
    if (dot(m, m) > dot(shift, shift)) { shift = m; }
  } }
  let trail = shift * min(SHUTTER / max(globals.eye_moved.w, 1e-3), 1.0);
  let long = length(trail * globals.out_size.xy);
  if (long < 0.75 || globals.picture.y > 0.5) { return vec4f(here, 1.0); }
  let n = clamp(i32(long * 0.7), 2, 12);
  var sum = here;
  for (var k = 0; k < n; k++) { sum += textureSampleLevel(picture, samp, v.uv + trail * ((f32(k) + noise.z) / f32(n) - 0.5), 0.0).rgb; }
  return vec4f(sum / f32(n + 1), 1.0);
}
