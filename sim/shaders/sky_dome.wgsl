// The sky with its clouds and the lit land all round the camera, for what mirrors it, and its light on surfaces.

@group(1) @binding(3) var dome_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var finer: texture_2d<f32>;
@group(1) @binding(5) var<storage, read_write> light_out: array<vec4f, 9>;

@group(1) @binding(6) var open_out: texture_storage_2d<rgba16float, write>; // An eighth of the side: without the mountains, as shading counts for itself how much sky they hide

// What stands on the ground in a direction, as far as 3 km: its luminance; w: 1 if anything does
fn land(dir: vec3f) -> vec4f {
  let eye = globals.eye.xyz;
  var before = 0.0;
  for (var i = 1; i <= 26; i++) {
    let t = 8.0 * (exp(0.232 * f32(i)) - 1.0);
    let p = eye + dir * t;
    if (max(abs(p.x), abs(p.y)) > LAYER_HALF[1] - 50.0) { break; }
    if (ground_at(p.xy) > p.z) {
      var a = before;
      var b = t;
      for (var k = 0; k < 5; k++) {
        let m = 0.5 * (a + b);
        let q = eye + dir * m;
        if (ground_at(q.xy) > q.z) { b = m; } else { a = m; }
      }
      let rel = dir * a;
      let at = eye.xy + rel.xy;
      let e = max(4.0, a * 0.02);
      let h = ground_at(at);
      let n = normalize(vec3f(h - ground_at(at + vec2f(e, 0.0)), h - ground_at(at + vec2f(0.0, e)), e));
      let light = sun_light(rel) * cloud_light(rel) * terrain_shadow(rel) * saturate(dot(n, globals.light.xyz)) + sky_irradiance(n);
      let air = clear_between(rel);
      return vec4f(ground_albedo(at) / PI * light * air + (1.0 - air) * sky_luminance(normalize(vec3f(dir.xy, abs(dir.z) + 0.1)), false), 1.0);
    }
    before = t;
  }
  return vec4f(0.0);
}

@compute @workgroup_size(8, 8) fn dome(@builtin(global_invocation_id) id: vec3u) { // Some rows a frame
  let pixel = id.xy + vec2u(0u, u32(cloudy.rows.x));
  let dir = oct_decode((vec2f(pixel) + 0.5) / vec2f(textureDimensions(dome_out)));
  let ahead = land(dir);
  let open = all(pixel % 8u == vec2u(4u));
  var c = sky_luminance(dir, false);
  if (dir.z > 0.0 && (open || ahead.w == 0.0)) {
    let seen = see_clouds(dir, 28, 0.5);
    let air = clear_between(dir * seen.mean);
    c = c * (seen.through + (1.0 - seen.through) * (1.0 - air)) + seen.light * air;
  } else if (dir.z <= 0.0) { // The land beyond: as bright as the sun, in the clouds' shade, and the sky make it
    let light = sun_light(vec3f(0.0)) * cloud_light(dir * 20.0) * terrain_shadow(vec3f(0.0)) * max(globals.light.z, 0.0) + sky_irradiance(vec3f(0.0, 0.0, 1.0));
    c = mix(c, EARTH_ALBEDO / PI * light, saturate(-dir.z * 12.0));
  }
  if (open) { textureStore(open_out, pixel / 8u, vec4f(min(c, vec3f(60000.0)), 1.0)); }
  textureStore(dome_out, pixel, vec4f(min(mix(c, ahead.rgb, ahead.w), vec3f(60000.0)), 1.0));
}

// Each mip from the one before, blurred on until it is what a surface mirrors whose roughness is the square of a fifth of the mip's number
@compute @workgroup_size(8, 8) fn blur(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(dome_out).x;
  let n = oct_decode((vec2f(id.xy) + 0.5) / f32(size));
  let width = array(0.012, 0.05, 0.25, 0.55, 0.9)[clamp(7u - firstLeadingBit(size), 0u, 4u)]; // For sizes from 128 down to 8
  let side = normalize(select(cross(n, vec3f(0.0, 0.0, 1.0)), vec3f(1.0, 0.0, 0.0), abs(n.z) > 0.99));
  let other = cross(n, side);
  var sum = vec3f(0.0);
  var weight = 0.0;
  for (var i = 0; i < 24; i++) {
    let r = sqrt((f32(i) + 0.5) / 24.0);
    let a = f32(i) * 2.39996;
    let w = exp(-2.0 * r * r);
    let d = normalize(n + 1.6 * width * r * (cos(a) * side + sin(a) * other));
    sum += w * textureSampleLevel(finer, samp, oct_encode(d), 0.0).rgb;
    weight += w;
  }
  textureStore(dome_out, id.xy, vec4f(sum / weight, 1.0));
}

// Irradiance as spherical harmonics to the second order (Ramamoorthi and Hanrahan 2001), the constants folded in; slowly, as clouds are redrawn in steps
fn work_out_around() -> Around {
  let l = globals.light.xyz;
  let side = normalize(vec3f(l.xy + vec2f(1e-4, 0.0), 0.0));
  let cross_ = vec3f(-side.y, side.x, 0.0);
  var sky = sky_luminance(vec3f(0.0, 0.0, 1.0), false);
  for (var i = 0; i < 4; i++) {
    let a = f32(i) * 1.5708 + 0.7854;
    sky += sky_luminance(normalize(side * cos(a) + cross_ * sin(a) + vec3f(0.0, 0.0, 0.7)), false);
  }
  sky /= 5.0;
  let h = globals.eye.w - globals.eye.z + globals.weather.y + 300.0;
  let sun = globals.light.w * SUN_COLOR * to_top(h, l.z) * over_edge(h, l.z);
  let open = 1.0 - 0.8 * globals.weather.x;
  return Around(sky, EARTH_ALBEDO * (sun * max(l.z, 0.0) * open / PI + sky), sun);
}

const HANDS = 64u; // Each sums a share of the texels
var<workgroup> sums: array<array<vec3f, 9>, HANDS>;
var<workgroup> wholes: array<f32, HANDS>;
@compute @workgroup_size(HANDS) fn light(@builtin(local_invocation_index) hand: u32) {
  var c = array<vec3f, 9>();
  let n = textureDimensions(finer).x;
  var whole = 0.0;
  for (var i = hand; i < n * n; i += HANDS) {
    let e = vec2f(f32(i % n), f32(i / n)) + 0.5;
    let d = oct_decode(e / f32(n));
    let p = abs(d.x) + abs(d.y) + abs(d.z);
    let w = p * p * p; // Solid angle of an octahedral texel, but for a constant
    let l = textureLoad(finer, vec2u(e), 0).rgb * w;
    whole += w;
    c[0] += l; c[1] += l * d.x; c[2] += l * d.y; c[3] += l * d.z; c[4] += l * d.x * d.y; c[5] += l * d.y * d.z;
    c[6] += l * (3.0 * d.z * d.z - 1.0); c[7] += l * d.x * d.z; c[8] += l * (d.x * d.x - d.y * d.y);
  }
  sums[hand] = c;
  wholes[hand] = whole;
  workgroupBarrier();
  if (hand > 0u) { return; }
  for (var k = 1u; k < HANDS; k++) {
    whole += wholes[k];
    for (var i = 0; i < 9; i++) { c[i] += sums[k][i]; }
  }
  let k = array(0.25, 0.5, 0.5, 0.5, 0.9375, 0.9375, 0.078125, 0.9375, 0.234375);
  let old = select(0.9, 0.0, globals.clock.y < 4.0 || cloudy.made.x == 1.0); // Noon's light must not linger once the hour has jumped
  let a = work_out_around();
  let also = array(a.sky.r, a.sky.g, a.sky.b, a.land.r, a.land.g, a.land.b, a.sun.r, a.sun.g, a.sun.b);
  for (var i = 0; i < 9; i++) { light_out[i] = vec4f(mix(c[i] * k[i] * 4.0 * PI / whole, light_out[i].rgb, old), also[i]); }
}

// How high the land stands in each direction, as the rise of a ray that just clears it before it is up among the clouds: under it none can be seen
@group(1) @binding(7) var<storage, read_write> skyline_out: array<f32, SKYLINE>;
@compute @workgroup_size(64) fn skyline(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + u32(cloudy.made.z);
  let a = (f32(i) / f32(SKYLINE) * 2.0 - 1.0) * PI;
  let eye = globals.eye.xyz;
  var most = -1.0;
  for (var i = 0; i < 64; i++) {
    let t = 30.0 * exp(0.072 * f32(i)); // To 2.8 km
    let p = eye.xy + t * vec2f(cos(a), sin(a));
    if (max(abs(p.x), abs(p.y)) > LAYER_HALF[1] - 10.0) { break; }
    most = max(most, (min(ground_at(p), cloudy.slab.x) - eye.z) / t);
  }
  skyline_out[i] = most;
}
