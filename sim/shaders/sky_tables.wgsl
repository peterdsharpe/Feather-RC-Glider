// The clear air's tables (Hillaire 2020): what it lets through toward the top, light scattered more than once, the sky round the camera, and the
// air between the camera and what it sees.

@group(1) @binding(0) var multiple_lut: texture_2d<f32>; // Light scattered twice and more, over height and the light's zenith angle, of 1 klx
@group(1) @binding(1) var flat_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(2) var deep_out: texture_storage_3d<rgba16float, write>;

// Along a straight ray from height h0 with a rise of `up` a metre: the height at t, the planet's curve in it
fn height_on(h0: f32, up: f32, t: f32) -> f32 { return h0 + up * t + t * t * (1.0 - up * up) / (2.0 * (PLANET + h0)); }
// Where such a ray leaves the air, or meets the planet (then y is 1)
fn ray_end(h0: f32, up: f32) -> vec2f {
  let r = PLANET + h0;
  let b = r * up;
  let bottom = b * b - (h0 - GROUND) * (r + PLANET + GROUND);
  if (up < 0.0 && bottom > 0.0) { return vec2f(max((h0 - GROUND) * (r + PLANET + GROUND) / (-b + sqrt(bottom)), 0.0), 1.0); }
  return vec2f(-b + sqrt(max(b * b + (TOP - h0) * (r + PLANET + TOP), 0.0)), 0.0);
}

@compute @workgroup_size(8, 8) fn transmittance(@builtin(global_invocation_id) id: vec3u) {
  let x = vec2f(id.xy) / vec2f(255.0, 63.0);
  let bottom = PLANET + GROUND;
  let top = PLANET + TOP;
  let H = sqrt(top * top - bottom * bottom);
  let rho = H * x.y;
  let r = sqrt(rho * rho + bottom * bottom);
  let d = top - r + x.x * (rho + H - (top - r));
  let mu = select((H * H - rho * rho - d * d) / (2.0 * r * d), 1.0, d < 1.0);
  let h = r - PLANET;
  var depth = vec3f(0.0);
  for (var i = 0; i < 64; i++) {
    let a = f32(i) / 64.0;
    let b = f32(i + 1) / 64.0;
    let t = 0.5 * (a * a + b * b) * d;
    depth += extinction(air_at(height_on(h, mu, t))) * (b * b - a * a) * d;
  }
  textureStore(flat_out, id.xy, vec4f(exp(-depth), 1.0));
}

fn multiple_uv(h: f32, mu: f32) -> vec2f {
  return vec2f(0.5 + 0.5 * sign(mu) * sqrt(abs(mu)), sqrt(saturate((h - GROUND) / (TOP - GROUND)))) * 31.0 / 32.0 + 0.5 / 32.0;
}
fn multiple(h: f32, mu: f32) -> vec3f { return textureSampleLevel(multiple_lut, samp, multiple_uv(h, mu), 0.0).rgb; }

@compute @workgroup_size(8, 8) fn scatter_again(@builtin(global_invocation_id) id: vec3u) {
  let x = vec2f(id.xy) / 31.0;
  let u = x.x * 2.0 - 1.0;
  let mu = u * abs(u);
  let h = GROUND + 1.0 + (TOP - GROUND - 2.0) * x.y * x.y;
  let light = vec3f(sqrt(max(1.0 - mu * mu, 0.0)), 0.0, mu);
  var once = vec3f(0.0);  // Of light scattered twice, from all round
  var share = vec3f(0.0); // Of what one more scattering hands on
  for (var i = 0; i < 64; i++) {
    let z = 1.0 - (f32(i) + 0.5) / 32.0;
    let a = f32(i) * 2.39996;
    let dir = vec3f(sqrt(1.0 - z * z) * vec2f(cos(a), sin(a)), z);
    let end = ray_end(h, dir.z);
    var through = vec3f(1.0);
    var before = 0.0;
    for (var k = 1; k <= 24; k++) {
      let s = f32(k) / 24.0;
      let t = end.x * s * s;
      let at = 0.5 * (before + t);
      let hs = height_on(h, dir.z, at);
      let air = air_at(hs);
      let e = extinction(air);
      let gives = air.rayleigh + air.aerosol * AEROSOL_ALBEDO;
      let step = exp(-e * (t - before));
      let part = gives * (1.0 - step) / max(e, vec3f(1e-12)) * through;
      let sun = (dot(dir, light) * at + (PLANET + h) * mu) / (PLANET + hs);
      once += part * to_top(hs, sun) * over_edge(hs, sun) / (4.0 * PI);
      share += part;
      through *= step;
      before = t;
    }
    if (end.y > 0.0) {
      let sun = (dot(dir, light) * end.x + (PLANET + h) * mu) / (PLANET + GROUND);
      once += through * EARTH_ALBEDO / PI * max(sun, 0.0) * to_top(GROUND, sun) * over_edge(GROUND, sun);
    }
  }
  textureStore(flat_out, id.xy, vec4f(once / 64.0 / (1.0 - share / 64.0), 1.0));
}

// What the air at a place sends toward the camera from one light [kcd/m^2 per m of air]
fn source(air: Air, mist: f32, hs: f32, c: f32, mu: f32, power: f32, lit: f32, around: vec3f) -> vec3f {
  let sun = power * SUN_COLOR * to_top(hs, mu) * over_edge(hs, mu) * lit;
  let first = sun * (air.rayleigh * rayleigh_phase(c) + air.aerosol * AEROSOL_ALBEDO * aerosol_phase(c) + mist * droplet_phase(c, 0.3));
  return first + around * (air.rayleigh + air.aerosol * AEROSOL_ALBEDO + mist);
}
// The share of the sun that the mist above lets through, and of the light round about that comes in under the clouds
fn through_mist(z: f32, mu: f32) -> f32 { return exp(-mist_strength() * mist_above(z) * 0.5 / max(mu, 0.05)); } // Half: what is scattered forward goes on
fn under_clouds(z: f32) -> f32 { return 1.0 - 0.75 * globals.weather.x * globals.weather.x * smoothstep(200.0, -200.0, z - globals.weather.y); }

@compute @workgroup_size(8, 8) fn sky_view(@builtin(global_invocation_id) id: vec3u, @builtin(num_workgroups) groups: vec3u) {
  // A quarter of the rows a frame, unless all are asked for
  let pixel = id.xy + vec2u(0u, select(0u, u32(globals.clock.y) / select(1u, 4u, globals.picture.x == 0.0) % 4u * 48u, groups.y < 24u));
  let dir = sky_view_dir((vec2f(pixel) + 0.5) / vec2f(textureDimensions(flat_out)));
  let h = max(globals.eye.w, GROUND + 2.0);
  let end = ray_end(h, dir.z);
  let light = globals.light.xyz;
  let night = globals.sun.z < -0.02;
  var c = vec3f(0.0);
  var through = vec3f(1.0);
  var before = 0.0;
  for (var k = 1; k <= 56; k++) {
    let s = f32(k) / 56.0;
    let t = end.x * s * s * s;
    let at = 0.5 * (before + t);
    let hs = height_on(h, dir.z, at);
    let z = globals.eye.z + hs - h;
    let air = air_at(hs);
    let mist = mist_strength() * mist_profile(z);
    let e = extinction(air) + mist;
    let near = at < 40000.0 && z < 6000.0;
    var lit = through_mist(z, light.z);
    if (near) { // The clouds by half: this table is too coarse for their shafts, which would show as smudges
      lit *= mix(1.0, cloud_light(dir * at), 0.5) * terrain_shadow(dir * at); }
    let mu = (dot(dir, light) * at + (PLANET + h) * light.z) / (PLANET + hs);
    var s_ = source(air, mist, hs, dot(dir, light), mu, globals.light.w, lit, globals.light.w * SUN_COLOR * multiple(hs, mu) * under_clouds(z));
    if (night && globals.light.w != globals.sun.w) { // The sun's last light, on top of the moon's
      let low = (dot(dir, globals.sun.xyz) * at + (PLANET + h) * globals.sun.z) / (PLANET + hs);
      s_ += source(air, mist, hs, dot(dir, globals.sun.xyz), low, globals.sun.w, 1.0, globals.sun.w * SUN_COLOR * multiple(hs, low) * under_clouds(z));
    }
    let step = exp(-e * (t - before));
    c += through * s_ * (1.0 - step) / max(e, vec3f(1e-12));
    through *= step;
    before = t;
  }
  if (end.y > 0.0) {
    let up = max(light.z, 0.0);
    c += through * EARTH_ALBEDO * (globals.light.w * SUN_COLOR * to_top(GROUND, light.z) * up / PI + PI * multiple(GROUND, light.z) * globals.light.w * SUN_COLOR / PI);
  } else { // The air's own glow and the light of stars too faint to see: 22 magnitudes a square second of arc, more toward the horizon
    c += through * night_gain() * vec3f(1.5e-7, 1.7e-7, 1.6e-7) * (1.0 + 1.5 * pow(1.0 - saturate(dir.z), 4.0));
  }
  textureStore(flat_out, pixel, vec4f(min(c, vec3f(60000.0)), 1.0));
}

// Under the picture's own rays, slice by slice
@compute @workgroup_size(8, 8) fn aerial(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(deep_out);
  let dir = ray_of((vec2f(id.xy) + 0.5) / vec2f(size.xy));
  let light = globals.light.xyz;
  let c = dot(dir, light);
  let ground = globals.eye.z - 200.0; // No air is lit deep under the meadow: rays that go there meet the land first
  let around = max(sky_light[0].rgb, vec3f(0.0)) / PI;
  var sum = vec3f(0.0);
  var through = vec3f(1.0);
  var clear = 1.0;
  var before = 0.0;
  for (var k = 0u; k < size.z; k++) {
    let t = aerial_distance((f32(k) + 0.5) / f32(size.z));
    let at = 0.5 * (before + t);
    let hs = height_on(globals.eye.w, dir.z, at);
    let z = globals.eye.z + dir.z * at;
    let air = air_at(max(hs, GROUND - 200.0));
    var mist = mist_strength() * mist_profile(z);
    if (mist > 1e-6) { mist *= mist_patches(globals.eye.xyz + dir * at); }
    let e = extinction(air) + mist;
    let lit = through_mist(z, light.z) * cloud_light(dir * at) * terrain_shadow(dir * at);
    let s = source(air, mist, hs, c, light.z, globals.light.w, lit, around);
    let step = exp(-e * (t - before));
    sum += through * s * (1.0 - step) / max(e, vec3f(1e-12));
    through *= step;
    clear *= exp(-mist * (t - before));
    before = t;
    textureStore(deep_out, vec3u(id.xy, k), vec4f(min(sum, vec3f(60000.0)), clear));
  }
}

// It lies in banks that drift
fn mist_patches(p: vec3f) -> f32 {
  let drift = vec3f(globals.wind.xy * 0.4, 0.15) * globals.clock.x;
  let a = textureSampleLevel(noise, samp_repeat, (p - drift) / vec3f(900.0, 900.0, 300.0), 0.0);
  let b = textureSampleLevel(noise, samp_repeat, (p - drift * 1.5) / vec3f(170.0, 170.0, 70.0), 0.0);
  return 0.3 + 1.4 * smoothstep(0.25, 0.75, a.a * 0.7 + b.a * 0.3);
}
@group(1) @binding(3) var noise: texture_3d<f32>;
