// The clouds: how dense they are at a place, and what a ray sees of them.
//
// Cumulus are domes over flat bases: clouds_map.wgsl draws how high each reaches into a map over the land. Here noise makes
// puffs of the domes, and light goes through them. From a cover of half the sky on, a sheet grows between them.

struct Clouds {
  drift: vec4f,  // How far the wind has carried them [m]; w: from which row on the map is written in this frame
  rows: vec4f,   // From which rows on the dome, the depths and the shadows are written in this frame; steps along a ray
  slab: vec4f,   // Between what heights they are [m, world z]; how far the sheet has closed [0 to 1]; how much cirrus there is
  made: vec4f,   // x: 1 if all was made anew for another weather or view, so that the last frame's clouds are of no use; from which row on the sky's table, from which direction on the skyline is written; w: 1 at the low setting
};
@group(1) @binding(0) var<uniform> cloudy: Clouds;
@group(1) @binding(1) var cloud_map: texture_2d<f32>; // How high they reach over their base, squared [km^2]; how fast that falls outward [km]; the base [m, world z]; how torn they are
@group(1) @binding(2) var cloud_noise: texture_3d<f32>;
@group(1) @binding(7) var cloud_depth: texture_3d<f32>; // Optical depth from places in the slab toward the light, over all the map

const SKYLINE = 512u;
const CLOUD_DENSITY = 0.1;   // Extinction in their middle [1/m]: 0.4 g/m^3 of water in droplets of 12 micrometres
const CIRRUS_HEIGHT = 7600.0; // [m, world z]: 9 km above the sea

// How deep in a cloud a place is, before the noise [m; outside: less than 0], how high over its base, how torn it is, and how high the cloud is
fn cloud_shape(p: vec3f) -> vec4f { return cloud_shape_under(p, sheet_at(p.xy)); }
// How high the sheet between the cumulus reaches over the base [m]
fn sheet_at(at: vec2f) -> f32 {
  if (cloudy.slab.z == 0.0) { return 0.0; }
  let q = (at - cloudy.drift.xy) / 11000.0;
  let a = textureSampleLevel(cloud_noise, samp_repeat, vec3f(q, 0.37), 0.0).a * 0.7 + textureSampleLevel(cloud_noise, samp_repeat, vec3f(q * 3.1, 0.71), 0.0).r * 0.3;
  return min(900.0 * (a - mix(0.95, 0.12, sqrt(cloudy.slab.z))), 200.0 + 250.0 * cloudy.slab.z);
}
fn cloud_shape_under(p: vec3f, sheet: f32) -> vec4f {
  let m = textureSampleLevel(cloud_map, samp, p.xy / CLOUD_SIDE + 0.5, 0.0);
  var h = p.z - m.z;
  let k = max(h, 0.0) / 1000.0;
  let top = 1000.0 * sqrt(max(m.x, 0.0));
  // The dome is where its height squared is over h squared: that, over how fast it changes, is the distance to its surface
  var shape = vec4f(1000.0 * (m.x - k * k) / sqrt(m.y * m.y + 4.0 * k * k + 1e-4), h, m.w, top);
  if (h > 0.0 && shape.x > 0.0) { shape.x = min(shape.x, top - h); }
  if (cloudy.slab.z > 0.0) {
    let over = p.z - globals.weather.y;
    // One grows into the other over some 100 m
    let d = (sheet - over) * 0.8;
    let w = saturate(0.5 + (d - shape.x) / 200.0);
    shape = mix(shape, vec4f(d, over, 0.0, max(sheet, 0.0)), w) + vec4f(100.0 * w * (1.0 - w), 0.0, 0.0, 0.0);
    h = mix(h, over, w);
  }
  shape.x = min(shape.x, h + 12.0);
  return shape;
}
// How far the noise moves a cloud's edge at a height over its base [m]: hardly at the flat base, much on the sprouting top
fn cloud_reach(shape: vec4f) -> f32 { return mix(55.0, 170.0, smoothstep(0.0, 170.0, shape.y)) * (1.0 + 0.8 * shape.z); }
fn cloud_density(p: vec3f, shape: vec4f, fine: bool) -> f32 {
  let reach = cloud_reach(shape);
  if (shape.x < -reach * 0.5) { return 0.0; }
  let q = p - cloudy.drift.xyz;
  let n = textureSampleLevel(cloud_noise, samp_repeat, q / 1900.0, 0.0);
  var d = shape.x * select(1.0, 2.0, shape.x < 0.0) + reach * (1.3 * (n.r - 0.56) + 0.8 * (n.g - 0.5));
  if (d < -0.5 * reach) { return 0.0; }
  if (fine) {
    let m = textureSampleLevel(cloud_noise, samp_repeat, q.yzx / 620.0, 0.0);
    d += reach * (0.62 * (m.g - 0.5) + 0.42 * (m.b - 0.5)) * mix(0.4, 1.0, saturate(1.0 + d / 30.0)); // Less outside, or crumbs float round the cloud
  }
  return CLOUD_DENSITY * smoothstep(0.0, 1.0, d / mix(mix(12.0, 60.0, smoothstep(0.45, 0.8, n.a)), 70.0, shape.z)) /* crisp here, frayed there */ * mix(0.55, 1.0, saturate(shape.y / 300.0)) * (1.0 - 0.6 * shape.z);
}

// Optical depth toward the light: close by from the clouds themselves, farther from what clouds_picture.wgsl has laid down of it
fn cloud_toward_light(p: vec3f, sheet: f32, turn: f32, fine: bool) -> f32 {
  let l = globals.light.xyz;
  if (!fine || cloudy.made.w > 0.0) { // Far off one look tells enough
    let a = p + l * 60.0 * turn;
    return cloud_density(a, cloud_shape_under(a, sheet), false) * 82.0 + cloud_depth_at(p + l * 82.0);
  }
  let a = p + l * 22.0 * turn;
  let b = p + l * (22.0 + 60.0 * turn);
  let near = cloud_density(a, cloud_shape_under(a, sheet), true) * 22.0 + cloud_density(b, cloud_shape_under(b, sheet), true) * 60.0;
  return near + cloud_depth_at(p + l * 82.0);
}
fn cloud_depth_at(p: vec3f) -> f32 {
  let h = (p.z - cloudy.slab.x) / (cloudy.slab.y - cloudy.slab.x);
  return textureSampleLevel(cloud_depth, samp, vec3f(p.xy / CLOUD_SIDE + 0.5, h), 0.0).r * step(h, 1.0);
}

// The light round about the clouds: the mean luminance of the sky over them and of the land under them [kcd/m^2], and the sun's light up there [klx].
// One for all of them: sky_dome.wgsl works it out, and keeps it where sky_light has room
struct Around { sky: vec3f, land: vec3f, sun: vec3f };
fn around_clouds() -> Around {
  return Around(vec3f(sky_light[0].w, sky_light[1].w, sky_light[2].w), vec3f(sky_light[3].w, sky_light[4].w, sky_light[5].w), vec3f(sky_light[6].w, sky_light[7].w, sky_light[8].w));
}

// Luminance per metre of cloud and per its extinction. Of the sun's light, what is scattered once goes as droplets send it, and what is
// scattered a few times is spread wider; the rest wanders about, and dies away with depth about as two streams do, 1 / (1 + 0.75 (1 - g) depth), a
// little faster for what leaves by the sides. Its share is such that a thick cloud sends back 0.75 to 0.8 of the light that falls square on it:
// some 25 kcd/m^2 at noon
fn cloud_source(depth: f32, c: f32, shape: vec4f, density: f32, a: Around) -> vec3f {
  let deep = mix(0.7, 1.0, saturate(density / CLOUD_DENSITY)); // Near its edge a cloud has not yet scattered much
  let sun = droplet_phase(c, 0.0) * exp(-depth) + deep * (0.5 * droplet_phase(c, 0.55) * exp(-0.35 * depth) + 0.26 / (1.0 + 0.15 * depth));
  let over = max(shape.w - shape.y, 0.0);
  return a.sun * sun + 0.55 * a.sky * exp(-0.0025 * over) + 0.5 * a.land * exp(-0.004 * max(shape.y, 0.0));
}

// The far part of the way to the light is known on a coarse grid only: this gives it back some of the unevenness that shows on a cloud's base
fn lumps(p: vec3f) -> f32 {
  let n = textureSampleLevel(cloud_noise, samp_repeat, (p - cloudy.drift.xyz).yxz / vec3f(1300.0, 1300.0, 2600.0), 0.0);
  return exp2(3.2 * (0.55 - (0.6 * n.g + 0.4 * n.b)));
}

struct Seen { light: vec3f, through: f32, near: f32, far: f32, mean: f32 }; // Distances in m
fn see_clouds(dir: vec3f, steps: i32, turn: f32) -> Seen {
  let eye = globals.eye.xyz;
  var seen = Seen(vec3f(0.0), 1.0, 1e5, 1e5, 2e4);
  if (dir.z < 0.005 && eye.z < cloudy.slab.x) { return seen; }
  let up = select(dir.z, 1e-5, abs(dir.z) < 1e-5);
  let a = (cloudy.slab.x - eye.z) / up;
  let b = (cloudy.slab.y - eye.z) / up;
  let start = max(min(a, b), 0.0);
  let end = min(max(a, b), 22000.0);
  let about = around_clouds();
  let c = dot(dir, globals.light.xyz);
  var t = start;
  var weight = 0.0;
  var mean = 0.0;
  var inside = false;
  for (var i = 0; i < steps && t < end; i++) {
    let step = max(22.0, t * 0.008) * 68.0 / f32(steps + 8);
    if (i == 0) { t += step * turn; }
    let p = eye + dir * t;
    let sheet = sheet_at(p.xy); // The same for the few metres toward the light
    let shape = cloud_shape_under(p, sheet);
    let clear = -shape.x - 0.5 * cloud_reach(shape);
    if (clear > step) { t += step * floor(clear / step); continue; } // By whole steps, or all rays would enter the cloud alike and show it in layers
    let d = cloud_density(p, shape, t < 7000.0); // Farther off a pixel is wider than the fine puffs
    if (d > 1e-5) {
      if (weight == 0.0) { seen.near = t; }
      seen.far = t + step;
      let s = cloud_source(cloud_toward_light(p, sheet, turn, t < 3500.0) * lumps(p), c, shape, d, about);
      let pass_ = exp(-d * step);
      let part = seen.through * (1.0 - pass_);
      seen.light += s * part;
      mean += t * part;
      weight += part;
      seen.through *= pass_;
      if (seen.through < 0.03) { seen.light /= 1.0 - seen.through; seen.through = 0.0; break; } // What is behind looks like what was seen
    }
    t += step;
  }
  if (weight > 0.0) { seen.mean = mean / weight; }
  if (cloudy.slab.w > 0.0 && seen.through > 0.0 && dir.z > 0.03) {
    let far = (CIRRUS_HEIGHT - eye.z) / dir.z;
    let depth = cirrus((eye + dir * far).xy) * min(1.0 / dir.z, 6.0) * smoothstep(0.03, 0.12, dir.z);
    let part = seen.through * (1.0 - exp(-depth));
    let h = CIRRUS_HEIGHT + globals.eye.w - eye.z;
    let sun = globals.light.w * SUN_COLOR * to_top(h, globals.light.z) * over_edge(h, globals.light.z);
    let ice = 0.55 * henyey(c, 0.8) + 0.45 * henyey(c, 0.1); // Ice crystals, blurred
    let air = clear_between(dir * far);
    seen.light += part * (air * (sun * ice * 1.3 + 0.6 * about.sky + 0.4 * about.land) + (1.0 - air) * sky_luminance(dir, false));
    seen.through *= exp(-depth);
    if (weight == 0.0 && part > 0.0) { seen.near = far; seen.far = far + 100.0; seen.mean = far; }
  }
  return seen;
}
// Optical depth of the high ice clouds, straight up: in patches, fibres that the wind up there has combed one way
fn cirrus(p: vec2f) -> f32 {
  let q = p - cloudy.drift.xy * 2.5;
  let patch_ = textureSampleLevel(cloud_noise, samp_repeat, vec3f(q / 90000.0, 0.61), 0.0).a;
  if (patch_ <= 0.52) { return 0.0; }
  let bend = 2600.0 * (textureSampleLevel(cloud_noise, samp_repeat, vec3f(q / 70000.0, 0.13), 0.0).a - 0.5);
  let w = vec2f(dot(q, vec2f(0.87, 0.5)), dot(q, vec2f(-0.5, 0.87)) + bend);
  let a = textureSampleLevel(cloud_noise, samp_repeat, vec3f(w / vec2f(70000.0, 9000.0), 0.29), 0.0).a;
  let b = textureSampleLevel(cloud_noise, samp_repeat, vec3f(w / vec2f(32000.0, 2600.0), 0.83), 0.0).a;
  let body = smoothstep(0.52, 0.85, patch_) * smoothstep(0.3, 0.8, a);
  return 0.55 * cloudy.slab.w * body * (0.25 + 1.5 * b * b);
}
