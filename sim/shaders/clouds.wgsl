// The clouds: how dense they are at a place, and what a ray sees of them.
//
// Cumulus are domes over flat bases: render/src/clouds.rs draws how high each reaches into a map over the land, on its thermals and where the day
// would have others. Here noise makes puffs of the domes, and light goes through them. From a cover of half the sky on, a sheet grows between them.

struct Clouds {
  drift: vec4f,  // How far the wind has carried them [m]
  rows: vec4f,   // From which rows on the dome, the depths and the shadows are written in this frame; steps along a ray
  slab: vec4f,   // Between what heights they are [m, world z]; how far the sheet has closed [0 to 1]; how much cirrus there is
};
@group(1) @binding(0) var<uniform> cloudy: Clouds;
@group(1) @binding(1) var cloud_map: texture_2d<f32>; // How high they reach over their base, squared [km^2]; how fast that falls outward [km]; the base [m, world z]; how torn they are
@group(1) @binding(2) var cloud_noise: texture_3d<f32>;
@group(1) @binding(7) var cloud_depth: texture_3d<f32>; // Optical depth from places in the slab toward the light, over all the map

const CLOUD_DENSITY = 0.1;   // Extinction in their middle [1/m]: 0.4 g/m^3 of water in droplets of 12 micrometres
const CIRRUS_HEIGHT = 7600.0; // [m, world z]: 9 km above the sea

// How deep in a cloud a place is, before the noise [m; outside: less than 0], how high over its base, how torn it is, and how high the cloud is
fn cloud_shape(p: vec3f) -> vec4f {
  let m = textureSampleLevel(cloud_map, samp, p.xy / CLOUD_SIDE + 0.5, 0.0);
  var h = p.z - m.z;
  let k = max(h, 0.0) / 1000.0;
  let top = 1000.0 * sqrt(max(m.x, 0.0));
  // The dome is where its height squared is over h squared: that, over how fast it changes, is the distance to its surface
  var shape = vec4f(1000.0 * (m.x - k * k) / sqrt(m.y * m.y + 4.0 * k * k + 1e-4), h, m.w, top);
  if (h > 0.0 && shape.x > 0.0) { shape.x = min(shape.x, top - h); }
  if (cloudy.slab.z > 0.0) {
    let q = (p.xy - cloudy.drift.xy) / 11000.0;
    let a = textureSampleLevel(cloud_noise, samp_repeat, vec3f(q, 0.37), 0.0).a * 0.7 + textureSampleLevel(cloud_noise, samp_repeat, vec3f(q * 3.1, 0.71), 0.0).r * 0.3;
    let sheet = min(900.0 * (a - mix(0.95, 0.12, sqrt(cloudy.slab.z))), 200.0 + 250.0 * cloudy.slab.z);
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
fn cloud_reach(shape: vec4f) -> f32 { return mix(24.0, 170.0, smoothstep(0.0, 170.0, shape.y)) * (1.0 + 0.8 * shape.z); }
fn cloud_density(p: vec3f, shape: vec4f, fine: bool) -> f32 {
  let reach = cloud_reach(shape);
  if (shape.x < -reach * 0.5) { return 0.0; }
  let q = p - cloudy.drift.xyz;
  let n = textureSampleLevel(cloud_noise, samp_repeat, q / 1900.0, 0.0);
  var d = shape.x * select(1.0, 2.0, shape.x < 0.0) + reach * (1.3 * (n.r - 0.56) + 0.8 * (n.g - 0.5));
  if (d < -0.37 * reach) { return 0.0; }
  if (fine) {
    let m = textureSampleLevel(cloud_noise, samp_repeat, q.yzx / 620.0, 0.0);
    d += reach * (0.42 * (m.g - 0.5) + 0.32 * (m.b - 0.5)) * mix(0.4, 1.0, saturate(1.0 + d / 30.0)); // Less outside, or crumbs float round the cloud
  }
  return CLOUD_DENSITY * smoothstep(0.0, 1.0, d / mix(mix(12.0, 60.0, smoothstep(0.45, 0.8, n.a)), 70.0, shape.z)) /* crisp here, frayed there */ * mix(0.55, 1.0, saturate(shape.y / 300.0)) * (1.0 - 0.6 * shape.z);
}

// Optical depth toward the light: close by from the clouds themselves, farther from what clouds_picture.wgsl has laid down of it
fn cloud_toward_light(p: vec3f, turn: f32) -> f32 {
  let l = globals.light.xyz;
  let a = p + l * 22.0 * turn;
  let b = p + l * (22.0 + 60.0 * turn);
  let near = cloud_density(a, cloud_shape(a), true) * 22.0 + cloud_density(b, cloud_shape(b), false) * 60.0;
  return near + cloud_depth_at(p + l * 82.0);
}
fn cloud_depth_at(p: vec3f) -> f32 {
  let h = (p.z - cloudy.slab.x) / (cloudy.slab.y - cloudy.slab.x);
  return textureSampleLevel(cloud_depth, samp, vec3f(p.xy / CLOUD_SIDE + 0.5, h), 0.0).r * step(h, 1.0);
}

// The light round about a cloud, mean luminance over the upper and the lower half [kcd/m^2]
struct Around { sky: vec3f, land: vec3f, sun: vec3f };
fn around_clouds() -> Around {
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

// Luminance per metre of cloud and per its extinction. Of the sun's light, what is scattered once goes as droplets send it, and what is
// scattered a few times is spread wider; the rest wanders about, and dies away with depth as two streams do: 1 / (1 + 0.75 (1 - g) depth), g 0.86
fn cloud_source(depth: f32, c: f32, shape: vec4f, density: f32, a: Around) -> vec3f {
  let deep = mix(0.7, 1.0, saturate(density / CLOUD_DENSITY)); // Near its edge a cloud has not yet scattered much
  let sun = droplet_phase(c, 0.0) * exp(-depth) + deep * (0.5 * droplet_phase(c, 0.55) * exp(-0.35 * depth) + 0.15 / (1.0 + 0.105 * depth));
  let over = max(shape.w - shape.y, 0.0);
  return a.sun * sun + 0.55 * a.sky * exp(-0.0025 * over) + 0.5 * a.land * exp(-0.004 * max(shape.y, 0.0));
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
    let step = max(18.0, t * 0.006) * 72.0 / f32(steps + 8);
    if (i == 0) { t += step * turn; }
    let p = eye + dir * t;
    let shape = cloud_shape(p);
    let clear = -shape.x - 0.5 * cloud_reach(shape);
    if (clear > step) { t += step * floor(clear / step); continue; } // By whole steps, or all rays would enter the cloud alike and show it in layers
    let d = cloud_density(p, shape, true);
    if (d > 1e-5) {
      if (weight == 0.0) { seen.near = t; }
      seen.far = t + step;
      let s = cloud_source(cloud_toward_light(p, turn), c, shape, d, about);
      let pass_ = exp(-d * step);
      let part = seen.through * (1.0 - pass_);
      seen.light += s * part;
      mean += t * part;
      weight += part;
      seen.through *= pass_;
      if (seen.through < 0.01) { seen.through = 0.0; break; }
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
  let bend = 2600.0 * (textureSampleLevel(cloud_noise, samp_repeat, vec3f(q / 70000.0, 0.13), 0.0).a - 0.5);
  let w = vec2f(dot(q, vec2f(0.87, 0.5)), dot(q, vec2f(-0.5, 0.87)) + bend);
  let a = textureSampleLevel(cloud_noise, samp_repeat, vec3f(w / vec2f(70000.0, 9000.0), 0.29), 0.0).a;
  let b = textureSampleLevel(cloud_noise, samp_repeat, vec3f(w / vec2f(32000.0, 2600.0), 0.83), 0.0).a;
  let body = smoothstep(0.52, 0.85, patch_) * smoothstep(0.3, 0.8, a);
  return 0.55 * cloudy.slab.w * body * (0.25 + 1.5 * b * b);
}
