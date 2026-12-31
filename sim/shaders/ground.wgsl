// The valley's surface: its height at any detail, and what it is made of.

struct Tile { corner: vec2f, step: f32, reach: f32 }; // South-west corner, world axes; its grid's step and to what distance its level goes [m]
struct Out { @builtin(position) position: vec4f, @location(0) rel: vec3f };

@group(1) @binding(0) var<storage, read> tiles: array<Tile>;
@group(1) @binding(1) var height_2: texture_2d<f32>;
@group(1) @binding(2) var height_3: texture_2d<f32>;
@group(1) @binding(3) var slope_0: texture_2d<f32>; // Of each square: how much the ground rises toward the east and the north
@group(1) @binding(4) var slope_1: texture_2d<f32>;
@group(1) @binding(5) var slope_2: texture_2d<f32>;
@group(1) @binding(6) var slope_3: texture_2d<f32>;
@group(1) @binding(7) var color_2: texture_2d<f32>;
@group(1) @binding(8) var color_3: texture_2d<f32>;
@group(1) @binding(9) var colors: texture_2d_array<f32>;
@group(1) @binding(10) var shapes: texture_2d_array<f32>;

fn ground_under_eye() -> f32 { return height_of(globals.eye.xy, 2.0); }

fn height_mip(t: texture_2d<f32>, world: vec2f, half: f32, mip: i32) -> f32 {
  let n = vec2i(textureDimensions(t, mip));
  let p = (world + half) / (2.0 * half) * vec2f(n) - 0.5;
  let i = clamp(vec2i(floor(p)), vec2i(0), max(n - 2, vec2i(0)));
  let f = saturate(p - vec2f(i));
  let h = vec4f(textureLoad(t, i, mip).x, textureLoad(t, i + vec2i(1, 0), mip).x, textureLoad(t, i + vec2i(0, 1), mip).x, textureLoad(t, i + 1, mip).x);
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
// Of one square, `detail` being how often the finest step of half a metre is doubled
fn height_in(k: i32, world: vec2f, detail: f32) -> f32 {
  let own = array(0.0, 2.0, 4.585, 6.585)[k]; // Of its own cells
  var most = 6;
  let mip = clamp(detail - own, 0.0, f32(most));
  let a = i32(mip);
  let b = min(a + 1, most);
  let half = LAYER_HALF[k];
  switch k {
    case 0: { return mix(height_mip(ground_height, world, half, a), height_mip(ground_height, world, half, b), mip - f32(a)); }
    case 1: { return mix(height_mip(ground_height_wide, world, half, a), height_mip(ground_height_wide, world, half, b), mip - f32(a)); }
    case 2: { return mix(height_mip(height_2, world, half, a), height_mip(height_2, world, half, b), mip - f32(a)); }
    default: { return mix(height_mip(height_3, world, half, a), height_mip(height_3, world, half, b), mip - f32(a)); }
  }
}
// Which square a place is in, and how far it has gone over into the next
struct Within { k: i32, over: f32 };
fn within(world: vec2f) -> Within {
  let far = max(abs(world.x), abs(world.y));
  var k = 0;
  while (k < 3 && far >= LAYER_HALF[k]) { k++; }
  return Within(k, select(saturate((far / LAYER_HALF[k] - 1.0 + SEAM) / SEAM), 0.0, k == 3));
}
fn height_of(world: vec2f, detail: f32) -> f32 {
  let w = within(world);
  let h = height_in(w.k, world, detail);
  if (w.over == 0.0) { return h; }
  return mix(h, height_in(w.k + 1, world, detail), w.over);
}

fn slope_in(k: i32, world: vec2f, dx: vec2f, dy: vec2f) -> vec2f {
  let side = 2.0 * LAYER_HALF[k];
  let uv = world / side + 0.5;
  switch k {
    case 0: { return textureSampleGrad(slope_0, samp_repeat, uv, dx / side, dy / side).xy; }
    case 1: { return textureSampleGrad(slope_1, samp_repeat, uv, dx / side, dy / side).xy; }
    case 2: { return textureSampleGrad(slope_2, samp_repeat, uv, dx / side, dy / side).xy; }
    default: { return textureSampleGrad(slope_3, samp_repeat, uv, dx / side, dy / side).xy; }
  }
}
fn color_in(k: i32, world: vec2f, dx: vec2f, dy: vec2f) -> vec3f {
  let side = 2.0 * LAYER_HALF[k];
  let uv = world / side + 0.5;
  switch k {
    case 0: { return textureSampleGrad(ground_color, samp_repeat, uv, dx / side, dy / side).rgb; }
    case 1: { return textureSampleGrad(ground_color_wide, samp_repeat, uv, dx / side, dy / side).rgb; }
    case 2: { return textureSampleGrad(color_2, samp_repeat, uv, dx / side, dy / side).rgb; }
    default: { return textureSampleGrad(color_3, samp_repeat, uv, dx / side, dy / side).rgb; }
  }
}

fn stuff(k: i32, p: vec2f, dx: vec2f, dy: vec2f) -> Material { return material(colors, shapes, k, p, dx, dy); }

// Rock from three sides, its height and roughness, and its slope as a push to the normal
struct Rock { color: vec3f, height: f32, push: vec3f, roughness: f32 };
fn rock_at(k: i32, scale: f32, p: vec3f, n: vec3f, dx: vec3f, dy: vec3f) -> Rock {
  let w3 = pow(abs(n), vec3f(6.0));
  let w = w3 / (w3.x + w3.y + w3.z);
  var r = Rock(vec3f(0.0), 0.0, vec3f(0.0), 0.0);
  if (w.x > 0.02) {
    let m = stuff(k, p.yz * scale, dx.yz * scale, dy.yz * scale);
    r = Rock(r.color + w.x * m.color, r.height + w.x * m.height, r.push + w.x * vec3f(0.0, m.slope), r.roughness + w.x * m.roughness);
  }
  if (w.y > 0.02) {
    let m = stuff(k, p.xz * scale, dx.xz * scale, dy.xz * scale);
    r = Rock(r.color + w.y * m.color, r.height + w.y * m.height, r.push + w.y * vec3f(m.slope.x, 0.0, m.slope.y), r.roughness + w.y * m.roughness);
  }
  if (w.z > 0.02) {
    let m = stuff(k, p.xy * scale, dx.xy * scale, dy.xy * scale);
    r = Rock(r.color + w.z * m.color, r.height + w.z * m.height, r.push + w.z * vec3f(m.slope, 0.0), r.roughness + w.z * m.roughness);
  }
  return r;
}

fn material_of(cover: u32) -> i32 {
  return array(MAT_GRASS, MAT_GRASS, MAT_SOIL, MAT_GRAVEL, MAT_ROCK, MAT_SCREE, MAT_ASPHALT, MAT_FOREST, MAT_SNOW, MAT_GRAVEL, MAT_GRAVEL)[min(cover, 10u)];
}

fn ground_surface(rel: vec3f) -> Surface {
  let world = rel + globals.eye.xyz;
  let dx = dpdx(rel);
  let dy = dpdy(rel);
  let distance = length(rel);
  let w = within(world.xy);
  var slope = slope_in(w.k, world.xy, dx.xy, dy.xy);
  var color = color_in(w.k, world.xy, dx.xy, dy.xy);
  if (w.over > 0.0) {
    slope = mix(slope, slope_in(w.k + 1, world.xy, dx.xy, dy.xy), w.over);
    color = mix(color, color_in(w.k + 1, world.xy, dx.xy, dy.xy), w.over);
  }
  var normal = normalize(vec3f(-slope, 1.0));
  var roughness = 0.95;
  var occlusion = 1.0;
  if (w.k <= 1) { occlusion = textureSampleLevel(ground_open, samp, world.xy / (2.0 * SHADE_HALF.x) + 0.5, 0.0).x; }

  // Bare rock where it is too steep for soil
  let steep = smoothstep(0.66, 0.55, normal.z + 0.12 * (smooth_noise(world.xy / 9.0) - 0.5));
  let near = 1.0 - smoothstep(60.0, 220.0, distance);
  if (steep > 0.0 && distance < 9000.0) {
    let big = rock_at(MAT_CLIFF, 0.2, world, normal, dx, dy);      // 100 m a tile: walls and ledges
    var some = rock_at(MAT_CLIFF, 1.0, world + 31.0, normal, dx, dy); // 20 m
    var tint = big.color * some.color;
    var push = 0.7 * big.push + 0.6 * some.push;
    if (near > 0.0) {
      let fine = rock_at(MAT_ROCK, 0.7, world, normal, dx, dy);
      tint *= mix(vec3f(1.0), fine.color, near);
      push += 0.8 * near * fine.push;
    }
    let away = 1.0 - smoothstep(4000.0, 9000.0, distance);
    color *= mix(vec3f(1.0), clamp(tint, vec3f(0.35), vec3f(2.2)), steep * away);
    normal = normalize(normal - push * steep * away);
    roughness = mix(roughness, 0.85, steep);
  }
  if (near > 0.0 && steep < 1.0) {
    let m = layers_at(world.xy, dx.xy, dy.xy);
    let t = near * (1.0 - steep);
    color *= mix(vec3f(1.0), m.color, t);
    normal = normalize(vec3f(normal.xy - m.slope * t * normal.z, normal.z));
    roughness = mix(roughness, m.roughness, t);
    occlusion *= mix(1.0, 0.55 + 0.45 * smoothstep(0.0, 0.5, m.height), t);
  }
  var s = surface(color, normal, roughness);
  s.occlusion = occlusion;
  return s;
}

// The one or two materials that lie at a place, by the map of what covers it, each where it stands higher
fn layers_at(world: vec2f, dx: vec2f, dy: vec2f) -> Material {
  let n = vec2f(textureDimensions(ground_cover));
  let frayed = world + 0.8 * (vec2f(smooth_noise(world * 1.7), smooth_noise(world * 1.7 + 40.0)) - 0.5);
  let p = (frayed / (2.0 * COVER_HALF) + 0.5) * n - 0.5;
  let i = vec2i(floor(p));
  let f = p - floor(p);
  let last = vec2i(n) - 1;
  var kinds: array<i32, 4>;
  let shares = array((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  var a = 0;
  for (var k = 0; k < 4; k++) {
    let c = textureLoad(ground_cover, clamp(i + vec2i(k & 1, k >> 1u), vec2i(0), last), 0).x;
    kinds[k] = material_of(u32(c * 255.0 + 0.5));
    if (shares[k] > shares[a]) { a = k; }
  }
  var share = 0.0;
  var other = -1;
  for (var k = 0; k < 4; k++) {
    if (kinds[k] == kinds[a]) { share += shares[k]; } else if (other < 0 || shares[k] > shares[other]) { other = k; }
  }
  let first = stuff(kinds[a], world, dx, dy);
  if (other < 0) { return first; }
  let second = stuff(kinds[other], world, dx, dy);
  return material_mix(second, first, smoothstep(-0.2, 0.2, (first.height - second.height) * 0.6 + share * 2.0 - 1.0));
}
