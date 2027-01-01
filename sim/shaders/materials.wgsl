// What the ground is made of near by (sim/world/materials.py), each a square of its own size that the shaders repeat without its showing.

const MAT_GRASS = 0;
const MAT_SOIL = 1;
const MAT_GRAVEL = 2;
const MAT_ROCK = 3;
const MAT_SCREE = 4;
const MAT_ASPHALT = 5;
const MAT_FOREST = 6;
const MAT_SNOW = 7;
const MAT_CLIFF = 8;
const MAT_PLANKS = 9;
const MAT_GREY = 10;
const MAT_SLATE = 11;
const MAT_SHINGLE = 12;
const MAT_PLASTER = 13;
const MAT_CLUMPS = 14; // A meadow from above
const MAT_SIDE = array(2.0, 1.0, 2.16, 2.0, 2.5, 4.04, 3.15, 2.0, 20.0, 1.6, 2.0, 2.0, 2.0, 2.0, 12.8); // [m]

struct Material {
  color: vec3f,     // Over its own mean: 1 on average
  height: f32,      // 0 to 1
  slope: vec2f,     // Along the picture's u and v
  roughness: f32,
};

fn material_once(colors: texture_2d_array<f32>, shapes: texture_2d_array<f32>, k: i32, uv: vec2f, dx: vec2f, dy: vec2f) -> Material {
  let c = textureSampleGrad(colors, samp_repeat, uv, k, dx, dy);
  let s = textureSampleGrad(shapes, samp_repeat, uv, k, dx, dy);
  let n = s.xy * 2.0 - 1.0;
  // The picture's v runs down, its green up
  return Material(c.rgb * 5.0, c.a, vec2f(-n.x, n.y) / max(sqrt(saturate(1.0 - dot(n, n))), 0.25), s.z);
}
fn material_mix(a: Material, b: Material, t: f32) -> Material {
  return Material(mix(a.color, b.color, t), mix(a.height, b.height, t), mix(a.slope, b.slope, t), mix(a.roughness, b.roughness, t));
}
fn smooth_noise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), u.x), mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + 1.0), u.x), u.y);
}
// At a place `p` [m] and its change from pixel to pixel: two copies, moved at random from patch to patch (after Quilez's "texture repetition")
fn material(colors: texture_2d_array<f32>, shapes: texture_2d_array<f32>, k: i32, p: vec2f, dx: vec2f, dy: vec2f) -> Material {
  let side = MAT_SIDE[k];
  let patch_ = smooth_noise(p / side * 0.37 + 17.0) * 8.0;
  let i = floor(patch_);
  let t = patch_ - i;
  // Mostly one copy alone, for speed
  if (t < 0.32) { return material_once(colors, shapes, k, p / side + sin(vec2f(3.0, 7.0) * i), dx / side, dy / side); }
  let b = material_once(colors, shapes, k, p / side + sin(vec2f(3.0, 7.0) * (i + 1.0)), dx / side, dy / side);
  if (t > 0.68) { return b; }
  let a = material_once(colors, shapes, k, p / side + sin(vec2f(3.0, 7.0) * i), dx / side, dy / side);
  return material_mix(a, b, smoothstep(0.32, 0.68, t - 0.2 * (a.height - b.height) * (0.68 - t) * (t - 0.32) * 30.0));
}
