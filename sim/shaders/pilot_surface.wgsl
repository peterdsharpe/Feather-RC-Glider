// What of the pilot is where, for both of his passes.
@group(1) @binding(0) var<uniform> pilot: Pilot;
@group(1) @binding(1) var skin_color: texture_2d<f32>;
@group(1) @binding(2) var skin_shape: texture_2d<f32>;  // Slopes of its pores and stubble, and its roughness
@group(1) @binding(3) var cloth_shape: texture_2d<f32>; // Normal's x and y of its folds

struct Out {
  @builtin(position) @invariant position: vec4f,
  @location(0) rel: vec3f,
  @location(1) moved: vec3f,
  @location(2) normal: vec3f,
  @location(3) uv: vec2f,
  @location(4) tint: vec4f,
  @location(5) way: vec4f,  // Of a strand; or toward the camera in the eye's axes; or as x how far the cloth has folds. And the second of its numbers
  @location(6) what: vec2f, // How far it goes with the head, and the first of its numbers
  @location(7) @interpolate(flat) kind: u32,
  @location(8) sun: f32,    // Of hair close by: the share of its light that no shadow takes
};
fn placed(v: Vertex) -> Out {
  let rel = (pilot.now.body * vec4f(held(v, pilot.now), 1.0)).xyz;
  let was = (pilot.before.body * vec4f(held(v, pilot.before), 1.0)).xyz;
  let kind = kind_of(v);
  var way = vec3f(0.0);
  if (kind == HOODIE) { way.x = v.moved.x; }
  if (kind == HAIR) { way = facing(v.moved.xyz, v, pilot.now); }
  if (kind == EYE) {
    way = vec3f(dot(-rel, facing(vec3f(1.0, 0.0, 0.0), v, pilot.now)), dot(-rel, facing(vec3f(0.0, 1.0, 0.0), v, pilot.now)), dot(-rel, facing(vec3f(0.0, 0.0, 1.0), v, pilot.now)));
  }
  return Out(globals.view_proj * vec4f(rel, 1.0), rel, rel - was, facing(v.normal.xyz, v, pilot.now), v.uv, v.tint, vec4f(way, v.what.w), v.what.yz, kind, 1.0);
}
@vertex fn vs(v: Vertex) -> Out { return placed(v); }

// How the place and its picture run over the pixels: asked before any branch
struct Grain { dx: vec3f, dy: vec3f, ux: vec2f, uy: vec2f };
fn grain(v: Out) -> Grain { return Grain(dpdx(v.rel), dpdy(v.rel), dpdx(v.uv), dpdy(v.uv)); }

// A normal from a picture of normals, by how the picture lies here (Mikkelsen)
fn bent(n: vec3f, g: Grain, slope: vec2f) -> vec3f {
  let a = cross(g.dy, n);
  let b = cross(n, g.dx);
  let t = a * g.ux.x + b * g.uy.x;
  let s = a * g.ux.y + b * g.uy.y;
  let size = inverseSqrt(max(max(dot(t, t), dot(s, s)), 1e-30));
  return normalize(n + (t * slope.x + s * slope.y) * size);
}

// How a card of hair parts into strands: how much of this place one covers, and how unlike the others it is
struct Strand { cover: f32, tone: f32, round_: f32 };
fn strand(v: Out, g: Grain) -> Strand {
  let uv = v.uv;
  let loose = v.what.y;
  let own = v.way.w;
  let count = mix(9.0, 3.0, step(0.1, loose));
  let x = uv.x * count;
  let i = floor(x);
  let r = hash2(vec2f(i + 0.5, own * 255.0 + 0.5));
  let q = fract(r * 7.31);
  let wide = mix(1.0, 0.34, uv.y * uv.y) * (0.60 + 0.5 * q) * mix(1.0, 0.55, step(0.1, loose));
  let at = (fract(x) - 0.5 - 0.25 * (r - 0.5)) * 2.0;
  let pixel = max((abs(g.ux.x) + abs(g.uy.x)) * count, 1e-4);
  let sharp = saturate((wide - abs(at)) / (2.0 * pixel) + 0.5);
  let ends = smoothstep(0.0, 0.22, 0.42 + 0.62 * r - uv.y);
  let sides = smoothstep(0.0, 0.12, uv.x) * smoothstep(1.0, 0.88, uv.x);
  let far = smoothstep(0.45, 1.3, pixel);
  let cover = mix(sharp, saturate(wide * 0.95), far) * ends * mix(1.0, sides, 0.6);
  // From farther off one sees some of them together as one
  let some = hash2(vec2f(floor(x / 3.6 + own * 3.0) + 9.5, own * 255.0 + 7.5));
  return Strand(cover, mix(r, some, 0.35 + 0.5 * far), at * (1.0 - far));
}
// Lashes: fewer and finer ones below
fn lash(v: Out, g: Grain) -> f32 {
  let count = mix(46.0, 30.0, v.what.y);
  let x = v.uv.x * count + v.uv.y * 1.5 * (v.uv.x - 0.4);
  let r = hash2(vec2f(floor(x), 3.5 + v.what.y));
  let pixel = max((abs(g.ux.x) + abs(g.uy.x)) * count, 1e-4);
  let wide = mix(0.36, 0.20, v.what.y) * (1.0 - 0.9 * v.uv.y);
  let at = abs(fract(x) - 0.5 + 0.4 * (r - 0.5)) * 2.0;
  let ends = smoothstep(0.0, 0.3, 0.65 + 0.35 * r - v.uv.y) * smoothstep(0.0, 0.1, v.uv.x) * smoothstep(1.0, 0.85, v.uv.x);
  return mix(saturate((wide - at) / (2.0 * pixel) + 0.5), wide, smoothstep(0.4, 1.2, pixel)) * ends;
}
