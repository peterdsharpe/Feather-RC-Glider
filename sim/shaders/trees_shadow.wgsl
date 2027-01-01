@group(2) @binding(0) var<uniform> forest: Forest;
@group(2) @binding(1) var<storage, read> trees: array<vec2u>;
@group(2) @binding(2) var spray_color: texture_2d_array<f32>;
@group(2) @binding(3) var spray_normal: texture_2d_array<f32>;

struct Out { @builtin(position) position: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) layer: u32 };
@vertex fn vs(v: Vertex, i: Placed) -> Out {
  let t = tree_of(i.tree, trees[i.tree]);
  // A little into the crown: its outer leaves have the sun
  let p = v.p - select(0.0, 0.35, v.what.x < 8u) * v.puff.xyz;
  let rel = t.rel + turned(shaped(t, p) * t.scale.xxy, t.turn) + sway(t, i.wind, p, v.along.w, f32(v.what.y) / 255.0, globals.clock.x);
  return Out(to_cascade(rel), v.uv, v.what.x);
}
@fragment fn fs(v: Out) {
  if (textureSample(spray_color, samp, v.uv, min(v.layer, 7u)).a < 0.45 && v.layer < 8u) { discard; }
}
