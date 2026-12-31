@group(2) @binding(0) var<uniform> forest: Forest;
@group(2) @binding(1) var<storage, read> trees: array<vec2u>;
@group(2) @binding(2) var far_color: texture_2d_array<f32>;
@group(2) @binding(3) var far_normal: texture_2d_array<f32>;

struct Out { @builtin(position) position: vec4f, @location(0) q: vec3f, @location(1) @interpolate(flat) at: vec3f, @location(2) @interpolate(flat) tree: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  // The cascade's own light: its depth's gradient, turned about
  let light = -normalize(vec3f(cascade.matrix[0].z, cascade.matrix[1].z, cascade.matrix[2].z));
  let pixels = forest.shapes[t.shape].z * t.scale.y / globals.cascade_texel[u32(cascade.index.x)];
  let f = far_card(t, corner_of(i), light, pixels);
  return Out(to_cascade(f.rel), f.q, vec3f(f.at, f.lod), tree);
}
@fragment fn fs(v: Out) -> @builtin(frag_depth) f32 {
  let t = tree_of(v.tree, trees[v.tree]);
  let s = far_look(t.shape, v.q, v.at.xy, v.at.z, vec2f(0.5));
  if (s.color.a < 0.42) { discard; }
  // Half way back into the crown: what it shades is not its own sunlit side
  return to_cascade(t.rel + turned((middle_of(t.shape) + s.q * 0.5) * t.scale.xxy, t.turn)).z;
}
