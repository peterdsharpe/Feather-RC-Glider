@group(2) @binding(0) var<uniform> forest: Forest;
@group(2) @binding(1) var<storage, read> trees: array<vec2u>;
@group(2) @binding(2) var far_color: texture_2d_array<f32>;
@group(2) @binding(3) var far_normal: texture_2d_array<f32>;

struct Out { @builtin(position) position: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) frame: vec3f, @location(2) @interpolate(flat) shape: u32, @location(3) @interpolate(flat) own: vec4f, @location(4) @interpolate(flat) seen: vec2f };
@vertex fn vs(@location(15) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  // The cascade's own light: its depth's gradient, turned about
  let light = -normalize(vec3f(cascade.matrix[0].z, cascade.matrix[1].z, cascade.matrix[2].z));
  let pixels = forest.shapes[t.shape].z * t.scale.y / globals.cascade_texel[u32(cascade.index.x)];
  let f = far_card(t, corner_of(i), light, pixels);
  let frame = round(f.at);
  let lean = vec3f(lean_of(t) * max(f.rel.z - t.rel.z, 0.0), 0.0);
  return Out(to_cascade(f.rel + lean), in_frame(t.shape, f.q, frame), vec3f(frame, min(f.lod, 4.5)), t.shape, outline(t), vec2f(shape_of(t, light).right, f.above));
}
@fragment fn fs(v: Out) {
  let a = textureSampleLevel(far_color, samp, (v.frame.xy + clamp(in_outline(v.own, v.seen.x, v.seen.y, v.uv), vec2f(0.0), vec2f(1.0))) / f32(FRAMES), v.shape, v.frame.z).a;
  if (a < 0.42) { discard; }
}
