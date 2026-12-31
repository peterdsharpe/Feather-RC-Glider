@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var far_color: texture_2d_array<f32>;
@group(1) @binding(3) var far_normal: texture_2d_array<f32>;

struct Out {
  @builtin(position) position: vec4f,
  @location(0) q: vec3f,
  @location(1) @interpolate(flat) at: vec3f, // Place among the frames, level
  @location(2) @interpolate(flat) what: vec3f, // Shape, turn, light through it
  @location(3) @interpolate(flat) fade: f32,
  @location(4) @interpolate(flat) moved: vec2f,
  @location(5) rel: vec3f,
  @location(6) @interpolate(flat) green: vec3f,
};
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  let middle = t.rel + vec3f(0.0, 0.0, forest.shapes[t.shape].z * 0.5 * t.scale.y);
  let pixels = forest.shapes[t.shape].z * t.scale.y * forest.view.x / length(middle);
  let f = far_card(t, corner_of(i), normalize(-middle), pixels, 0.6);
  let top = vec3f(0.0, 0.0, max(corner_of(i).y, 0.0) * forest.shapes[t.shape].x);
  let now = sway(t, wind, top, 0.0, 0.0, globals.clock.x).xy;
  let was = sway(t, wind, top, 0.0, 0.0, globals.clock.x - globals.eye_moved.w).xy;
  let through = select(select(0.7, 0.45, t.kind == 2u), 0.33, t.kind == 0u);
  return Out(globals.view_proj * vec4f(f.rel + vec3f(now, 0.0), 1.0), f.q, vec3f(f.at, f.lod), vec3f(f32(t.shape), t.turn, through), fade, now - was, f.rel + vec3f(now, 0.0), own_green(t));
}
@fragment fn fs(v: Out) -> GBuffer {
  let noise = noise_at(vec2u(v.position.xy));
  if (noise.y < -v.fade) { discard; }
  let s = far_look(u32(v.what.x), v.q, v.at.xy, v.at.z, noise.zw);
  if (s.color.a < 0.2 + 0.5 * noise.x) { discard; }
  return gbuffer(tree_surface(s.color.rgb, turned(oct_decode(s.normal.xy), v.what.y), s.normal.w, v.what.z, normalize(-v.rel), v.green), v.rel, vec3f(v.moved, 0.0));
}
