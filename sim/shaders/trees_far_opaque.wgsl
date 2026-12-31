@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var far_color: texture_2d_array<f32>;
@group(1) @binding(3) var far_normal: texture_2d_array<f32>;

// The card has nine points, whose middle ones stand before it as the crown does, so that its near side has the sun or the shadow of its place
fn grid_of(i: u32) -> vec2f {
  if (i == 6u) { return vec2f(1.0, 0.0); }
  if (i == 7u) { return vec2f(-1.0, 0.0); }
  let k = i % 8u;
  return vec2f(f32(k / 2u), f32(k % 2u + i / 8u)) - 1.0;
}
fn crown_before(t: Tree, corner: vec2f, above: f32) -> f32 {
  let s = forest.shapes[t.shape];
  let cone = 0.5 - 0.5 * corner.y;
  let ball = array(0.35, 1.0, 0.15)[u32(corner.y + 1.0)];
  let side = 0.85 * s.w * t.scale.x * select(cone, ball, t.kind == 1u || t.kind == 3u);
  return (1.0 - abs(corner.x)) * mix(side, 0.5 * s.z * t.scale.y * (1.0 - abs(corner.y)), above);
}

struct Out {
  @builtin(position) position: vec4f,
  @location(0) q: vec3f,
  @location(1) @interpolate(flat) at: vec3f, // Place among the frames, level
  @location(2) @interpolate(flat) what: vec3f, // Shape, turn, light through it
  @location(3) @interpolate(flat) fade: f32,
  @location(4) @interpolate(flat) moved: vec2f,
  @location(5) rel: vec3f,
  @location(6) @interpolate(flat) green: vec3f,
  @location(7) deep: vec2f, // How far the crown's skin stands before its middle, and half its depth [m]
};
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  let middle = t.rel + vec3f(0.0, 0.0, forest.shapes[t.shape].z * 0.5 * t.scale.y);
  let pixels = forest.shapes[t.shape].z * t.scale.y * forest.view.x / length(middle);
  let corner = grid_of(i);
  var f = far_card(t, corner, normalize(-middle), pixels);
  let before = crown_before(t, corner, f.above);
  f.rel *= max(1.0 - before / length(f.rel), 0.1);
  let top = vec3f(0.0, 0.0, max(corner.y, 0.0) * forest.shapes[t.shape].x);
  let now = sway(t, wind, top, 0.0, 0.0, globals.clock.x).xy;
  let was = sway(t, wind, top, 0.0, 0.0, globals.clock.x - globals.eye_moved.w).xy;
  let through = select(select(0.7, 0.45, t.kind == 2u), 0.33, t.kind == 0u);
  return Out(globals.view_proj * vec4f(f.rel + vec3f(now, 0.0), 1.0), f.q, vec3f(f.at, f.lod), vec3f(f32(t.shape), t.turn, through), fade, now - was, f.rel + vec3f(now, 0.0), own_green(t), vec2f(before, f.deep));
}
@fragment fn fs(v: Out) -> GBuffer {
  let noise = noise_at(vec2u(v.position.xy));
  if (noise.y < -v.fade) { discard; }
  let s = far_look(u32(v.what.x), v.q, v.at.xy, v.at.z, noise.zw);
  if (s.color.a < 0.2 + 0.5 * noise.x) { discard; }
  // What lies behind the skin has its shade, sun or not
  let behind = max(v.deep.x - (s.normal.z * 2.0 - 1.0) * v.deep.y, 0.0);
  let shade = mix(0.32, 1.12, exp(-behind / 0.7));
  return gbuffer(tree_surface(s.color.rgb * shade, turned(oct_decode(s.normal.xy), v.what.y), s.normal.w, v.what.z, normalize(-v.rel), v.green), v.rel, vec3f(v.moved, 0.0));
}
