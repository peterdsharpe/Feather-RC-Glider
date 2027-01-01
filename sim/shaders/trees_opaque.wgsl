@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var spray_color: texture_2d_array<f32>;
@group(1) @binding(3) var spray_normal: texture_2d_array<f32>;

struct Out {
  @builtin(position) @invariant position: vec4f,
  @location(0) rel: vec3f,
  @location(1) local: vec3f,
  @location(2) n: vec4f,
  @location(3) along: vec3f,
  @location(4) puff: vec4f,
  @location(5) uv: vec2f,
  @location(6) @interpolate(flat) what: u32, // Layer
  @location(7) motion: vec2f,
  @location(8) @interpolate(flat) fade: f32,
  @location(9) @interpolate(flat) green: vec3f,
  @location(10) @interpolate(flat) turn: f32,
};
@vertex fn vs(v: Vertex, i: Placed) -> Out {
  let t = tree_of(i.tree, trees[i.tree]);
  let phase = f32(v.what.y) / 255.0;
  let now = sway(t, i.wind, v.p, v.along.w, phase, globals.clock.x);
  let was = sway(t, i.wind, v.p, v.along.w, phase, globals.clock.x - globals.eye_moved.w);
  let rel = t.rel + turned(shaped(t, v.p) * t.scale.xxy, t.turn) + now;
  return Out(globals.view_proj * vec4f(rel, 1.0), rel, v.p, v.n, v.along.xyz, v.puff, v.uv, v.what.x, motion_of(rel, now - was), i.fade, own_green(t), t.turn);
}
@fragment fn fs_depth(v: Out) {
  let noise = noise_at(vec2u(v.position.xy));
  let fades = select(noise.y >= -v.fade, v.fade > noise.y, v.fade > 0.0);
  let cover = spray_cover(v.uv, v.what); // Asked before any discard, as it needs its neighbors
  if (!fades || cover < 0.25 + 0.4 * noise.x) { discard; }
}
@fragment fn fs(v: Out) -> GBuffer {
  let m = matter(v.local, v.n, v.along, v.puff, v.uv, v.what, turned(-v.rel, -v.turn));
  return gbuffer_moving(tree_surface(m.albedo, turned(m.normal, v.turn), m.open, m.through, normalize(-v.rel), v.green), v.motion);
}
