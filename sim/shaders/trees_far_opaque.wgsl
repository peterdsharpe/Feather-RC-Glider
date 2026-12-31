@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var far_color: texture_2d_array<f32>;
@group(1) @binding(3) var far_normal: texture_2d_array<f32>;

// How far the crown's skin stands before the card, by its place on it from -1 to 1 [m]
fn crown_before(shape: u32, scale: f32, at: vec2f, above: f32) -> f32 {
  let round = shape >= 6u && shape != 9u;
  let wide = select(0.5 - 0.5 * at.y, sqrt(max(1.0 - at.y * at.y, 0.0)), round); // A cone's half width, or a ball's
  let side = sqrt(max(wide * wide - at.x * at.x, 0.0));
  return 0.8 * scale * forest.shapes[shape].w * mix(side, 1.0 - length(at), above);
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
  @location(7) corner: vec2f,
  @location(8) @interpolate(flat) deep: vec3f, // Half the crown's depth [m], how much it is seen from above, its scale
};
@vertex fn vs(@builtin(vertex_index) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  let middle = t.rel + vec3f(0.0, 0.0, forest.shapes[t.shape].z * 0.5 * t.scale.y);
  let pixels = forest.shapes[t.shape].z * t.scale.y * forest.view.x / length(middle);
  let corner = corner_of(i);
  var f = far_card(t, corner, normalize(-middle), pixels);
  if (pixels < SMALL) { f.rel *= 1.0 - 0.5 * forest.shapes[t.shape].w * t.scale.x / length(f.rel); } // At the crown's near side, which has the light
  let top = vec3f(0.0, 0.0, max(corner.y, 0.0) * forest.shapes[t.shape].x);
  let now = sway(t, wind, top, 0.0, 0.0, globals.clock.x).xy;
  let was = sway(t, wind, top, 0.0, 0.0, globals.clock.x - globals.eye_moved.w).xy;
  let through = select(select(0.7, 0.45, t.kind == 2u), 0.33, t.kind == 0u);
  return Out(globals.view_proj * vec4f(f.rel + vec3f(now, 0.0), 1.0), f.q, vec3f(f.at, f.lod), vec3f(f32(t.shape), t.turn, through), fade, now - was, f.rel + vec3f(now, 0.0), own_green(t), corner, vec3f(f.deep, f.above, t.scale.x));
}
// What lies behind the crown's skin has its shade, sun or not
fn shade_behind(v: Out, s: Seen) -> f32 {
  let behind = crown_before(u32(v.what.x), v.deep.z, v.corner, v.deep.y) - (s.normal.z * 2.0 - 1.0) * v.deep.x;
  return mix(0.42, 0.88, exp(-max(behind, 0.0) / 0.6));
}
struct Deep { @builtin(frag_depth) depth: f32, @location(0) albedo: vec4f, @location(1) normal: vec4f, @location(2) matter: vec4f, @location(3) motion: vec2f };
// Too small on the screen for its depth to show: the card alone, which the depth test can then reject before it is drawn
@fragment fn fs_small(v: Out) -> GBuffer {
  let noise = noise_at(vec2u(v.position.xy));
  let s = far_look(u32(v.what.x), v.q, v.at.xy, v.at.z, noise.zw);
  if (s.color.a < 0.2 + 0.5 * noise.x) { discard; }
  return gbuffer(tree_surface(s.color.rgb * shade_behind(v, s), turned(oct_decode(s.normal.xy), v.what.y), s.normal.w, v.what.z, normalize(-v.rel), v.green), v.rel, vec3f(v.moved, 0.0));
}
@fragment fn fs(v: Out) -> Deep {
  let noise = noise_at(vec2u(v.position.xy));
  if (noise.y < -v.fade) { discard; }
  let s = far_look(u32(v.what.x), v.q, v.at.xy, v.at.z, noise.zw);
  if (s.color.a < 0.2 + 0.5 * noise.x) { discard; }
  // Where the picture's depth has it: so its boughs have the sun or the shadow of their own place
  let before = (s.normal.z * 2.0 - 1.0) * v.deep.x;
  let nearer = clamp(1.0 - before / length(v.rel), 0.1, 2.0);
  let g = gbuffer(tree_surface(s.color.rgb * shade_behind(v, s), turned(oct_decode(s.normal.xy), v.what.y), s.normal.w, v.what.z, normalize(-v.rel), v.green), v.rel * nearer, vec3f(v.moved, 0.0));
  return Deep(v.position.z / nearer, g.albedo, g.normal, g.matter, g.motion);
}
