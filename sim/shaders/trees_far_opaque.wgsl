@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var far_color: texture_2d_array<f32>;
@group(1) @binding(3) var far_normal: texture_2d_array<f32>;
@group(1) @binding(4) var<storage, read> instances: array<Instance>;

// How far the crown's skin stands before the card, by its place on it from -1 to 1 [m]
fn crown_before(shape: u32, scale: f32, at: vec2f, above: f32) -> f32 {
  let round = shape >= 6u && shape != 9u && shape < 12u;
  let wide = select(min(0.75 - 0.75 * at.y, 1.0), sqrt(max(1.0 - at.y * at.y, 0.0)), round); // A spire's half width, or a ball's
  let side = sqrt(max(wide * wide - at.x * at.x, 0.0));
  return 0.8 * scale * forest.shapes[shape].w * mix(side, 1.0 - length(at), above);
}

struct Out {
  @builtin(position) position: vec4f,
  @location(0) @interpolate(linear) a: vec4f, // Place in the pictures of the three frames nearest round the direction
  @location(1) @interpolate(linear) b: vec4f, // The third; motion on the screen
  @location(2) @interpolate(flat) frames: vec4u, // Those frames, as x + 16 y; shape
  @location(3) @interpolate(flat) share: vec4f, // How near the first is, and the first or second; level; fade
  @location(4) rel: vec3f,
  @location(5) @interpolate(flat) look: vec4f, // Its own green; light through it
  @location(6) @interpolate(flat) turn: vec2f, // Cosine and sine
  @location(7) corner: vec2f,
  @location(8) @interpolate(flat) deep: vec4f, // Half the crown's depth [m], how much it is seen from above, its scale, how its right side lies to its outline's waves
  @location(9) @interpolate(flat) own: vec4f, // Its outline
};
fn far_out(t: Tree, corner: vec2f, fade: f32, wind: vec2f, pixels: f32) -> Out {
  let middle = t.rel + vec3f(0.0, 0.0, forest.shapes[t.shape].z * 0.5 * t.scale.y);
  let f = far_card(t, corner, normalize(-middle), pixels);
  let top = vec3f(0.0, 0.0, (0.5 + 0.5 * corner.y) * forest.shapes[t.shape].x);
  let now = sway(t, wind, top, 0.0, 0.0, globals.clock.x).xy;
  let was = sway(t, wind, top, 0.0, 0.0, globals.clock.x - globals.eye_moved.w).xy;
  let rel = f.rel + vec3f(now, 0.0);
  // The triangle of frames that the direction lies in, and how near it is to each
  let base = min(floor(f.at), vec2f(f32(FRAMES - 2u)));
  let part = f.at - base;
  let upper = part.x + part.y > 1.0;
  let first = base + select(vec2f(0.0), vec2f(1.0), upper);
  let second = base + vec2f(1.0, 0.0);
  let third = base + vec2f(0.0, 1.0);
  let near = select(vec2f(1.0 - part.x - part.y, part.x), vec2f(part.x + part.y - 1.0, 1.0 - part.y), upper);
  let frames = vec3u(vec3f(first.x, second.x, third.x) + 16.0 * vec3f(first.y, second.y, third.y));
  let through = select(select(select(0.5, 0.45, t.kind == 2u), 0.33, t.kind == 0u), 0.03, dead(t));
  let shape = shape_of(t, normalize(-middle));
  return Out(globals.view_proj * vec4f(rel, 1.0), vec4f(in_frame(t.shape, f.q, first), in_frame(t.shape, f.q, second)), vec4f(in_frame(t.shape, f.q, third), motion_of(rel, vec3f(now - was, 0.0))),
    vec4u(frames, t.shape), vec4f(near.x, near.x + near.y, min(f.lod, 4.5), fade), rel, vec4f(own_green(t), through), vec2f(cos(t.turn), sin(t.turn)), corner, vec4f(f.deep, f.above, t.scale.x, shape.right), shape.own);
}
fn pixels_of(t: Tree) -> f32 {
  let height = forest.shapes[t.shape].z * t.scale.y;
  return height * forest.view.x / length(t.rel + vec3f(0.0, 0.0, height * 0.5));
}
@vertex fn vs(@location(15) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  return far_out(t, corner_of(i), fade, wind, pixels_of(t));
}
// Drawn at the crown's near side, which has the light: at every pixel where it was, but nearer. All in one draw without instances, of which each costs as
// much as many vertices
@vertex fn vs_small(@location(15) i: u32) -> Out {
  let placed = instances[i / 6u];
  var t = tree_of(placed.tree, trees[placed.tree]);
  t.scale.x *= placed.fade;
  let o = far_out(t, corner_of(array(0u, 1u, 2u, 2u, 1u, 3u)[i % 6u]), 0.0, placed.wind, pixels_of(t));
  return nearer(o, 1.0 - 0.5 * forest.shapes[t.shape].w * t.scale.x / length(o.rel));
}
fn nearer(o: Out, by: f32) -> Out {
  var out = o;
  out.rel = o.rel * by;
  out.position = globals.view_proj * vec4f(out.rel, 1.0);
  return out;
}
// A net of 4 by 5 cells over the crown's shape: the depth test can reject it before it is drawn, which a depth of each pixel's own forbids
@vertex fn vs_round(@location(15) i: u32, @location(0) tree: u32, @location(1) fade: f32, @location(2) wind: vec2f) -> Out {
  let t = tree_of(tree, trees[tree]);
  let cell = vec2u((i / 6u) % 4u, i / 24u);
  let at = cell + array(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(0u, 1u), vec2u(0u, 1u), vec2u(1u, 0u), vec2u(1u, 1u))[i % 6u];
  let corner = vec2f(at) / vec2f(4.0, 5.0) * 2.0 - 1.0;
  let o = far_out(t, corner, fade, wind, pixels_of(t));
  return nearer(o, 1.0 - (crown_before(t.shape, t.scale.x, corner, o.deep.y) - 0.5) / length(o.rel));
}

// Where in the pictures: of the three frames one by chance, by how near each is, which the temporal pass makes one; z under 0: outside of it
fn far_place(v: Out, dice: f32) -> vec3f {
  var p = v.b.xy; var frame = v.frames.z;
  if (dice < v.share.x) { p = v.a.xy; frame = v.frames.x; } else if (dice < v.share.y) { p = v.a.zw; frame = v.frames.y; }
  p = in_outline(v.own, v.deep.w, v.deep.y, p);
  return vec3f((vec2f(vec2u(frame % 16u, frame / 16u)) + p) / f32(FRAMES), 0.5 - max(abs(p.x - 0.5), abs(p.y - 0.5)));
}
@fragment fn fs(v: Out) -> GBuffer {
  let noise = noise_at(vec2u(v.position.xy));
  let at = far_place(v, noise.z);
  if (at.z < 0.0) { discard; }
  let color = textureSampleLevel(far_color, samp, at.xy, v.frames.w, v.share.z);
  if (color.a < 0.2 + 0.5 * noise.x || noise.y < -v.share.w) { discard; }
  let normal = textureSampleLevel(far_normal, samp, at.xy, v.frames.w, max(v.share.z - 1.0, 0.0)); // Half as fine
  // What lies behind the crown's skin has its shade, sun or not
  let behind = crown_before(v.frames.w, v.deep.z, v.corner, v.deep.y) - (normal.z * 2.0 - 1.0) * v.deep.x;
  let shade = mix(0.42, 0.88, exp(-max(behind, 0.0) / 0.6));
  let n = oct_decode(normal.xy);
  let turned = vec3f(n.x * v.turn.x - n.y * v.turn.y, n.x * v.turn.y + n.y * v.turn.x, n.z);
  return gbuffer_moving(tree_surface(color.rgb * shade, turned, normal.w, v.look.w, normalize(-v.rel), v.look.rgb), v.b.zw);
}
