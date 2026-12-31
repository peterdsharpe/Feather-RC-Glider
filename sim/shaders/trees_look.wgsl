// How a tree's matter goes into the G-buffer, near and far: each tree with its own shade of green.
fn tree_surface(albedo: vec3f, normal: vec3f, open: f32, through: f32, toward: vec3f, t: Tree) -> Surface {
  let own = mix(vec3f(0.80, 0.84, 0.95), vec3f(1.28, 1.14, 0.95), t.seed.y) * (0.82 + 0.36 * t.seed.x);
  // Needles and leaves turn every way: seen along the crown's edge they do not become a mirror
  let n = normalize(normal + toward * max(0.45 - dot(normal, toward), 0.0));
  var s = surface(albedo * select(vec3f(1.0), own, through > 0.02), n, select(0.8, 0.92, through > 0.02));
  s.kind = KIND_LEAF;
  s.through = through;
  s.occlusion = open;
  return s;
}
