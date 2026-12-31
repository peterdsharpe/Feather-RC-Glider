// How a tree's matter goes into the G-buffer, near and far: each tree with its own shade of green.
fn tree_surface(albedo: vec3f, normal: vec3f, open: f32, through: f32, t: Tree) -> Surface {
  let own = mix(vec3f(0.80, 0.84, 0.95), vec3f(1.28, 1.14, 0.95), t.seed.y) * (0.82 + 0.36 * t.seed.x);
  var s = surface(albedo * select(vec3f(1.0), own, through > 0.02), normal, 0.62);
  s.kind = KIND_LEAF;
  s.through = through;
  s.occlusion = open;
  return s;
}
