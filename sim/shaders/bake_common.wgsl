// For passes that draw once, before there is a frame: the little of common.wgsl that trees.wgsl and trees_mesh.wgsl call.
struct Globals { eye: vec4f };
const globals = Globals(vec4f(0.0));
const PI = 3.14159265359;
fn hash2(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let r = q + dot(q, q.yx + 33.33);
  return fract((r.x + r.y) * r.x);
}
fn oct_encode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let q = select((1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0)), p, n.z >= 0.0);
  return q * 0.5 + 0.5;
}
