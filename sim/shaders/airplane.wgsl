// The airplane. (A stand-in: a box as wide as the wing and as long as the boom.)
struct Part { matrix: mat4x4f, before: mat4x4f }; // Geometry axes to rel, now and in the last frame (from this frame's eye)
struct Out { @builtin(position) position: vec4f, @location(0) rel: vec3f, @location(1) moved: vec3f, @location(2) normal: vec3f };

fn corner(i: u32) -> array<vec3f, 2> {
  let q = array(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[i % 6u];
  let f = (i / 6u) % 6u;
  let s = select(-1.0, 1.0, f % 2u == 0u);
  var p = vec3f(q, s);
  var n = vec3f(0, 0, s);
  if (f / 2u == 1u) { p = p.zxy; n = n.zxy; } else if (f / 2u == 2u) { p = p.yzx; n = n.yzx; }
  let wing = i < 36u;
  let half = select(vec3f(0.42, 0.004, 0.004), vec3f(0.09, 0.73, 0.004), wing);
  let center = select(vec3f(0.27, 0.0, 0.0), vec3f(0.09, 0.0, 0.03), wing);
  return array(center + p * half, n);
}
