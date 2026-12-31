// Flowers and seed heads: small meshes on the culms' tips.
struct Head {
  @location(0) at: vec4f,
  @location(1) axis: vec4f,
  @location(2) moved: vec2f,
  @location(3) tint: vec4f,
  @location(4) far: f32,
  @location(5) p: vec3f,
  @location(6) n: vec3f,
  @location(7) color: vec4f, // Albedo as its square root, how much light comes through
};
fn head_turn(h: Head) -> mat3x3f {
  let z = h.axis.xyz;
  let x = normalize(cross(vec3f(0.0, 1.0, 0.03), z));
  let y = cross(z, x);
  let c = cos(h.axis.w); let s = sin(h.axis.w);
  return mat3x3f(x * c + y * s, y * c - x * s, z);
}
