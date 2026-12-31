// Boulders on the meadow and by the stream (render/src/stones.rs): each one of a few shapes, by its place, size and turn.

struct Stone {
  @location(0) place: vec4f, // World axes, on the ground, and its greatest width [m]
  @location(1) turn: vec4f,  // About the vertical, sine and cosine; how flat it is; a number of its own
  @location(2) shape: u32,
};
struct Laying { rel: vec3f, normal: vec3f, up: f32, hollow: f32 };
// `p`: a place on a stone of width 1, and how hollow it is there; `n`: the normal
fn laying(s: Stone, p: vec4f, n: vec3f) -> Laying {
  let scale = s.place.w * vec3f(1.0, 1.0, s.turn.z);
  let turned = mat3x3f(vec3f(s.turn.y, s.turn.x, 0.0), vec3f(-s.turn.x, s.turn.y, 0.0), vec3f(0.0, 0.0, 1.0));
  let own = p.xyz * scale + vec3f(0.0, 0.0, 0.18 * scale.z); // Its foot is in the ground
  return Laying(s.place.xyz - globals.eye.xyz + turned * own, normalize(turned * (n / scale)), own.z, p.w);
}
