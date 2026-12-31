// Boulders on the meadow and by the stream (render/src/stones.rs): each one of a few shapes, by its place, size and turn.

struct Stone {
  place: vec3f, // World axes, on the ground [m]
  size: f32,    // Its greatest width [m]
  turn: vec2f,  // About the vertical: sine and cosine
  squash: f32,  // How flat it lies
  shape: u32,   // Which one it is; the rest of the bits: a number of its own
};
@group(STONES_GROUP) @binding(0) var<storage, read> stones: array<Stone>;
@group(STONES_GROUP) @binding(1) var<storage, read> shapes: array<vec4f>; // Places on a stone of width 1, each shape's one after another; w: how hollow it is there
const SHAPE_PLACES = 642u;

struct Laying { rel: vec3f, normal: vec3f, own: vec3f, hollow: f32, number: f32, size: f32 };
fn laying(vertex: u32, instance: u32) -> Laying {
  let s = stones[instance];
  let first = (s.shape & 7u) * SHAPE_PLACES;
  let p = shapes[first + vertex];
  let packed = shapes[first + vertex + 8u * SHAPE_PLACES];
  let scale = vec3f(s.size, s.size, s.size * s.squash);
  let turned = mat3x3f(vec3f(s.turn.y, s.turn.x, 0.0), vec3f(-s.turn.x, s.turn.y, 0.0), vec3f(0.0, 0.0, 1.0));
  // A quarter of it is in the ground
  let rel = s.place - globals.eye.xyz + turned * (p.xyz * scale + vec3f(0.0, 0.0, 0.22 * scale.z));
  return Laying(rel, normalize(turned * (packed.xyz / scale)), p.xyz * scale, p.w, f32(s.shape >> 3u) / 8192.0, s.size);
}
