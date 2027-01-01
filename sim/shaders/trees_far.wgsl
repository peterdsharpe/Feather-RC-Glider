// A tree from afar: a card toward the eye (or the sun, for its shadow) that shows the pictures taken from nearest there.
struct Far { rel: vec3f, q: vec3f, at: vec2f, lod: f32, above: f32, deep: f32 }; // above: how much it is seen from there; deep: half its depth [m]
fn far_card(t: Tree, corner: vec2f, toward: vec3f, pixels: f32) -> Far {
  // `toward` and the card in the tree's own axes, as it was grown
  let d = normalize(max(turned(toward, -t.turn) / t.scale.xxy, vec3f(-1e9, -1e9, 0.0)) + vec3f(0.0, 0.0, 1e-4));
  let w = view_from(d, t.shape);
  let q = (w.right * corner.x * w.half.x + w.up * corner.y * w.half.y) * 1.03;
  let rel = t.rel + turned((middle_of(t.shape) + q) * t.scale.xxy, t.turn);
  let height = f32(textureDimensions(far_color).y / FRAMES);
  return Far(rel, q, frame_place(d), log2(max(height / max(pixels, 0.5), 1.0)), d.z, w.half.z * t.scale.x);
}
// Where a point of the card is in one frame's picture, from 0 to 1 within it
fn in_frame(shape: u32, q: vec3f, frame: vec2f) -> vec2f {
  let w = view_from(direction_of(vec2u(frame)), shape);
  return vec2f(0.5 + 0.5 * dot(q, w.right) / w.half.x, 0.5 - 0.5 * dot(q, w.up) / w.half.y);
}
// The outline of its own (`outline`), and of the card's right how it lies to the crown's waves
struct Shape { own: vec4f, right: f32 };
fn shape_of(t: Tree, toward: vec3f) -> Shape {
  let own = outline(t);
  let d = turned(toward, -t.turn);
  return Shape(own, dot(normalize(vec2f(-d.y, d.x) + vec2f(1e-5, 0.0)), outline_way(own)));
}
// A place in a frame's picture as that outline has it; from above the crown is as it was grown
fn in_outline(own: vec4f, right: f32, above: f32, p: vec2f) -> vec2f {
  let side = p.x - 0.5;
  return vec2f(0.5 + side / mix(girth(own, saturate(1.0 - p.y), right * sign(side)), 1.0, above * above), p.y);
}
fn corner_of(i: u32) -> vec2f { return vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0; }
