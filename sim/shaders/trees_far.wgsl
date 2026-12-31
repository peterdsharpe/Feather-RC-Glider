// A tree from afar: a card toward the eye (or the sun, for its shadow) that shows the picture taken from nearest there. It stands `ahead` of the
// crown's middle, as a share of its depth: before the eye where the crown's near side is, so that this side has the shadow map's light.
struct Far { rel: vec3f, q: vec3f, at: vec2f, lod: f32 };
fn far_card(t: Tree, corner: vec2f, toward: vec3f, pixels: f32, ahead: f32) -> Far {
  // `toward` and the card in the tree's own axes, as it was grown
  let d = normalize(max(turned(toward, -t.turn) / t.scale.xxy, vec3f(-1e9, -1e9, 0.0)) + vec3f(0.0, 0.0, 1e-4));
  let w = view_from(d, t.shape);
  let q = (w.right * corner.x * w.half.x + w.up * corner.y * w.half.y) * 1.03;
  let rel = t.rel + turned((middle_of(t.shape) + q + d * w.half.z * ahead) * t.scale.xxy, t.turn);
  let height = f32(textureDimensions(far_color).y / FRAMES);
  return Far(rel, q, frame_place(d), log2(max(height / max(pixels, 0.5), 1.0)));
}
struct Seen { color: vec4f, normal: vec4f };
fn far_look(shape: u32, q: vec3f, at: vec2f, lod: f32, dice: vec2f) -> Seen {
  // Of the four frames round the direction one by chance, by how near each is: the temporal pass makes them one
  let frame = vec2u(clamp(floor(at + dice), vec2f(0.0), vec2f(f32(FRAMES - 1u))));
  let d = direction_of(frame);
  let w = view_from(d, shape);
  let p = vec2f(dot(q, w.right), dot(q, w.up)) / w.half.xy;
  if (any(abs(p) > vec2f(1.0))) { return Seen(vec4f(0.0), vec4f(0.0)); }
  let uv = (vec2f(frame) + vec2f(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y)) / f32(FRAMES);
  let level = min(lod, 4.5);
  let normal_level = max(level - 1.0, 0.0); // Half as fine
  return Seen(textureSampleLevel(far_color, samp, uv, shape, level), textureSampleLevel(far_normal, samp, uv, shape, normal_level));
}
fn corner_of(i: u32) -> vec2f { return vec2f(f32(i & 1u), f32(i >> 1u)) * 2.0 - 1.0; }
