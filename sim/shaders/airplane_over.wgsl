// The far picture of the airplane laid over the world: at each pixel the mean of all its texels there, light and cover alike. Its motion, one
// for the whole of it as it is but some pixels wide, goes a pixel farther, as the temporal pass takes that of a neighbour.
struct Over { @location(0) color: vec4f, @location(1) motion: vec2f, @builtin(frag_depth) depth: f32 };
@fragment fn fs(@builtin(position) at: vec4f) -> Over {
  let n = i32(window.place.w);
  let corner = vec2i(floor(at.xy - window.place.xy)) * n;
  var sum = vec4f(0.0);
  var depth = 0.0; // Its nearest
  for (var y = 0; y < n; y++) { for (var x = 0; x < n; x++) {
    sum += textureLoad(picture, corner + vec2i(x, y), 0);
    depth = max(depth, textureLoad(picture_depth, corner + vec2i(x, y), 0));
  } }
  if (sum.a == 0.0) {
    var beside = 0.0;
    for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { for (var k = 0; k < n; k++) {
      let q = corner + vec2i(x, y) * n + vec2i(k, (k * 7 + 3) % n);
      beside += textureLoad(picture, q, 0).a;
      depth = max(depth, textureLoad(picture_depth, q, 0));
    } } }
    if (beside == 0.0) { discard; }
  }
  let p = globals.view_proj_plain * window.middle;
  let now = vec2f(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w);
  depth = select(depth, at.z, depth == 0.0); // Film alone: it has none there; that of the airplane's middle
  // Never quite nothing, which would say: the sky's
  return Over(sum / f32(n * n), now - uv_before(window.middle.xyz, window.middle.xyz - window.before.xyz) + 1e-6, depth);
}
