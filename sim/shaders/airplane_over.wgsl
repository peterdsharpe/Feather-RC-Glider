// The far picture of the airplane laid over the world: at each pixel the mean of all its texels there, light and cover alike.
struct Over { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fs(@builtin(position) at: vec4f) -> Over {
  let n = i32(window.place.w);
  let corner = vec2i(floor(at.xy - window.place.xy)) * n;
  var sum = vec4f(0.0);
  var depth = 0.0; // Its nearest
  for (var y = 0; y < n; y++) { for (var x = 0; x < n; x++) {
    sum += textureLoad(picture, corner + vec2i(x, y), 0);
    depth = max(depth, textureLoad(picture_depth, corner + vec2i(x, y), 0));
  } }
  if (sum.a == 0.0) { discard; }
  return Over(sum / f32(n * n), depth);
}
