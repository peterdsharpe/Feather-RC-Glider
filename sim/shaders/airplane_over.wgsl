// The far picture of the airplane laid over the world: at each pixel the mean of all its texels there, light and cover alike.
@group(1) @binding(0) var<uniform> window: vec4f; // Its corner and side on the screen [px], and texels to a pixel
@group(1) @binding(1) var picture: texture_2d<f32>;
@group(1) @binding(2) var picture_depth: texture_depth_multisampled_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let q = array(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1))[i];
  let p = (window.xy + q * window.z) * globals.size.zw;
  return vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.5, 1.0);
}
struct Over { @location(0) color: vec4f, @builtin(frag_depth) depth: f32 };
@fragment fn fs(@builtin(position) at: vec4f) -> Over {
  let n = i32(window.w);
  let corner = vec2i(floor(at.xy - window.xy)) * n;
  var sum = vec4f(0.0);
  var depth = 0.0;
  for (var y = 0; y < n; y++) { for (var x = 0; x < n; x++) {
    sum += textureLoad(picture, corner + vec2i(x, y), 0);
    depth = max(depth, textureLoad(picture_depth, corner + vec2i(x, y), 0));
  } }
  if (sum.a == 0.0) { discard; }
  return Over(sum / f32(n * n), depth);
}
