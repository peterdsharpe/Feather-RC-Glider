// Temporal antialiasing: this frame, jittered by less than a pixel, on what the last ones made, at the canvas's size.

@group(1) @binding(0) var now: texture_2d<f32>;
@group(1) @binding(1) var before: texture_2d<f32>;
@group(1) @binding(2) var motion: texture_2d<f32>;
@group(1) @binding(3) var depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

fn squash(c: vec3f) -> vec3f { return c / (1.0 + globals.lens.w * luminance(c)); }
fn unsquash(c: vec3f) -> vec3f { return c / max(1.0 - globals.lens.w * luminance(c), 1e-4); }

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let size = vec2i(globals.size.xy);
  let pixel = clamp(vec2i(v.uv * globals.size.xy), vec2i(0), size - 1);
  var nearest = 0.0;
  var at = pixel;
  var mean = vec3f(0.0);
  var square = vec3f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let q = clamp(pixel + vec2i(x, y), vec2i(0), size - 1);
    let d = textureLoad(depth, q, 0);
    if (d > nearest) { nearest = d; at = q; }
    let c = squash(textureLoad(now, q, 0).rgb);
    mean += c / 9.0;
    square += c * c / 9.0;
  } }
  var shift = textureLoad(motion, at, 0).xy;
  if (nearest == 0.0) { shift = v.uv - uv_before(ray_of(v.uv) * 1e5, vec3f(0.0)); }
  let uv = v.uv - shift;
  let c = squash(textureSampleLevel(now, samp, v.uv + globals.jitter.xy * vec2f(0.5, -0.5), 0.0).rgb);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || globals.clock.y < 1.0) { return vec4f(unsquash(c), 1.0); }
  let spread = 1.25 * sqrt(max(square - mean * mean, vec3f(0.0)));
  let old = clamp(squash(textureSampleLevel(before, samp, uv, 0.0).rgb), mean - spread, mean + spread);
  return vec4f(unsquash(mix(old, c, 0.08)), 1.0);
}
