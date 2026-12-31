// The light from around, smoothed over the neighbours on the same surface and over the last frames.

@group(1) @binding(0) var light: texture_2d<f32>;
@group(1) @binding(1) var open: texture_2d<f32>;
@group(1) @binding(2) var light_before: texture_2d<f32>;
@group(1) @binding(3) var open_before: texture_2d<f32>; // Its last number: over how many frames
@group(1) @binding(4) var motion: texture_2d<f32>;

struct Around { @location(0) light: vec4f, @location(1) open: vec4f };

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

@fragment fn fs(v: Full) -> Around {
  let pixel = vec2i(v.position.xy);
  let size = vec2i(textureDimensions(light));
  let here = textureLoad(open, pixel, 0);
  let z = here.z;
  if (z > 9e5) { return Around(textureLoad(light, pixel, 0), here); }
  var sum = vec4f(0.0);
  var bent = vec3f(0.0);
  var weight = 0.0;
  for (var k = 0; k < 5; k++) {
    let q = clamp(pixel + array(vec2i(0, 0), vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1))[k], vec2i(0), size - 1);
    let o = textureLoad(open, q, 0);
    let w = exp(-abs(o.z - z) / z * 60.0);
    sum += textureLoad(light, q, 0) * w;
    bent += oct_decode(o.xy) * w;
    weight += w;
  }
  sum /= weight;
  let full = min(pixel * i32(globals.focus.w) + (pixel.yx & vec2i(1)), vec2i(globals.size.xy) - 1);
  let was = v.uv - textureLoad(motion, full, 0).xy;
  if (any(was < vec2f(0.0)) || any(was > vec2f(1.0)) || globals.clock.y < 1.0) { return Around(sum, vec4f(oct_encode(normalize(bent)), z, 1.0)); }
  // Of the four around it in the last frame, those at the same distance
  let at = was * vec2f(size) - 0.5;
  let f = fract(at);
  var old = vec4f(0.0);
  var old_bent = vec3f(0.0);
  var frames = 0.0;
  var share = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2i(k & 1, k >> 1);
    let q = clamp(vec2i(floor(at)) + o, vec2i(0), size - 1);
    let b = textureLoad(open_before, q, 0);
    let w = mix(1.0 - f.x, f.x, f32(o.x)) * mix(1.0 - f.y, f.y, f32(o.y)) * select(0.0, 1.0, abs(b.z - z) < z * 0.06 + 0.02);
    old += textureLoad(light_before, q, 0) * vec4f(vec3f(globals.focus.y), 1.0) * w;
    old_bent += oct_decode(b.xy) * w;
    frames += b.w * w;
    share += w;
  }
  if (share < 0.05) { return Around(sum, vec4f(oct_encode(normalize(bent)), z, 1.0)); }
  let n = min(frames / share + 1.0, 16.0);
  return Around(mix(old / share, sum, 1.0 / n), vec4f(oct_encode(normalize(mix(old_bent / share, bent / weight, 1.0 / n))), z, n));
}
