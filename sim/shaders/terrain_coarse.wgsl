// Heights that a sampler can filter, for the march of the mountains' shadow: the mean of what each texel covers.
@group(0) @binding(1) var a: texture_2d<f32>;
@group(0) @binding(2) var b: texture_2d<f32>;
@group(0) @binding(3) var c: texture_2d<f32>;
struct Out { @builtin(position) position: vec4f, @location(0) @interpolate(flat) layer: u32 };
@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) layer: u32) -> Out {
  return Out(vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0), layer);
}
fn mean(t: texture_2d<f32>, p: vec2f) -> f32 {
  let n = vec2i(textureDimensions(t));
  let q = p / 1536.0 * vec2f(n);
  let i = vec2i(floor(q - 0.5));
  var sum = 0.0;
  for (var k = 0; k < 4; k++) { sum += textureLoad(t, clamp(i + vec2i(k & 1, k >> 1u), vec2i(0), n - 1), 0).x; }
  return sum / 4.0;
}
@fragment fn fs(v: Out) -> @location(0) f32 {
  switch v.layer {
    case 0u: { return mean(a, v.position.xy); }
    case 1u: { return mean(b, v.position.xy); }
    default: { return mean(c, v.position.xy); }
  }
}
