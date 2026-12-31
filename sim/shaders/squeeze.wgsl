// A texture's mip as BC7 blocks, a quarter of its size: all in mode 6, one line through the colors of a block with sixteen steps on it.
@group(0) @binding(0) var picture: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<vec4u>;

fn encoded(c: vec4f) -> vec4f { // sRGB's curve, as the block's numbers are read through it again
  let v = clamp(c.rgb, vec3f(0.0), vec3f(1.0));
  return vec4f(select(1.055 * pow(v, vec3f(1.0 / 2.4)) - 0.055, 12.92 * v, v <= vec3f(0.0031308)), c.a);
}
// Seven bits a channel, and one more that all four share
fn rounded(e: vec4f) -> vec4u {
  let v = clamp(e, vec4f(0.0), vec4f(1.0)) * 255.0;
  let even = vec4u(clamp(round(v / 2.0), vec4f(0.0), vec4f(127.0)));
  let odd = vec4u(clamp(round((v - 1.0) / 2.0), vec4f(0.0), vec4f(127.0)));
  let a = v - vec4f(even * 2u);
  let b = v - vec4f(odd * 2u + 1u);
  return select(odd * 2u + 1u, even * 2u, dot(a, a) <= dot(b, b));
}
fn put(block: ptr<function, vec4u>, at: ptr<function, u32>, value: u32, count: u32) {
  let word = *at / 32u;
  let bit = *at % 32u;
  (*block)[word] |= value << bit;
  if (bit + count > 32u) { (*block)[word + 1u] |= value >> (32u - bit); }
  *at += count;
}
fn squeeze(id: vec2u, curve: bool) {
  let size = textureDimensions(picture);
  let across = (size.x + 3u) / 4u;
  if (id.x >= across || id.y >= (size.y + 3u) / 4u) { return; }
  var c: array<vec4f, 16>;
  var mean = vec4f(0.0);
  for (var i = 0u; i < 16u; i++) {
    c[i] = textureLoad(picture, min(id * 4u + vec2u(i % 4u, i / 4u), size - 1u), 0);
    if (curve) { c[i] = encoded(c[i]); }
    mean += c[i] / 16.0;
  }
  var axis = vec4f(0.5, 0.6, 0.4, 0.45);
  for (var k = 0; k < 5; k++) {
    var next = vec4f(1e-6);
    for (var i = 0u; i < 16u; i++) { next += (c[i] - mean) * dot(c[i] - mean, axis); }
    axis = normalize(next);
  }
  var low = 0.0;
  var high = 0.0;
  for (var i = 0u; i < 16u; i++) {
    let t = dot(c[i] - mean, axis);
    low = min(low, t);
    high = max(high, t);
  }
  var a = rounded(mean + axis * low);
  var b = rounded(mean + axis * high);
  let line = vec4f(b) - vec4f(a);
  let long = max(dot(line, line), 1e-6);
  var steps: array<u32, 16>;
  for (var i = 0u; i < 16u; i++) { steps[i] = u32(clamp(round(dot(c[i] * 255.0 - vec4f(a), line) / long * 15.0), 0.0, 15.0)); }
  if (steps[0] > 7u) { // The first step is written with three bits
    let swap = a; a = b; b = swap;
    for (var i = 0u; i < 16u; i++) { steps[i] = 15u - steps[i]; }
  }
  var block = vec4u(0u);
  var at = 0u;
  put(&block, &at, 64u, 7u);
  for (var k = 0; k < 4; k++) { put(&block, &at, a[k] >> 1u, 7u); put(&block, &at, b[k] >> 1u, 7u); }
  put(&block, &at, a.x & 1u, 1u);
  put(&block, &at, b.x & 1u, 1u);
  put(&block, &at, steps[0], 3u);
  for (var i = 1u; i < 16u; i++) { put(&block, &at, steps[i], 4u); }
  let row = (across + 15u) / 16u * 16u; // A copy's rows begin at multiples of 256 bytes
  blocks[id.y * row + id.x] = block;
}
@compute @workgroup_size(8, 8) fn color(@builtin(global_invocation_id) id: vec3u) { squeeze(id.xy, true); }
@compute @workgroup_size(8, 8) fn plain(@builtin(global_invocation_id) id: vec3u) { squeeze(id.xy, false); }
