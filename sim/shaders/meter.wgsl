// What the exposure goes by (render/src/eye.rs): how many places of the picture are how bright, and the light that falls on the land.

struct Meter { bins: array<atomic<u32>, 64>, light: array<u32, 4> }; // Bins: half a stop each, from 2^-22 kcd/m^2; light: floats, red, green and blue [klx]
@group(1) @binding(0) var<storage, read_write> meter: Meter;
@group(1) @binding(1) var small: texture_2d<f32>; // One of shaders/glare.wgsl's sizes

@compute @workgroup_size(8, 8) fn count(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(small);
  if (any(id.xy >= size)) { return; }
  let c = luminance(textureLoad(small, id.xy, 0).rgb) / globals.lens.w / night_gain();
  // The middle counts for more
  let q = (vec2f(id.xy) + 0.5) / vec2f(size) * 2.0 - 1.0;
  let weight = u32(16.0 * exp(-1.5 * dot(q, q)) + 1.0);
  atomicAdd(&meter.bins[u32(clamp((log2(max(c, 1e-9)) + 22.0) * 2.0, 0.0, 63.0))], weight);
  if (id.x == 0u && id.y == 0u) {
    // Of the land within some 3 km, not of the place alone: who stands in a cloud's shadow still looks into a sunny valley
    let here = vec3f(0.0);
    var open = 0.0;
    for (var k = 0; k < 32; k++) { open += cloud_light(3000.0 * sqrt((f32(k) + 0.5) / 32.0) * vec3f(cos(f32(k) * 2.39996), sin(f32(k) * 2.39996), 0.0)) / 32.0; }
    let light = (sun_light(here) * open * max(globals.light.z, 0.4) + sky_irradiance(vec3f(0.0, 0.0, 1.0))) / night_gain();
    for (var k = 0; k < 3; k++) { meter.light[k] = bitcast<u32>(light[k]); }
  }
}
