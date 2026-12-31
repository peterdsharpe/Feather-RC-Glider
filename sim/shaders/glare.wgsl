// Light scattered in the lens and the eye. It falls off as 1 / angle^2 (Vos and van den Berg, CIE 135/1, 1999), so that every doubling of the
// angle holds the same share of it: the picture at a quarter of the size, an eighth and so on, blurred alike and summed with equal weights.

@group(1) @binding(0) var finer: texture_2d<f32>;
@group(1) @binding(1) var wider: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

// Five looks, each the mean of four texels: all sixteen under a texel of a quarter of the size (Bjorge, "Bandwidth-Efficient Rendering", 2015)
fn halved(uv: vec2f) -> vec3f {
  let t = 1.0 / vec2f(textureDimensions(finer));
  var c = textureSampleLevel(finer, samp, uv, 0.0).rgb * 0.5;
  for (var k = 0; k < 4; k++) { c += textureSampleLevel(finer, samp, uv + (vec2f(vec2i(k & 1, k >> 1)) * 2.0 - 1.0) * t, 0.0).rgb * 0.125; }
  return c;
}
@fragment fn first(v: Full) -> @location(0) vec4f {
  // The sky draws the sun's disc at 60,000 kcd/m^2 at the most (atmosphere.wgsl), a high sun's is some 1,500,000
  let c = halved(v.uv);
  let sun = globals.sun.w * 0.8 / (PI * 0.00465 * 0.00465);
  let clipped = smoothstep(15000.0, 60000.0, luminance(c) / globals.lens.w) * step(-0.01, globals.sun.z); // By night the moon is, and is no more than that
  return vec4f(min(c * mix(1.0, sun / 60000.0, clipped), vec3f(60000.0)), 1.0);
}
@fragment fn down(v: Full) -> @location(0) vec4f { return vec4f(halved(v.uv), 1.0); }
@fragment fn up(v: Full) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(wider));
  var c = vec3f(0.0);
  for (var k = 0; k < 4; k++) { c += textureSampleLevel(wider, samp, v.uv + (vec2f(vec2i(k & 1, k >> 1)) - 0.5) * t, 0.0).rgb * 0.25; }
  return vec4f(textureSampleLevel(finer, samp, v.uv, 0.0).rgb + c, 1.0);
}
