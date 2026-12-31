// Light scattered in the lens and the eye. It falls off as 1 / angle^2 (Vos and van den Berg, CIE 135/1, 1999), so that every doubling of the
// angle holds the same share of it: the picture at half the size, a quarter and so on, blurred alike and summed with equal weights.
// Times the exposure: white is 1.

@group(1) @binding(0) var finer: texture_2d<f32>;
@group(1) @binding(1) var wider: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

// Jimenez's 13 looks, "Next Generation Post Processing in Call of Duty" (2014)
fn halved(uv: vec2f) -> vec3f {
  let t = 1.0 / vec2f(textureDimensions(finer));
  let look = array(vec3f(0, 0, 0.125), vec3f(-1, -1, 0.125), vec3f(1, -1, 0.125), vec3f(-1, 1, 0.125), vec3f(1, 1, 0.125), vec3f(-2, 0, 0.0625), vec3f(2, 0, 0.0625),
    vec3f(0, -2, 0.0625), vec3f(0, 2, 0.0625), vec3f(-2, -2, 0.03125), vec3f(2, -2, 0.03125), vec3f(-2, 2, 0.03125), vec3f(2, 2, 0.03125));
  var c = vec3f(0.0);
  for (var k = 0; k < 13; k++) { c += textureSampleLevel(finer, samp, uv + look[k].xy * t, 0.0).rgb * look[k].z; }
  return c;
}
@fragment fn first(v: Full) -> @location(0) vec4f {
  // A half float ends at 65 kcd/m^2 x 1000, the sun's disc is some 1,500,000: what is as bright as can be is taken to be the sun
  let c = halved(v.uv);
  let sun = globals.sun.w * 0.8 / (PI * 0.00465 * 0.00465);
  let clipped = smoothstep(15000.0, 60000.0, luminance(c)) * step(-0.01, globals.sun.z); // By night the moon is, and is no more than that
  return vec4f(min(c * mix(1.0, sun / 60000.0, clipped) * globals.lens.w, vec3f(60000.0)), 1.0);
}
@fragment fn down(v: Full) -> @location(0) vec4f { return vec4f(halved(v.uv), 1.0); }
@fragment fn up(v: Full) -> @location(0) vec4f {
  let t = 1.0 / vec2f(textureDimensions(wider));
  var c = vec3f(0.0);
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    c += textureSampleLevel(wider, samp, v.uv + vec2f(vec2i(x, y)) * t, 0.0).rgb * f32((2 - abs(x)) * (2 - abs(y))) / 16.0;
  } }
  return vec4f(textureSampleLevel(finer, samp, v.uv, 0.0).rgb + c, 1.0);
}
