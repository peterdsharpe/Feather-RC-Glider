// From luminance to the screen: glare, exposure, the film's curve, and what a lens and a film leave on a picture.

@group(1) @binding(0) var hdr: texture_2d<f32>;
@group(1) @binding(1) var glare: texture_2d<f32>;
@group(1) @binding(2) var motion: texture_2d<f32>;

const GLARE = 0.0035; // Share of the light that each doubling of the angle takes; an eye's is 0.013, a clean lens's a few thousandths
const GLARE_SIZES = 6.0;
const LOCAL = 0.1; // Of the stops by which a part differs from the middle, how many are taken back (judged)
const COLOR = 1.33;

override SIMPLE: bool = false; // At the low level: `stretch` follows

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

// The film. A toe that gives the mid tones a camera's contrast, and a long shoulder (Reinhard's, white at 9) in which a cloud's sunlit side of 40
// kcd/m^2 stays apart from its middle of 25. Channels are mixed a little before the curve and unmixed after it, which is AgX's way (Troy
// Sobotka's, Benjamin Wrensch's numbers) of letting strong light lose its color. Judged against photographs of Urnerboden by day.
fn film(color: vec3f) -> vec3f {
  let mixed = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104) * color;
  // With x 1.7 times that and e = x (x / (x + 0.25))^0.8, the curve is (e (1 + e / 81) / (1 + e))^(1 / 2.2). As a fraction in the root of x it is
  // right to 1.1 of 255 and takes no powers, which were a third of this pass on Intel's graphics
  let r = sqrt(1.7 * max(mixed, vec3f(0.0)));
  let y = saturate3(r * (0.09364 + 3.00159 * r) / (1.0 + r * (0.72006 + 2.6992 * r)));
  let back = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  let s = back * y;
  return saturate3(mix(vec3f(luminance(s)), s, COLOR));
}
fn squash(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }

@fragment fn fs(v: Full) -> @location(0) vec4f {
  // Sharpened as far as no neighbour is overshot (after AMD's RCAS), more where motion has softened it
  let t = globals.out_size.zw;
  var moved = 1.0;
  if (!SIMPLE) { moved = saturate(length(textureSampleLevel(motion, samp_point, v.uv, 0.0).xy * globals.out_size.xy)); }
  let m = squash(textureSampleLevel(hdr, samp, v.uv, 0.0).rgb);
  let a = squash(textureSampleLevel(hdr, samp, v.uv + vec2f(t.x, 0.0), 0.0).rgb);
  let b = squash(textureSampleLevel(hdr, samp, v.uv - vec2f(t.x, 0.0), 0.0).rgb);
  let c = squash(textureSampleLevel(hdr, samp, v.uv + vec2f(0.0, t.y), 0.0).rgb);
  let d = squash(textureSampleLevel(hdr, samp, v.uv - vec2f(0.0, t.y), 0.0).rgb);
  let low = min(min(a, b), min(c, d));
  let high = max(max(a, b), max(c, d));
  let room = max(-min(low / max(4.0 * high, vec3f(1e-4)), (1.0 - high) / max(4.0 - 4.0 * low, vec3f(1e-4))), vec3f(-0.1875));
  let k = max(room.r, max(room.g, room.b)) * select(mix(0.45, 0.6, moved), 0.45, globals.picture.y > 0.5);
  let s = max((m + k * (a + b + c + d)) / (1.0 + 4.0 * k), vec3f(0.0));
  var color = s / max(1.0 - max(s.r, max(s.g, s.b)), 1e-4);

  let night = globals.picture.z;
  let near_by = textureSampleLevel(glare, samp, v.uv, 0.0).rgb;
  color = color * (1.0 - GLARE * GLARE_SIZES) + near_by * GLARE;
  // An eye gets used to each part of what it sees a little by itself: a meadow in a cloud's shadow and the cloud both keep their relief
  color *= clamp(pow(max(luminance(near_by) / GLARE_SIZES, 1e-3) / 0.3, -LOCAL * (1.0 - night)), 0.6, 1.7);
  // Toward the corners less light comes through a lens: by the cosine's fourth power, here half of that, as a lens is made
  let q = (v.uv * 2.0 - 1.0) * vec2f(globals.lens.y, 1.0) * min(globals.lens.x, 0.45);
  color *= 1.0 / (1.0 + dot(q, q));
  color *= globals.white.rgb;
  // By moonlight an eye sees no colors, and blue brighter than red (Purkinje)
  color = mix(color, dot(color, vec3f(0.05, 0.45, 0.5)) * vec3f(0.65, 0.92, 1.45), night * 0.8);

  let noise = noise_at(vec2u(v.position.xy)).rgb - 0.5;
  let shown = film(color);
  let grain = (noise.r + noise.g) * select(0.012, 0.004, SIMPLE) * sqrt(max(shown.g, 0.02)) * (1.0 - shown.g);
  return vec4f(shown + grain + noise / 255.0, 1.0);
}

// At the low level all that is done at the size as rendered, and only this at the canvas's: here `hdr` is what fs has made
@fragment fn stretch(v: Full) -> @location(0) vec4f {
  return vec4f(textureSampleLevel(hdr, samp, v.uv, 0.0).rgb + (noise_at(vec2u(v.position.xy)).rgb - 0.5) / 255.0, 1.0);
}
