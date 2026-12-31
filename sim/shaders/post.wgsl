// From luminance to the screen: glare, exposure, the film's curve, and what a lens and a film leave on a picture.

@group(1) @binding(0) var hdr: texture_2d<f32>;
@group(1) @binding(1) var glare: texture_2d<f32>;

const GLARE = 0.0035; // Share of the light that each doubling of the angle takes; an eye's is 0.013, a clean lens's a few thousandths
const GLARE_SIZES = 7.0;
const CONTRAST = 1.3;
const COLOR = 1.25;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

// The film: contrast round middle grey as of a camera's own pictures, a shoulder that lets a sunlit cloud come near to white, and AgX's way (Troy
// Sobotka's, Benjamin Wrensch's numbers) of letting strong light lose its color: channels mixed a little before the curve, and unmixed after it.
// A meadow in the sun of 2.5 kcd/m^2 comes out near sRGB (105, 120, 60), a cloud of 22 near 235: as in photographs of alpine meadows.
fn film(color: vec3f) -> vec3f {
  let mixed = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104) * color;
  let e = 0.18 * pow(max(mixed, vec3f(0.0)) / 0.18, vec3f(CONTRAST));
  let y = pow(1.0 - pow(1.0 + 0.4 * 1.15 * e, vec3f(-2.5)), vec3f(1.0 / 2.2));
  let back = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  let s = back * y;
  return saturate3(mix(vec3f(luminance(s)), s, COLOR));
}
fn squash(c: vec3f) -> vec3f { return c / (1.0 + max(c.r, max(c.g, c.b))); }

@fragment fn fs(v: Full) -> @location(0) vec4f {
  // Sharpened as far as no neighbour is overshot (after AMD's RCAS), more where motion has softened it
  let t = globals.out_size.zw;
  let e = globals.lens.w;
  let middle = textureSampleLevel(hdr, samp_point, v.uv, 0.0);
  let m = squash(middle.rgb * e);
  let a = squash(textureSampleLevel(hdr, samp_point, v.uv + vec2f(t.x, 0.0), 0.0).rgb * e);
  let b = squash(textureSampleLevel(hdr, samp_point, v.uv - vec2f(t.x, 0.0), 0.0).rgb * e);
  let c = squash(textureSampleLevel(hdr, samp_point, v.uv + vec2f(0.0, t.y), 0.0).rgb * e);
  let d = squash(textureSampleLevel(hdr, samp_point, v.uv - vec2f(0.0, t.y), 0.0).rgb * e);
  let low = min(min(a, b), min(c, d));
  let high = max(max(a, b), max(c, d));
  let room = max(-min(low / max(4.0 * high, vec3f(1e-4)), (1.0 - high) / max(4.0 - 4.0 * low, vec3f(1e-4))), vec3f(-0.1875));
  let k = max(room.r, max(room.g, room.b)) * select(mix(0.45, 0.8, middle.a), 0.45, globals.picture.y > 0.5);
  let s = max((m + k * (a + b + c + d)) / (1.0 + 4.0 * k), vec3f(0.0));
  var color = s / max(1.0 - max(s.r, max(s.g, s.b)), 1e-4);

  color = color * (1.0 - GLARE * GLARE_SIZES) + textureSampleLevel(glare, samp, v.uv, 0.0).rgb * GLARE;
  // Toward the corners less light comes through a lens: by the cosine's fourth power, here half of that, as a lens is made
  let q = (v.uv * 2.0 - 1.0) * vec2f(globals.lens.y, 1.0) * min(globals.lens.x, 0.45);
  color *= 1.0 / (1.0 + dot(q, q));
  // By moonlight an eye sees no colors, and blue brighter than red (Purkinje)
  let night = globals.picture.z;
  color = mix(color, dot(color, vec3f(0.05, 0.45, 0.5)) * vec3f(0.62, 0.9, 1.6), night * 0.8);

  let noise = noise_at(vec2u(v.position.xy)).rgb - 0.5;
  let shown = film(color);
  let grain = (noise.r + noise.g) * 0.012 * sqrt(max(shown.g, 0.02)) * (1.0 - shown.g);
  return vec4f(shown + grain + noise / 255.0, 1.0);
}
