// A tree's mesh: bark, and cards with pictures of sprays.
struct Vertex {
  @location(0) p: vec3f,
  @location(1) n: vec4f,     // w: how open to the sky
  @location(2) along: vec4f, // w: how much it swings
  @location(3) puff: vec4f,  // Out of the crown; w: lighter or darker
  @location(4) uv: vec2f,
  @location(5) what: vec4u,  // Layer, phase
};
struct Placed { @location(6) tree: u32, @location(7) fade: f32, @location(8) wind: vec2f };

struct Matter { albedo: vec3f, normal: vec3f, open: f32, through: f32 };

const BARK = 8u;
// How much a spray covers there; bark all. Mips thin out what is thinner than their texels: some of its cover back
fn spray_cover(uv: vec2f, layer: u32) -> f32 {
  let gx = dpdx(uv); let gy = dpdy(uv);
  if (layer >= BARK) { return 1.0; }
  let side = f32(textureDimensions(spray_color).x);
  return textureSampleGrad(spray_color, samp, uv, layer, gx, gy).a * (1.0 + 0.16 * max(log2(side * max(length(gx), length(gy))), 0.0));
}
// What the mesh is made of at a point, in the tree's own axes; `toward`: to the eye
fn matter(p: vec3f, n: vec4f, along: vec3f, puff: vec4f, uv: vec2f, layer: u32, toward: vec3f) -> Matter {
  let gx = dpdx(uv); let gy = dpdy(uv);
  if (layer >= BARK) {
    // Scales and cracks along the trunk: the ground colors from photographs, grey-brown with a touch of red; maples greyer
    let q = vec2f(uv.x * 9.0, uv.y * 16.0 * 3.5);
    let crack = abs(bark_noise(q * vec2f(1.0, 0.45))) + 0.5 * abs(bark_noise(q * 2.3));
    let base = select(vec3f(0.115, 0.082, 0.062), vec3f(0.135, 0.120, 0.098), layer > BARK);
    let c = base * (0.55 + 0.9 * saturate(crack * 1.4));
    let side = normalize(cross(n.xyz, along));
    return Matter(c, normalize(n.xyz + side * (bark_noise(q + 7.0) * 0.45) + along * bark_noise(q * 1.7 + 3.0) * 0.25), n.w, 0.0);
  }
  let color = textureSampleGrad(spray_color, samp, uv, layer, gx, gy);
  let m = textureSampleGrad(spray_normal, samp, uv, layer, gx, gy);
  let b = m.xyz * 2.0 - 1.0;
  let a = normalize(along);
  var face = normalize(n.xyz);
  let across = normalize(cross(a, face));
  var s = across * b.x + a * b.y + face * b.z;
  s = select(s - 2.0 * dot(s, face) * face, s, dot(face, toward) > 0.0);
  // A needle's normal says little of how a bough takes the light: most of it comes from the crown's shape; a broad leaf's says more
  let soft = normalize(s + puff.xyz * select(1.1, 0.55, (layer & 2u) == 2u));
  let albedo = color.rgb * exp2(puff.w * 0.55);
  return Matter(albedo, soft, n.w, m.a);
}
fn bark_noise(p: vec2f) -> f32 {
  let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), u.x), mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + 1.0), u.x), u.y) * 2.0 - 1.0;
}
