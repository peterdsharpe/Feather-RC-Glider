// The sun's shadows from the cascades.

fn cascade_of(distance: f32) -> i32 {
  for (var i = 0; i < 4; i++) { if (distance < globals.cascade_far[i]) { return i; } }
  return -1;
}
// The share of the sun that reaches a point of a surface: 0 in shadow
fn sun_visibility(rel: vec3f, normal: vec3f, pixel: vec2u) -> f32 {
  let i = cascade_of(length(rel));
  if (i < 0) { return 1.0; }
  let texel = globals.cascade_texel[i];
  let p = globals.cascades[i] * vec4f(rel + normal * texel * 1.5, 1.0);
  let uv = vec2f(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y);
  let turn = noise_at(pixel).x * 2.0 * PI;
  let size = 1.0 / vec2f(textureDimensions(shadow_map));
  var lit = 0.0;
  for (var k = 0; k < 8; k++) {
    let r = sqrt((f32(k) + 0.5) / 8.0) * 1.8;
    let a = f32(k) * 2.39996 + turn;
    lit += textureSampleCompareLevel(shadow_map, samp_shadow, uv + r * vec2f(cos(a), sin(a)) * size, i, p.z);
  }
  return lit / 8.0;
}
