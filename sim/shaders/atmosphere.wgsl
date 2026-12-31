// The clear air's light. (A stand-in: a blue gradient and a white sun. The functions are what the other shaders call.)

// Of the sun at a rel position, before clouds and shadows [klx]
fn sun_light(rel: vec3f) -> vec3f {
  let up = globals.sun.z;
  return globals.sun.w * exp(-0.12 * vec3f(0.6, 1.0, 2.2) / max(up + 0.03, 0.02)) * smoothstep(-0.03, 0.02, up);
}
// The sky's luminance in a direction [kcd/m^2]; with the sun's disc or without
fn sky_luminance(dir: vec3f, with_sun: bool) -> vec3f {
  let day = smoothstep(-0.2, 0.2, globals.sun.z);
  var c = mix(vec3f(6.5, 7.2, 8.0), vec3f(1.1, 2.4, 5.6), pow(saturate(dir.z), 0.45)) * day;
  if (dir.z < 0.0) { c = mix(c, vec3f(1.6, 1.8, 1.6) * day, saturate(-dir.z * 8.0)); }
  let m = dot(dir, globals.sun.xyz);
  c += sun_light(vec3f(0.0)) * 0.04 * pow(saturate(m), 64.0);
  if (with_sun && m > 0.99998) { c += sun_light(vec3f(0.0)) * 500.0; }
  return c;
}
// The sky's irradiance on a surface [klx]
fn sky_irradiance(normal: vec3f) -> vec3f { return PI * mix(sky_luminance(vec3f(0.0, 0.0, -1.0), false), sky_luminance(vec3f(0.3, 0.0, 0.8), false), 0.5 + 0.5 * normal.z); }
// A luminance seen at `rel` through the air between
fn through_air(color: vec3f, rel: vec3f, uv: vec2f) -> vec3f {
  let t = exp(-length(rel) / globals.weather.z * 3.0);
  return mix(sky_luminance(normalize(vec3f(rel.xy, max(rel.z, 0.0) + 1.0)), false), color, t);
}
// What the clouds let through of the sun at a place
fn cloud_light(rel: vec3f) -> f32 { return 1.0; }
