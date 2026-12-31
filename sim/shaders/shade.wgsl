// How a surface answers light: for the lighting pass and for whatever is drawn forward.

fn ggx(nh: f32, a: f32) -> f32 { let d = nh * nh * (a * a - 1.0) + 1.0; return a * a / (PI * d * d); }
fn smith(nl: f32, nv: f32, a: f32) -> f32 {
  let l = nv * sqrt(nl * nl * (1.0 - a * a) + a * a);
  let v = nl * sqrt(nv * nv * (1.0 - a * a) + a * a);
  return 0.5 / max(l + v, 1e-5);
}
fn schlick(f0: vec3f, c: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - c, 5.0); }

// Luminance toward `view` [kcd/m^2]. `sun`: illuminance square to its light, shadows in it [klx]; `ambient`: share of the sky it sees
fn shade(s: Surface, view: vec3f, sun: vec3f, ambient: f32) -> vec3f {
  if (s.kind == KIND_GLOW) { return s.albedo * s.coat * 64.0; }
  let l = globals.light.xyz;
  let h = normalize(l + view);
  let nv = max(dot(s.normal, view), 1e-3);
  let side = dot(s.normal, l);
  let nl = saturate(side);
  let a = max(s.roughness * s.roughness, 0.002);
  let f0 = mix(vec3f(0.04), s.albedo, s.metal);
  let diffuse = s.albedo * (1.0 - s.metal) / PI;
  let f = schlick(f0, saturate(dot(view, h)));
  var c = (diffuse * (1.0 - f) + ggx(saturate(dot(s.normal, h)), a) * smith(nl, nv, a) * f) * nl * sun;
  if (s.kind == KIND_LEAF) { c += diffuse * s.through * saturate(-side) * sun; }
  let mirror = reflect(-view, s.normal);
  let glance = schlick(f0, nv) * (1.0 - 0.7 * s.roughness);
  c += (diffuse * sky_irradiance(s.normal) + glance * sky_reflection(normalize(mix(mirror, s.normal, a)), s.roughness)) * ambient;
  return c;
}
