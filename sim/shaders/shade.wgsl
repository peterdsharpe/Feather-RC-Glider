// How a surface answers light: for the lighting pass and for whatever is drawn forward.

fn ggx(nh: f32, a: f32) -> f32 { let d = nh * nh * (a * a - 1.0) + 1.0; return a * a / (PI * d * d); }
fn smith(nl: f32, nv: f32, a: f32) -> f32 {
  let l = nv * sqrt(nl * nl * (1.0 - a * a) + a * a);
  let v = nl * sqrt(nv * nv * (1.0 - a * a) + a * a);
  return 0.5 / max(l + v, 1e-5);
}
fn schlick(f0: vec3f, c: f32) -> vec3f { return f0 + (1.0 - f0) * pow(1.0 - c, 5.0); }
// What a rough mirror throws back of an even sky, as x * f0 + y (Karis's fit to the split sum)
fn mirror_share(roughness: f32, nv: f32) -> vec2f {
  let r = roughness * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04);
  let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  return vec2f(-1.04, 1.04) * a + r.zw;
}

// The light round a surface other than the sun's
struct Around {
  sky: f32,       // Share of the sky it sees
  open: vec3f,    // Where the opening is
  light: vec3f,   // Irradiance from the things that hide the rest [klx]
  mirror: vec4f,  // What stands in the mirrored ray, and how surely (0: the sky)
};

// Of the things that hide the sky no more is known than that they are lit like the surface itself: light goes to and fro between them
// (Jimenez et al., "Practical Realtime Strategies for Accurate Indirect Occlusion", 2016)
fn to_and_fro(open: f32, albedo: vec3f) -> vec3f {
  let a = 2.0404 * albedo - 0.3324;
  let b = -4.7951 * albedo + 0.6417;
  let c = 2.7552 * albedo + 0.6903;
  return max(vec3f(open), ((open * a + b) * open + c) * open);
}

// The sky's and the surroundings' light toward `view` from a mirror of a roughness, without its tint
fn mirrored(s: Surface, around: Around, view: vec3f, roughness: f32) -> vec3f {
  let ray = reflect(-view, s.normal);
  let a = roughness * roughness;
  let nv = max(dot(s.normal, view), 1e-3);
  let open = saturate(pow(nv + around.sky, exp2(-16.0 * a - 1.0)) - 1.0 + around.sky); // Lagarde and de Rousiers (2014)
  let sky = sky_reflection(normalize(mix(ray, around.open, a)), roughness) * open + around.light / PI * (1.0 - open);
  return mix(sky, around.mirror.rgb, around.mirror.a * open);
}

// Luminance toward `view` [kcd/m^2]. `sun`: illuminance square to its light, shadows in it [klx]
fn shade_in(s: Surface, view: vec3f, sun: vec3f, around: Around) -> vec3f {
  if (s.kind == KIND_GLOW) { return min(s.albedo * s.coat * 64.0 * night_gain(), vec3f(60000.0)); }
  let l = globals.light.xyz;
  let h = normalize(l + view);
  let nv = max(abs(dot(s.normal, view)), 1e-3);
  let side = dot(s.normal, l);
  let nl = saturate(side);
  let nh = saturate(dot(s.normal, h));
  let vh = saturate(dot(view, h));
  let a = max(s.roughness * s.roughness, 0.0047); // The sun's own width
  let f0 = mix(vec3f(0.04), s.albedo, s.metal);
  // What the microfacets throw back once, and the rest of it after more than one bounce (Fdez-Aguera, 2019)
  let share = mirror_share(s.roughness, nv);
  let once = f0 * share.x + share.y;
  let all = saturate(share.x + share.y);
  let mean = f0 + (1.0 - f0) / 21.0;
  let more = once * mean / (1.0 - mean * (1.0 - all)) * (1.0 - all);
  // A plant's rough surface is a crowd of leaves, that hide one another's glints
  let shown = 1.0 - select(0.0, 0.96 * smoothstep(0.5, 0.9, s.roughness) * (1.0 - s.coat), s.kind == KIND_LEAF);
  let gain = (1.0 + more / max(once, vec3f(1e-4))) * shown;
  let body = s.albedo * (1.0 - s.metal) * (1.0 - once - more);

  var c = ggx(nh, a) * smith(nl, nv, a) * schlick(f0, vh) * gain * nl * sun;
  c += body / PI * nl * sun;
  c += body / PI * (sky_irradiance(around.open) * to_and_fro(around.sky, body) + around.light);
  c += (once + more) * mirrored(s, around, view, s.roughness) * shown;
  if (s.kind == KIND_LEAF) {
    // Light that has gone through a leaf is greener and yellower than what is thrown back, and goes on in its direction a little more than elsewhere
    let tint = s.albedo * mix(vec3f(1.05, 1.15, 0.6), vec3f(1.0), s.coat) * s.through;
    let onward = 0.7 + 0.9 * pow(saturate(dot(-l, view)), 4.0);
    c += tint / PI * (saturate(-side) * onward * sun + sky_irradiance(-around.open) * around.sky);
  }
  if (s.kind == KIND_COATED) {
    let f = schlick(vec3f(0.04), nv).x * s.coat;
    let coat = 0.0064; // Roughness 0.08
    let glint = ggx(nh, coat) * smith(nl, nv, coat) * schlick(vec3f(0.04), vh).x * s.coat * nl * sun;
    c = c * (1.0 - f) * (1.0 - f) + glint + f * mirrored(s, around, view, 0.08);
  }
  return c;
}

// The same where nothing more is known than the share of the sky that is seen
fn shade(s: Surface, view: vec3f, sun: vec3f, ambient: f32) -> vec3f { return shade_in(s, view, sun, Around(ambient, s.normal, vec3f(0.0), vec4f(0.0))); }
