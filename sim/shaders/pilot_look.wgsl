// His skin, eyes, hair and glasses close by, lit here over what the lighting pass has made of them: light goes into skin and comes out redder beside where it
// went in; hair shines along its strands and lets light through at its edge; an eye is a wet ball with the iris behind a lens.

struct Look { @location(0) color: vec4f, @location(1) motion: vec2f };
fn shown(v: Out, color: vec3f, cover: f32) -> Look {
  let clip = globals.view_proj * vec4f(v.rel, 1.0);
  return Look(vec4f(exposed(through_air(color, v.rel, vec2f(0.5, -0.5) * clip.xy / clip.w + 0.5)), 1.0) * cover, motion_of(v.rel, v.moved));
}
fn sun_at(v: Out, n: vec3f) -> vec4f { // Its light, and the share that no shadow takes
  let light = sun_light(v.rel) * cloud_light(v.rel) * terrain_shadow(v.rel);
  if (light.g <= 0.0 || dot(n, globals.light.xyz) < -0.4) { return vec4f(light, 0.0); }
  return vec4f(light, sun_visibility(v.rel, n, vec2u(v.position.xy)));
}

fn skin_light(v: Out, albedo: vec3f, n: vec3f, fine: vec3f, rough: f32, thin: f32) -> vec3f {
  let view = normalize(-v.rel);
  let l = globals.light.xyz;
  let sun = sun_at(v, n);
  let open = v.tint.a;
  // Red light goes farthest under the skin: it feels less of the pores, and reaches farther round into the shade
  let goes = vec3f(0.15, 0.08, 0.05);
  let side = vec3f(dot(n, l), dot(normalize(n + fine), l), dot(fine, l));
  let lit = saturate3((side + goes) / (1.0 + goes)) * pow(vec3f(sun.w), vec3f(0.9, 1.04, 1.07));
  var c = albedo / PI * lit * sun.rgb;
  let all = vec3f(luminance(albedo));
  c += albedo / PI * sky_irradiance(normalize(n + 0.5 * fine)) * mix(vec3f(open), to_and_fro(open, albedo), 0.45);
  // Ears and nostrils glow against the light
  let through = saturate(0.35 - 0.8 * dot(n, l)) * (0.4 + 0.6 * pow(saturate(dot(-l, view)), 2.0));
  c += thin * through * vec3f(0.15, 0.042, 0.020) / PI * sun.rgb * mix(0.35, 1.0, sun.w);
  // Two kinds of gloss: of the skin, and of the oil on it; hairs that lie over it, brows and roots, hide it
  let bare = mix(0.15, 1.0, smoothstep(0.015, 0.14, luminance(albedo)));
  let h = normalize(l + view);
  let nv = max(dot(fine, view), 0.03);
  let nl = saturate(dot(fine, l));
  let nh = saturate(dot(fine, h));
  let f = 0.028 + 0.972 * pow(1.0 - saturate(dot(view, h)), 5.0);
  let a = rough * rough;
  let b = a * 0.35;
  c += (0.80 * ggx(nh, a) * smith(nl, nv, a) + 0.20 * ggx(nh, b) * smith(nl, nv, b)) * f * nl * sun.rgb * sun.w * bare;
  let share = mirror_share(rough, nv);
  let hidden = saturate(open * 1.3 - 0.1);
  c += (0.028 * share.x + share.y * 0.75) * sky_reflection(reflect(-view, fine), rough) * hidden * hidden * bare;
  return c;
}

fn eye_light(v: Out) -> vec3f {
  let q = (v.uv - 0.5) * 2.4;
  let r = length(q);
  let l = globals.light.xyz;
  let view = normalize(-v.rel);
  let n = normalize(v.normal);
  let sun = sun_at(v, n);
  let open = v.tint.a;
  let look = normalize(v.way.xyz);
  // The cornea bulges: its normal leans out faster than the ball's
  let bulge = 0.9 * smoothstep(0.43, 0.30, r);
  let local = normalize(vec3f(q.x * (1.0 + bulge), sqrt(max(1.0 - r * r, 0.01)), q.y * (1.0 + bulge)));
  // Down to the iris, as the ray is bent by the water before it
  let into = refract(-look, local, 1.0 / 1.336);
  let deep = 0.16 * smoothstep(0.40, 0.25, r);
  let p = q + into.xz / max(-into.y, 0.25) * deep;
  let d = length(p);
  let iris = 0.345;
  let pupil = 0.125 + 0.05 * (1.0 - saturate(luminance(sun.rgb) * sun.w / 60.0));
  let angle = atan2(p.y, p.x);
  let fiber = soft_noise(vec2f(angle * 22.0 + 90.0, d * 9.0)) * 0.6 + soft_noise(vec2f(angle * 61.0 + 300.0, d * 14.0)) * 0.4;
  let t = saturate((d - pupil) / (iris - pupil));
  var brown = mix(vec3f(0.120, 0.060, 0.026), vec3f(0.062, 0.031, 0.016), t) * (0.55 + 0.95 * fiber);
  brown *= 1.0 - 0.75 * smoothstep(0.72, 1.0, t);
  brown *= smoothstep(pupil - 0.02, pupil + 0.03, d);
  let white = mix(vec3f(0.62, 0.55, 0.50), vec3f(0.55, 0.36, 0.30), smoothstep(0.45, 0.95, abs(q.x)));
  let edge = smoothstep(iris - 0.035, iris + 0.035, d);
  let albedo = mix(brown, white, edge);
  // Lids and lashes throw a soft shade on its upper part
  let shade = open * open * mix(0.45, 1.0, smoothstep(0.34, -0.10, q.y));
  let side = dot(n, l);
  var c = albedo / PI * (saturate((side + 0.25) / 1.25) * sun.rgb * sun.w * mix(0.5, 1.0, shade) + sky_irradiance(n) * shade);
  let h = normalize(l + view);
  let nv = max(dot(n, view), 0.02);
  let f = 0.022 + 0.978 * pow(1.0 - nv, 5.0);
  c = c * (1.0 - f) + f * sky_reflection(reflect(-view, n), 0.06) * saturate(shade * 1.2);
  let nl = saturate(dot(n, l));
  let a = 0.006;
  c += ggx(saturate(dot(n, h)), a) * smith(nl, nv, a) * f * nl * sun.rgb * sun.w * 0.6;
  return c;
}

@vertex fn vs_hair(v: Vertex) -> Out {
  var o = placed(v);
  o.sun = sun_visibility_simple(o.rel, normalize(o.normal), vec2u(0u)) * cloud_light(o.rel) * terrain_shadow(o.rel);
  return o;
}
fn hair_light(v: Out, t: Strand) -> vec3f {
  let view = normalize(-v.rel);
  let l = globals.light.xyz;
  var n = normalize(v.normal);
  let way = normalize(v.way.xyz);
  n = normalize(n - way * dot(n, way));
  let across = cross(way, n);
  n = normalize(n + across * t.round_ * 0.5);
  let sun = vec4f(sun_light(v.rel), v.sun);
  let open = v.tint.a;
  let tint = v.tint.rgb * v.tint.rgb * (0.4 + 1.2 * t.tone);
  let h = normalize(l + view);
  let lean = 0.22 * (t.tone - 0.5) + 0.16 * (v.way.w - 0.5);
  // The first gloss, from the strands' outside toward the root, white; the second, from within, farther up and in their color
  let w1 = normalize(way + n * (0.07 + lean));
  let w2 = normalize(way - n * (0.12 - lean));
  let c1 = dot(w1, h);
  let c2 = dot(w2, h);
  let s1 = pow(saturate(1.0 - c1 * c1), 60.0);
  let s2 = pow(saturate(1.0 - c2 * c2), 26.0);
  let side = saturate(dot(n, l) * 0.8 + 0.2);
  let f = 0.046 + 0.5 * pow(1.0 - saturate(dot(view, h)), 5.0);
  var c = (f * s1 * 0.20 + vec3f(0.050, 0.028, 0.017) * s2 * 0.13) * (0.3 + 1.4 * t.tone) * side * sun.rgb * sun.w * open;
  c += tint / PI * (side * sun.rgb * sun.w + sky_irradiance(n) * open);
  // The sky in them
  let up = normalize(reflect(-view, n) - way * dot(reflect(-view, n), way) * 0.6);
  c += vec3f(0.013, 0.011, 0.0095) * (0.5 + 1.0 * t.tone) * sky_reflection(up, 0.45) * open * open;
  // And what comes through their edge from behind
  c += vec3f(0.20, 0.10, 0.048) * pow(saturate(dot(-l, view)), 6.0) * 0.35 * sun.rgb * sun.w * open * (0.3 + 0.7 * smoothstep(0.5, 1.0, v.uv.y));
  return c;
}

@fragment fn fs(v: Out) -> Look {
  let n = normalize(v.normal);
  let color = textureSample(skin_color, samp, v.uv).rgb;
  let shape = textureSample(skin_shape, samp, v.uv);
  let g = grain(v);
  let own = v.way.w;
  if (v.kind == EYE) { return shown(v, eye_light(v), 1.0); }
  if (v.kind == HAND) {
    let tint = v.tint.rgb * v.tint.rgb;
    let skin = soft_noise(v.uv * 700.0) * 0.5 + soft_noise(v.uv * 170.0) * 0.5;
    return shown(v, skin_light(v, tint * (0.86 + 0.28 * skin), n, n, 0.5, 0.15), 1.0);
  }
  if (own > 0.5) {
    let fine = bent(n, g, (shape.xy * 2.0 - 1.0) * 1.3);
    return shown(v, skin_light(v, color, n, fine, shape.z, v.what.y), 1.0);
  }
  return shown(v, skin_light(v, v.tint.rgb * v.tint.rgb, n, n, 0.52, 0.0), 1.0);
}
@fragment fn fs_hair(v: Out) -> Look {
  let g = grain(v);
  if (v.kind == LASH) { return shown(v, vec3f(0.006, 0.005, 0.004) * sky_irradiance(vec3f(0.0, 0.0, 1.0)), lash(v, g)); }
  if (v.way.w == 0.5 && v.what.y > 0.9) { return shown(v, hair_light(v, Strand(1.0, 0.1, 0.0)) * 0.25, 1.0); }
  let t = strand(v, g);
  if (t.cover < 0.04) { discard; }
  return shown(v, hair_light(v, t), t.cover);
}
// Clear lenses: a faint mirror of the sky, of a greenish coat, and the sun's glint
@fragment fn fs_lens(v: Out) -> Look {
  let view = normalize(-v.rel);
  var n = normalize(v.normal);
  if (dot(n, view) < 0.0) { n = -n; }
  let c = max(dot(n, view), 0.03);
  let f = 0.018 + 0.98 * pow(1.0 - c, 5.0);
  let l = globals.light.xyz;
  let h = normalize(l + view);
  let sun = sun_light(v.rel) * cloud_light(v.rel) * terrain_shadow(v.rel);
  let nl = saturate(dot(n, l));
  let a = 0.01;
  let color = f * vec3f(0.85, 1.05, 0.95) * sky_reflection(reflect(-view, n), 0.04) + ggx(saturate(dot(n, h)), a) * smith(nl, c, a) * 0.02 * nl * sun;
  let look = shown(v, color, 1.0);
  return Look(vec4f(look.color.rgb, f + 0.015), look.motion);
}
