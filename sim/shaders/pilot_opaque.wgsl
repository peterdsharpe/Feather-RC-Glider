// What the G-buffer has of him: all of him from afar; close by his clothes and things, and under the light of pilot_look.wgsl his skin and hair.
// Each in a pipeline of its own, so that only the hair's has a `discard`, which would keep the graphics card from leaving out what is hidden.

fn finished(v: Out, s: Surface, g: Grain) -> GBuffer {
  var t = s;
  let face = normalize(cross(g.dy, g.dx)); // Toward the viewer
  let off = dot(t.normal, face);
  if (off < 0.02) { t.normal = normalize(t.normal + face * (0.04 - off)); }
  t.occlusion = v.tint.a;
  return gbuffer(t, v.rel, v.moved);
}

@fragment fn fs(v: Out) -> GBuffer {
  let g = grain(v);
  let n = normalize(v.normal);
  let pixel = max(length(g.ux), length(g.uy));
  let own = v.way.w;
  let cloth = textureSample(cloth_shape, samp, v.uv).xy * 2.0 - 1.0;
  var s = surface(v.tint.rgb * v.tint.rgb, n, v.what.y);
  if (v.kind == HOODIE || v.kind == CHINO) {
    s.normal = bent(n, g, cloth * vec2f(-1.0, 1.0) * select(1.2, 2.3 * v.way.x, v.kind == HOODIE));
    let near = 1.0 - smoothstep(0.0005, 0.0016, pixel);
    if (v.kind == CHINO) { // Twill
      s.albedo *= (1.0 + 0.10 * sin((v.uv.x + v.uv.y) * 3600.0) * near) * (0.94 + 0.12 * soft_noise(v.uv * 60.0));
    } else { // A smooth, fine knit; its gray borders have ribs
      s.albedo *= mix(0.97 + 0.06 * soft_noise(v.uv * 1900.0) * near, 1.0 + 0.16 * sin(v.uv.x * 1500.0) * near, own);
    }
  } else if (v.kind == COTTON) {
    s.albedo *= 1.0 + 0.07 * sin(v.uv.y * 600.0) * own * (1.0 - smoothstep(0.001, 0.004, pixel));
  } else if (v.kind == METAL) {
    s.metal = 1.0;
    if (own > 0.3 && own < 0.7) { s.albedo *= 0.55 + 0.9 * step(0.5, fract(v.uv.x * 210.0)); } // A zipper's teeth
  }
  return finished(v, s, g);
}
@fragment fn fs_bare(v: Out) -> GBuffer {
  let skin = textureSample(skin_color, samp, v.uv).rgb;
  var s = surface(select(v.tint.rgb * v.tint.rgb, skin, v.kind == SKIN && v.way.w > 0.5), normalize(v.normal), 0.5);
  if (v.kind == EYE) { s.albedo = vec3f(0.3); }
  return finished(v, s, grain(v));
}
@fragment fn fs_hair(v: Out) -> GBuffer {
  let g = grain(v);
  if (v.kind == LASH) {
    if (lash(v, g) < 0.5) { discard; }
  } else if (v.way.w != 0.5 || v.what.y < 0.9) {
    if (strand(v, g).cover < 0.5) { discard; }
  }
  return finished(v, surface(v.tint.rgb * v.tint.rgb, normalize(v.normal), 0.55), g);
}
