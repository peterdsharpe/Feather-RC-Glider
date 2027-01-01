// What the G-buffer has of him: all of him from afar; close by his clothes and things, and under the light of pilot_look.wgsl his skin and hair
@fragment fn fs(v: Out) -> GBuffer {
  let g = grain(v);
  let face = normalize(cross(g.dy, g.dx)); // Toward the viewer
  var n = normalize(v.normal);
  let tint = v.tint.rgb * v.tint.rgb;
  let pixel = max(length(g.ux), length(g.uy));
  let own = v.way.w;
  let cloth = textureSample(cloth_shape, samp, v.uv);
  let skin = textureSample(skin_color, samp, v.uv).rgb;
  var s = surface(tint, n, v.what.y);
  s.occlusion = v.tint.a;
  if (v.kind == HOODIE || v.kind == CHINO) {
    n = bent(n, g, (cloth.xy * 2.0 - 1.0) * vec2f(-1.0, 1.0) * 1.25);
    s.occlusion *= cloth.z;
    let near = 1.0 - smoothstep(0.0005, 0.0016, pixel);
    if (v.kind == HOODIE) {
      // A smooth, fine knit; its gray borders have ribs
      s.albedo *= mix(0.97 + 0.06 * soft_noise(v.uv * 1900.0) * near, 1.0 + 0.16 * sin(v.uv.x * 1500.0) * near, own);
      s.roughness = v.what.y;
      s.kind = KIND_COATED;
      s.coat = 0.16 * (1.0 - own);
    } else {
      // Twill
      s.albedo *= (1.0 + 0.10 * sin((v.uv.x + v.uv.y) * 3600.0) * near) * (0.94 + 0.12 * soft_noise(v.uv * 60.0));
      s.roughness = 0.86;
    }
    s.albedo *= 0.55 + 0.45 * cloth.z;
  } else if (v.kind == COTTON) {
    s.albedo *= 1.0 + 0.07 * sin(v.uv.y * 600.0) * own * (1.0 - smoothstep(0.001, 0.004, pixel));
  } else if (v.kind == METAL) {
    s.metal = 1.0;
    if (own > 0.3 && own < 0.7) { s.albedo *= 0.55 + 0.9 * step(0.5, fract(v.uv.x * 210.0)); } // A zipper's teeth
  } else if (v.kind == SKIN && own > 0.5) {
    s.albedo = skin;
  } else if (v.kind == EYE) {
    s.albedo = vec3f(0.3);
  } else if (v.kind == HAIR) {
    if (own != 0.5 || v.what.y < 0.9) {
      let t = strand(v, g);
      if (t.cover < 0.35 + 0.3 * noise_at(vec2u(v.position.xy)).x) { discard; }
    }
    s.roughness = 0.55;
  } else if (v.kind == LASH) {
    if (lash(v, g) < 0.5) { discard; }
    s.roughness = 0.6;
  }
  s.normal = n;
  if (dot(s.normal, face) < 0.02) { s.normal = normalize(s.normal + face * (0.04 - dot(s.normal, face))); }
  return gbuffer(s, v.rel, v.moved);
}
