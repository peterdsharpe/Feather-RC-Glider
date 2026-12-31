struct Out {
  @builtin(position) position: vec4f,
  @location(0) rel: vec3f,
  @location(1) along: vec3f,
  @location(2) @interpolate(flat) side: vec2f,
  @location(3) color: vec4f,
  @location(4) at: vec4f,    // t, across, how far, height over the canopy's
  @location(5) motion: vec2f,
  @location(6) @interpolate(flat) kind: u32,
  @location(7) @interpolate(flat) up: vec3f, // Of the canopy that it stands in
};
fn blade_out(b: Blade, i: u32, rows: u32) -> Out {
  let p = blade_point(b, i, rows, 1.0);
  let height = (p.at.z - b.root.z) / max(b.more.w * 0.8, 0.03);
  return Out(globals.view_proj * vec4f(p.at, 1.0), p.at, p.along, b.side, vec4f(b.color.rgb * b.color.rgb, b.color.a), vec4f(p.t, p.across, b.more.z, height), motion_of(p.at, vec3f(b.moved, 0.0) * p.t * p.t), blade_kind(b), vec3f(0.0, 0.0, 1.0));
}
@vertex fn vs(b: Blade, @builtin(vertex_index) i: u32) -> Out { return blade_out(b, i, u32(b.more.y * 16.0 + 0.5)); }
@fragment fn fs(v: Out) -> GBuffer {
  let side = vec3f(v.side, 0.0);
  let along = normalize(v.along);
  let view = normalize(-v.rel);
  let far = v.at.z;
  var n = normalize(cross(side, along));
  n = select(-n, n, dot(n, view) > 0.0);
  // Folded along its middle, as grass leaves are; round as a stem
  n = normalize(n + side * v.at.y * select(0.45, 0.9, v.kind == 2u));
  // Its neighbors' light evens it out: toward the side that has the sun, so that a leaf against the light stays one. And far off a stroke stands
  // for many leaves, whose mean faces up: one blade after another goes over to that
  let sunny = select(-1.0, 1.0, dot(n, globals.light.xyz) > 0.0);
  let whole = fract(v.side.x * 917.3) < 0.9 * smoothstep(0.0, 0.6, far);
  n = normalize(mix(n, vec3f(0.0, 0.0, sunny), 0.32));
  if (whole) { n = normalize(mix(n, v.up, 0.8)); }
  n = no_mirror(n, view);
  let t = v.at.x;
  var color = v.color.rgb;
  // Paler and yellower at the sheath, dry at the very tip
  color = mix(color * vec3f(1.25, 1.12, 1.1), color, smoothstep(0.0, 0.35, t));
  color = mix(color, vec3f(0.26, 0.20, 0.10), smoothstep(0.80, 1.0, t) * 0.5 * v.color.a * (1.0 - far));
  let rib = exp(-pow(v.at.y * 5.0, 2.0)) * (1.0 - smoothstep(0.0, 0.15, far));
  color *= 1.0 + select(0.22, 0.5, v.kind == 3u) * rib;
  // Down in the canopy little light comes: of the sky always; of the sun, where the shadow map has no blades, here
  let deep = max(1.0 - v.at.w, 0.0);
  let sky = 0.62 * exp(-0.6 * deep);
  let sun = exp(-0.9 * deep / clamp(globals.light.z + 0.5, 0.6, 1.0));
  color *= mix(1.0, sun, smoothstep(2.5, 5.5, length(v.rel)));
  // Waxy, but ribbed and bent, and the broad ones veined and hairy: their glints go wide
  var s = surface(color, n, mix(select(0.66, 0.76, v.kind == 3u), 0.95, saturate(far * 6.0)));
  s.kind = KIND_LEAF;
  s.through = select(0.6, 0.25, v.kind == 2u);
  s.occlusion = sky;
  return gbuffer_moving(s, v.motion);
}
