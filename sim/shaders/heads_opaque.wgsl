struct Out {
  @builtin(position) position: vec4f,
  @location(0) rel: vec3f,
  @location(1) normal: vec3f,
  @location(2) color: vec4f,
  @location(3) @interpolate(flat) moved: vec2f,
  @location(4) @interpolate(flat) far: f32,
};
@vertex fn vs(h: Head) -> Out {
  let turn = head_turn(h);
  let rel = h.at.xyz + turn * h.p * h.at.w;
  return Out(globals.view_proj * vec4f(rel, 1.0), rel, turn * h.n, vec4f(h.color.rgb * h.color.rgb * h.tint.rgb, h.color.a), h.moved, h.far);
}
@fragment fn fs(v: Out) -> GBuffer {
  var n = normalize(v.normal);
  n = select(-n, n, dot(n, v.rel) < 0.0);
  n = normalize(mix(n, vec3f(0.0, 0.0, 1.0), 0.15 + 0.7 * v.far));
  var s = surface(v.color.rgb, n, mix(0.65, 0.95, v.far));
  s.kind = KIND_LEAF;
  s.through = v.color.a;
  return gbuffer(s, v.rel, vec3f(v.moved, 0.0));
}
