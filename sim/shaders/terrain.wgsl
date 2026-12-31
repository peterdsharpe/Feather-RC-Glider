// The ground. (A stand-in: a flat plain with a grid.)
struct Out { @builtin(position) position: vec4f, @location(0) rel: vec3f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  let c = array(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1))[i % 6u];
  let q = i / 6u;
  let g = (vec2f(f32(q % 64u), f32(q / 64u)) + c) / 32.0 - 1.0;
  let far = sign(g) * (exp(abs(g) * 8.0) - 1.0) * 2.0;
  let rel = vec3f(far, -globals.eye.z);
  return Out(globals.view_proj * vec4f(rel, 1.0), rel);
}
@fragment fn fs(v: Out) -> GBuffer {
  let world = v.rel.xy + globals.eye.xy;
  let line = min(abs(fract(world / 10.0 + 0.5) - 0.5) * 10.0, vec2f(1.0));
  let grid = 1.0 - smoothstep(0.02, 0.06, min(line.x, line.y));
  return gbuffer(surface(mix(vec3f(0.045, 0.085, 0.02), vec3f(0.2), grid * 0.5), vec3f(0, 0, 1), 0.9), v.rel, vec3f(0.0));
}
