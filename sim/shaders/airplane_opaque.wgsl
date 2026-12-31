@group(1) @binding(0) var<uniform> part: Part;
@vertex fn vs(@builtin(vertex_index) i: u32) -> Out {
  let c = corner(i);
  let rel = (part.matrix * vec4f(c[0], 1.0)).xyz;
  let was = (part.before * vec4f(c[0], 1.0)).xyz;
  return Out(globals.view_proj * vec4f(rel, 1.0), rel, rel - was, (part.matrix * vec4f(c[1], 0.0)).xyz);
}
@fragment fn fs(v: Out) -> GBuffer { return gbuffer(surface(vec3f(0.55, 0.32, 0.12), normalize(v.normal), 0.5), v.rel, v.moved); }
