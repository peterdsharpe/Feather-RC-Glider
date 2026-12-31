@group(1) @binding(0) var<storage, read> shapes: array<vec4f>; // Of each vertex its place, and its normal
@group(2) @binding(0) var colors: texture_2d_array<f32>;
@group(2) @binding(1) var shapes_of_materials: texture_2d_array<f32>;

struct Out {
  @builtin(position) position: vec4f,
  @location(0) rel: vec3f,
  @location(1) normal: vec3f,
  @location(2) up: f32,     // Over the ground [m]
  @location(3) hollow: f32,
  @location(4) @interpolate(flat) number: f32,
};
@vertex fn vs(s: Stone, @builtin(vertex_index) i: u32) -> Out {
  let l = laying(s, shapes[2u * i + s.shape], shapes[2u * i + s.shape + 1u].xyz);
  return Out(globals.view_proj * vec4f(l.rel, 1.0), l.rel, l.normal, l.up, l.hollow, s.turn.w);
}

@fragment fn fs(v: Out) -> GBuffer {
  let n = normalize(v.normal);
  let p = v.rel + globals.eye.xyz;
  let dx = dpdx(p);
  let dy = dpdy(p);
  // The rock's picture from the side that it faces most; between two sides by chance, which the frames after one another even out
  let side = pow(abs(n), vec3f(6.0));
  let chance = noise_at(vec2u(v.position.xy)).x * (side.x + side.y + side.z);
  var u = vec3f(0.0, 1.0, 0.0);
  var w = vec3f(0.0, 0.0, 1.0);
  if (chance < side.z) { u = vec3f(1.0, 0.0, 0.0); w = vec3f(0.0, 1.0, 0.0); } else if (chance < side.z + side.y) { u = vec3f(1.0, 0.0, 0.0); }
  let own = 13.0 * v.number;
  let m = material(colors, shapes_of_materials, MAT_ROCK, vec2f(dot(p, u), dot(p, w)) * 1.3 + own, vec2f(dot(dx, u), dot(dx, w)) * 1.3, vec2f(dot(dy, u), dot(dy, w)) * 1.3);
  let at = vec2f(dot(p, u), dot(p, w));
  // Limestone, pale where it is fresh; lichen makes it dark grey, with ochre spots, and moss grows at its foot and on the back of old ones
  let coarse = smooth_noise(at * 2.3 + own);
  let fine = smooth_noise(at * 9.0 + own);
  let spots = smooth_noise(at * 34.0);
  let old = smoothstep(0.15, 0.75, v.number);
  var albedo = mix(vec3f(0.31, 0.305, 0.285), vec3f(0.22, 0.215, 0.20), v.number) * (0.35 + 0.65 * m.color);
  albedo = mix(albedo, vec3f(0.085, 0.085, 0.08), smoothstep(0.50, 0.78, 0.55 * coarse + 0.45 * fine) * old * 0.8);
  albedo = mix(albedo, vec3f(0.27, 0.19, 0.065), smoothstep(0.72, 0.9, 0.7 * spots + 0.3 * coarse) * old * 0.6);
  let moss = smoothstep(0.45, 0.8, fine * 0.5 + coarse * 0.3 + 0.35 * exp(-v.up / 0.12) + 0.25 * smoothstep(0.3, 0.95, n.z) * old) * (0.25 + 0.6 * old);
  albedo = mix(albedo, vec3f(0.075, 0.085, 0.026), moss);
  let slope = (u * m.slope.x + w * m.slope.y) * 1.7;
  var s = surface(albedo * (1.0 - 0.45 * v.hollow), normalize(n - (slope - n * dot(n, slope))), mix(clamp(m.roughness, 0.55, 0.95), 0.95, moss));
  s.occlusion = (0.55 + 0.45 * smoothstep(-0.02, 0.25, v.up)) * (1.0 - 0.5 * v.hollow) * (0.75 + 0.25 * m.height);
  return gbuffer(s, v.rel, vec3f(0.0));
}
