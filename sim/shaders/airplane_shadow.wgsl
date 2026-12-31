@group(2) @binding(0) var<uniform> moving: Moving;
struct Cast { @builtin(position) position: vec4f };
@vertex fn vs(v: In) -> Cast { return Cast(to_cascade(placed(0u, v, vec3f(0.0)).rel)); }
// The film takes 11 percent of the light, by its two faces' reflection (airplane_film.wgsl): so many of the map's texels are in its shadow
@fragment fn fs(v: Cast) {
  let p = vec2u(v.position.xy);
  if ((p.x * 2u + p.y * 5u) % 9u != 0u) { discard; }
}
