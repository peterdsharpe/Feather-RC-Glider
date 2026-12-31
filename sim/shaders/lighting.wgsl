// Light on every opaque surface, from the G-buffer; the sky where there is none.

@group(1) @binding(0) var g_albedo: texture_2d<f32>;
@group(1) @binding(1) var g_normal: texture_2d<f32>;
@group(1) @binding(2) var g_matter: texture_2d<f32>;
@group(1) @binding(3) var g_depth: texture_depth_2d;
@group(1) @binding(4) var occlusion: texture_2d<f32>; // Ambient, from the depth (shaders/occlusion.wgsl)

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let pixel = vec2u(v.position.xy);
  let depth = textureLoad(g_depth, pixel, 0);
  if (depth == 0.0) { return vec4f(sky_behind(ray_of(v.uv), v.uv), 0.0); }
  let rel = rel_of(v.uv, depth);
  let a = textureLoad(g_albedo, pixel, 0);
  let n = textureLoad(g_normal, pixel, 0);
  let m = textureLoad(g_matter, pixel, 0);
  let s = Surface(a.rgb, oct_decode(n.xy), n.z, m.x, a.a, m.y, m.z, u32(round(n.w * 3.0)));
  let ambient = min(s.occlusion, textureLoad(occlusion, pixel, 0).x);
  let sun = sun_light(rel) * cloud_light(rel) * terrain_shadow(rel) * sun_visibility(rel, s.normal, pixel);
  return vec4f(through_air(shade(s, normalize(-rel), sun, ambient), rel, v.uv), 1.0);
}
