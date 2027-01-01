// A grown tree seen from every frame's direction, for its pictures from afar: an instance a frame.
@group(0) @binding(0) var samp: sampler;
@group(0) @binding(1) var<uniform> forest: Forest;
@group(0) @binding(2) var spray_color: texture_2d_array<f32>;
@group(0) @binding(3) var spray_normal: texture_2d_array<f32>;
@group(0) @binding(4) var<uniform> shape: vec4u;

struct Out {
  @builtin(position) position: vec4f,
  @location(0) n: vec4f,
  @location(1) along: vec3f,
  @location(2) puff: vec4f,
  @location(3) uv: vec2f,
  @location(4) @interpolate(flat) layer: u32,
  @location(5) @interpolate(flat) toward: vec3f,
  @location(6) deep: f32,
};
@vertex fn vs(v: Vertex, @builtin(instance_index) i: u32) -> Out {
  let frame = vec2u(i % FRAMES, i / FRAMES);
  let d = direction_of(frame);
  let w = view_from(d, shape.x);
  let q = v.p - middle_of(shape.x);
  let p = vec3f(dot(q, w.right), dot(q, w.up), dot(q, d)) / w.half;
  let uv = (vec2f(frame) + vec2f(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y)) / f32(FRAMES);
  return Out(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.5 + 0.49 * p.z, 1.0), v.n, v.along.xyz, v.puff, v.uv, v.what.x, d, p.z);
}
struct Two { @location(0) albedo: vec4f, @location(1) normal: vec4f };
@fragment fn fs(v: Out) -> Two {
  let cover = spray_cover(v.uv, v.layer);
  let m = matter(vec3f(0.0), v.n, v.along, v.puff, v.uv, v.layer, v.toward);
  if (cover < 0.4) { discard; }
  return Two(vec4f(m.albedo, 1.0), vec4f(oct_encode(m.normal), 0.5 + 0.5 * v.deep, m.open));
}
