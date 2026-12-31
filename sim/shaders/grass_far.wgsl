// A blade from afar, a triangle: as shaders/grass_place.wgsl has written it.
struct Written { root: vec4f, tip: vec4f, color: u32, side: u32, moved: u32, more: u32 };
@group(1) @binding(0) var<storage, read> written: array<Written>;
@vertex fn vs_far(@builtin(vertex_index) i: u32) -> Out {
  let w = written[i / 3u];
  let b = Blade(w.root, w.tip, unpack4x8unorm(w.color), unpack2x16float(w.side), unpack2x16float(w.moved), unpack4x8unorm(w.more));
  var o = blade_out(b, i % 3u, 1u);
  let turn = (b.more.y - 0.5) * 6.2832;
  o.up = normalize(vec3f(vec2f(cos(turn), sin(turn)) * f32(u32(b.more.x * 255.0 + 0.5) >> 3u) / 31.0 * 1.5, 1.0));
  return o;
}
