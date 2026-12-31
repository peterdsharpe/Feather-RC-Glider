@vertex fn vs(b: Blade, @builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return to_cascade(blade_point(b, i, 3u, 1.3).at);
}
