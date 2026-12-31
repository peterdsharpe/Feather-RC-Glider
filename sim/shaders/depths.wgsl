// The distances along the view [m] at half the picture's size (a quarter at the low level), and that by halves: for the passes that look around in the picture.
// Each keeps one of the four above it, not their mean, which would lie on no surface.

@group(1) @binding(0) var depth: texture_depth_2d;
@group(1) @binding(1) var finer: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

@fragment fn first(v: Full) -> @location(0) vec4f {
  let p = vec2i(v.position.xy);
  let d = textureLoad(depth, min(p * i32(globals.focus.w) + (p.yx & vec2i(1)), vec2i(globals.size.xy) - 1), 0);
  return vec4f(select(globals.lens.z / d, 1e6, d == 0.0));
}
@fragment fn next(v: Full) -> @location(0) vec4f {
  let p = vec2i(v.position.xy);
  return textureLoad(finer, min(p * 2 + (p.yx & vec2i(1)), vec2i(textureDimensions(finer)) - 1), 0);
}
