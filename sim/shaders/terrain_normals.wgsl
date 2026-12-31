// The slopes east and north of a square of heights.
@group(0) @binding(0) var<uniform> cell: vec4f; // Its side [m]
@group(0) @binding(1) var heights: texture_2d<f32>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0); }
fn height(i: vec2i) -> f32 { return textureLoad(heights, clamp(i, vec2i(0), vec2i(textureDimensions(heights)) - 1), 0).x; }
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let i = vec2i(p.xy);
  // Over three rows, so that the survey's noise and its steps of a centimetre do not show
  var s = vec2f(0.0);
  for (var k = -1; k <= 1; k++) {
    let w = select(0.25, 0.5, k == 0);
    s += w * vec2f(height(i + vec2i(1, k)) - height(i + vec2i(-1, k)), height(i + vec2i(k, 1)) - height(i + vec2i(k, -1)));
  }
  return vec4f(s / (2.0 * cell.xy), 0.0, 0.0);
}
