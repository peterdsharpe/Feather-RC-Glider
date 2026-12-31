// The far picture of the airplane, where it lies on the screen.
struct Window {
  place: vec4f,  // Its corner and side [px], and texels to a pixel
  covered: vec4f, // The part of it that the airplane can cover: its corners [px]
  middle: vec4f, // The airplane's middle, rel; and in the last frame, from this frame's eye
  before: vec4f,
};
@group(1) @binding(0) var<uniform> window: Window;
@group(1) @binding(1) var picture: texture_2d<f32>;
@group(1) @binding(2) var picture_depth: texture_depth_multisampled_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let q = array(vec2f(0, 0), vec2f(1, 0), vec2f(1, 1), vec2f(0, 0), vec2f(1, 1), vec2f(0, 1))[i];
  let p = mix(window.covered.xy, window.covered.zw, q) * globals.size.zw;
  let middle = globals.view_proj * window.middle;
  return vec4f(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, middle.z / middle.w, 1.0);
}
