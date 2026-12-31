// The ground's tiles: a grid that goes over into the next coarser one toward the edge of its reach.

@vertex fn vs(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> Out {
  let t = tiles[i];
  var grid = vec2f(f32(v % 33u), f32(v / 33u));
  let flat_ = t.corner + grid * t.step - globals.eye.xy;
  let over = globals.eye.z - ground_under_eye();
  let far = sqrt(dot(flat_, flat_) + over * over);
  let morph = saturate((far / t.reach - 0.8) / 0.18);
  grid -= fract(grid * 0.5) * 2.0 * morph;
  let world = t.corner + grid * t.step;
  let rel = vec3f(world - globals.eye.xy, height_of(world, log2(t.step / 0.5) + morph) - globals.eye.z);
  return Out(globals.view_proj * vec4f(rel, 1.0), rel);
}
@fragment fn fs(v: Out) -> GBuffer { return gbuffer(ground_surface(v.rel), v.rel, vec3f(0.0)); }
@fragment fn fs_low(v: Out) -> GBuffer { return gbuffer(ground_low(v.rel, vec2u(v.position.xy)), v.rel, vec3f(0.0)); }
