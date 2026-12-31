// The airplane in its far picture: lit here, not from the G-buffer. It does not shade itself: the shadow maps' texels there are wider than its wing.
@fragment fn fs(v: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let s = material(v, front);
  let center = moving.shapes[0].bones[0][3].xyz + globals.sun.xyz * 1.5; // Out of its own shadow
  let sun = sun_light(v.rel) * cloud_light(v.rel) * sun_visibility(center, globals.sun.xyz, vec2u(v.position.xy));
  let clip = globals.view_proj * vec4f(v.rel, 1.0);
  let uv = vec2f(0.5, -0.5) * clip.xy / clip.w + 0.5;
  return vec4f(through_air(shade(s, normalize(-v.rel), sun, 1.0), v.rel, uv), 1.0);
}
