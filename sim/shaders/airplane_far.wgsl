// The airplane in its far picture: lit here, not from the G-buffer. It does not shade itself: the shadow maps' texels there are wider than its wing.
@fragment fn fs(v: Out, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let s = painted(material(v, front), v);
  let center = moving.shapes[0].bones[0][3].xyz + globals.light.xyz * 1.5; // Out of its own shadow
  let sun = sun_light(center) * cloud_light(center) * sun_visibility(center, globals.light.xyz, vec2u(v.position.xy));
  let clip = globals.view_proj * vec4f(v.rel, 1.0);
  return vec4f(exposed(through_air(shade(s, normalize(-v.rel), sun, 1.0), v.rel, vec2f(0.5, -0.5) * clip.xy / clip.w + 0.5)), 1.0);
}
