// The forces' view: what the air does to the surface, in colors on it (app/src/forces.rs makes them), whatever the light. Where a place lies on the wing's, the tail's or the body's
// own map follows from its place at rest; what is none of these stays as it is.
@group(1) @binding(3) var wall: texture_2d<f32>; // Places on the scale. 64 along: the upper side from the leading edge back, then the lower one; or the body, closer together toward its nose. Down: 28 strips, 12 of the tail, 17 places round the body
@group(1) @binding(4) var scale: texture_2d<f32>; // Its 256 colors

fn color_at(along: f32, down: f32) -> vec3f {
  let at = textureSampleLevel(wall, samp, vec2f(along / 64.0, down / 57.0), 0.0).r;
  return textureSampleLevel(scale, samp, vec2f((at * 255.0 + 0.5) / 256.0, 0.5), 0.0).rgb;
}
fn plan_at(share: f32) -> vec4f {
  let at = clamp(share * 16.0, 0.0, 15.999);
  return mix(moving.plan[u32(at)], moving.plan[u32(at) + 1u], fract(at));
}
fn side_color(x: f32, top: bool, down: f32) -> vec3f { return color_at(clamp(x * 32.0, 0.5, 31.5) + select(32.0, 0.0, top), down); }

fn wing_color(place: vec3f, top: bool) -> vec3f {
  let share = place.y / moving.paint.y;
  let plan = plan_at(abs(share));
  return side_color((place.x - plan.x) / plan.y, top, clamp(14.0 + 14.25 * share, 0.5, 27.5)); // (The strips end a quarter of one short of the tips)
}
fn tail_color(place: vec3f, normal: vec3f) -> vec3f {
  let side = select(-1.0, 1.0, place.y >= 0.0);
  let share = (abs(place.y) * moving.tail.x + (place.z - moving.tail.z) * moving.tail.y) / moving.tail.w;
  let plan = plan_at(share);
  let top = normal.z * moving.tail.x > side * normal.y * moving.tail.y; // Into the V
  return side_color((place.x - plan.z) / plan.w, top, 34.0 + side * clamp(6.25 * share, 0.5, 5.5));
}
fn body_color(place: vec3f, normal: vec3f) -> vec3f {
  let along = 64.0 * sqrt(saturate((place.x - moving.paint.z) / moving.paint.w));
  return color_at(clamp(along, 0.5, 63.5), 40.5 + 16.0 * fract(atan2(normal.y, normal.z) / (2.0 * PI)));
}

// As bright as the picture's white has it, by day and by dusk, and a little darker away from the light, so that shapes stay
fn lit(color: vec3f, normal: vec3f) -> vec3f { return color / globals.white.rgb * (0.8 + 0.16 * dot(normal, globals.light.xyz) + 0.08 * normal.z); }
