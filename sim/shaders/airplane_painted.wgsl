// The solid parts in the forces' colors (airplane_paint.wgsl); the film has its own in its own shader.
fn painted(s: Surface, v: Out) -> Surface {
  if (moving.paint.x < 0.5) { return s; }
  let part = parts[v.part];
  let kind = u32(part.material);
  let turn = moving.shapes[0].bones[0];
  let n = vec3f(dot(s.normal, turn[0].xyz), dot(s.normal, turn[1].xyz), dot(s.normal, turn[2].xyz)); // Geometry axes
  var color = vec3f(0.0);
  if ((kind == 0u && part.thick < 0.5) || (kind == 1u && (part.thin > 0.5 || (abs(v.place.y) > 0.01 && v.place.x < plan_at(abs(v.place.y) / moving.paint.y).x + 0.006)))) {
    color = wing_color(v.place, n.z > 0.0); // The sheets round its front, its front and its rear edge; the film has its own shader
  } else if (kind == 4u || kind == 5u || kind == 16u) {
    color = tail_color(v.place, n);
  } else if (kind == 2u || (kind == 6u && v.place.x < 0.0)) {
    color = body_color(v.place, n);
  } else {
    return s;
  }
  // A surface that shines by itself, by as much as makes this color; eight bits hold little of its brightness, so the color has the rest
  let need = 1.0 / (globals.lens.w * 64.0 * night_gain());
  let coat = clamp(ceil(need * 255.0) / 255.0, 1.0 / 255.0, 1.0);
  var glow = surface(saturate3(lit(color, s.normal) * need / coat), s.normal, 1.0);
  glow.kind = KIND_GLOW;
  glow.coat = coat;
  return glow;
}
