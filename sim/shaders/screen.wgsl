// Ways through the picture's own depth: `near / depth` is the distance along the view, and depth runs straight across the screen.

fn to_screen(rel: vec3f) -> vec3f { // uv and depth, with the jitter
  let p = globals.view_proj * vec4f(rel, 1.0);
  return vec3f(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w, p.z / p.w);
}
fn along_view(rel: vec3f) -> f32 { return -(globals.view * vec4f(rel, 1.0)).z; }
// The end of a way from `rel` along `dir`, cut short before it comes too near the eye's plane
fn way_end(rel: vec3f, dir: vec3f, long: f32) -> vec3f {
  let away = along_view(rel);
  let toward = -(globals.view * vec4f(dir, 0.0)).z;
  let room = away - max(globals.lens.z * 1.5, away * 0.05);
  return rel + dir * select(long, min(long, room / -toward), toward < 0.0);
}
