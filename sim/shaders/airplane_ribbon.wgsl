// The wing's rear edge, 3 mm of carbon, from where that is less than some pixels: a ribbon along its line, as wide as the strip looks from here but
// never less than LEAST, and then as clear as it is too wide. A line thinner than a pixel is else there in one frame and not in the next.

const LEAST = 1.3; // [px]
const SOFT = 1.5;  // About it goes its motion, so that what is averaged over time comes along with it [px]

struct Ribbon {
  @builtin(position) position: vec4f,
  @location(0) rel: vec3f,
  @location(1) moved: vec3f,
  @location(2) normal: vec3f,
  @location(3) along: vec3f,
  @location(4) @interpolate(linear) across: vec3f, // From its middle [px], half its width [px], and how much of that is there
  @location(5) @interpolate(flat) part: u32,
};

fn pixels(clip: vec4f, d: vec3f) -> vec2f { // What a short way in the world is on the screen
  let c = moving.clip * vec4f(d, 0.0);
  return (c.xy - clip.xy / clip.w * c.w) / clip.w * 0.5 * globals.size.xy;
}
@vertex fn ribbon(v: In) -> Ribbon {
  let part = v.part & 0xffffu;
  let now = placed(0u, v, parts[part].grain);
  let was = placed(1u, v, parts[part].grain);
  let clip = moving.clip * vec4f(now.rel, 1.0);
  let along = normalize(now.along);
  let line = pixels(clip, along * 0.01);
  let side = vec2f(-line.y, line.x) / max(length(line), 1e-6);
  // The outline of a flat bar: of its width and of its thickness what is square to the line
  let wide = abs(dot(side, pixels(clip, cross(now.normal, along) * 2.0 * v.uv.x))) + abs(dot(side, pixels(clip, now.normal * v.uv.y)));
  let half = 0.5 * max(wide, LEAST);
  let to = sign(v.uv.x) * (half + SOFT);
  let shift = side * to * 2.0 * globals.size.zw * clip.w;
  // A little nearer than it is, so that the ribs' ends do not come through
  return Ribbon(vec4f(clip.xy + shift, clip.z * (1.0 + 0.001 / max(clip.w, 0.02)), clip.w), now.rel, now.rel - was.rel, now.normal, along, vec3f(to, half, min(wide / LEAST, 1.0)), part);
}

struct Laid { @location(0) color: vec4f, @location(1) motion: vec2f };
@fragment fn fs(r: Ribbon) -> Laid {
  let view = normalize(-r.rel);
  let n = normalize(r.normal);
  let s = material(Out(r.position, r.rel, r.moved, r.normal, r.along, vec3f(0.0), vec2f(0.0), r.part), dot(n, view) > 0.0);
  let sun = sun_light(r.rel) * cloud_light(r.rel) * sun_visibility_simple(r.rel, globals.light.xyz, vec2u(r.position.xy));
  let cover = saturate(r.across.y + 0.5 - abs(r.across.x)) * r.across.z;
  let clip = globals.view_proj * vec4f(r.rel, 1.0);
  return Laid(vec4f(exposed(through_air(shade(s, view, sun, 1.0), r.rel, vec2f(0.5, -0.5) * clip.xy / clip.w + 0.5)), 1.0) * cover, motion_of(r.rel, r.moved));
}
