// A blade's shape, for its picture and its shadow.
struct Blade {
  @location(0) root: vec4f,
  @location(1) tip: vec4f,
  @location(2) color: vec4f,
  @location(3) side: vec2f,
  @location(4) moved: vec2f,
  @location(5) more: vec4f,
};
fn blade_kind(b: Blade) -> u32 { return u32(b.more.x * 255.0 + 0.5) & 7u; }
fn leaf_wave(side: vec2f, t: f32) -> f32 { return 0.35 * sin(t * (7.0 + 4.0 * fract(side.x * 311.7)) + side.y * 40.0); }
struct Point { at: vec3f, along: vec3f, t: f32, across: f32 };

// A vertex of the strip: a parabola from the root, upright, to the tip
fn blade_point(b: Blade, i: u32, rows: u32, widen: f32) -> Point {
  let t = f32(i / 2u) / f32(rows);
  let middle = vec3f(b.tip.xy * 0.2, 0.5 * b.tip.z + 0.25 * b.root.w);
  let at = 2.0 * t * (1.0 - t) * middle + t * t * b.tip.xyz;
  let along = normalize(mix(middle, b.tip.xyz - middle, t));
  let kind = blade_kind(b);
  var w = (1.0 - pow(t, 2.2)) * (0.45 + 0.55 * min(t * 4.0, 1.0));
  if (kind == 2u) { w = 1.0 - 0.4 * t; } else if (kind == 3u) { w = sin(PI * pow(min(t * 0.96 + 0.03, 1.0), 0.75)); }
  let across = select(-1.0, 1.0, i % 2u == 1u);
  var out = vec3f(b.side, 0.0) * across * w * b.tip.w * widen;
  if (kind == 3u) { out += cross(vec3f(b.side, 0.0), along) * across * w * b.tip.w * leaf_wave(b.side, t); } // Its edges go up and down
  return Point(b.root.xyz + at + out, along, t, across);
}
