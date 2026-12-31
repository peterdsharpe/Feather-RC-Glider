// What grows where on the meadow: for the grass, and for whatever ground wants to look like it from afar.

struct Grows {
  height: f32,  // Of the leaves' canopy [m]; the culms stand over it
  cover: f32,   // 0: nothing grows
  dry: f32,     // Share of straw
  herbs: f32,   // Share of broad leaves
  flowers: f32, // Heads, over what a rich meadow has
};

fn pcg(v: vec2u) -> vec2u {
  var p = v * 1664525u + 1013904223u;
  p.x += p.y * 1664525u; p.y += p.x * 1664525u;
  p = p ^ (p >> vec2u(16u));
  p.x += p.y * 1664525u; p.y += p.x * 1664525u;
  return p ^ (p >> vec2u(16u));
}
// Four random numbers of a lattice's cell [0, 1)
fn dice(cell: vec2i, salt: u32) -> vec4f {
  let a = pcg(vec2u(cell) + vec2u(salt * 7919u, salt * 104729u));
  let b = pcg(a + 77u);
  return vec4f(vec4u(a, b) >> vec4u(8u)) / 16777216.0;
}
// Smooth noise about 0, from -1 to 1, with cells of side 1
fn waves(p: vec2f, salt: u32) -> f32 {
  let i = vec2i(floor(p));
  let f = p - floor(p);
  let s = f * f * (3.0 - 2.0 * f);
  let a = mix(dice(i, salt).x, dice(i + vec2i(1, 0), salt).x, s.x);
  let b = mix(dice(i + vec2i(0, 1), salt).x, dice(i + 1, salt).x, s.x);
  return mix(a, b, s.y) * 2.0 - 1.0;
}

// The farmers' strips, along the valley: some mown this week, some a fortnight ago, most still to be cut (judged from July photographs)
fn grows_by_noise(world: vec2f) -> Grows {
  let along = vec2f(0.906, 0.423);
  let p = vec2f(dot(world, along), dot(world, vec2f(-along.y, along.x))) + vec2f(20.0, 14.0);
  let bent = p + 1.5 * vec2f(waves(p / 19.0, 1u), waves(p / 23.0, 2u));
  let strip = dice(vec2i(floor(bent / vec2f(110.0, 38.0))), 3u);
  let edge = abs(fract(bent / vec2f(110.0, 38.0)) - 0.5);
  var g = Grows(mix(0.22, 0.38, strip.y), 1.0, 0.2, 0.25, 0.6);
  if (strip.x < 0.3) { g = Grows(0.055, 1.0, 0.45, 0.3, 0.02); } else if (strip.x < 0.5) { g = Grows(0.12, 1.0, 0.12, 0.45, 0.15); }
  // Uneven soil: patches of some metres
  let rich = waves(world / 7.3, 4u) + 0.6 * waves(world / 2.9, 5u);
  g.height *= 1.0 + 0.28 * rich;
  g.dry = saturate(g.dry - 0.15 * rich + 0.15 * waves(world / 13.0, 6u));
  g.herbs = saturate(g.herbs + 0.25 * waves(world / 3.7, 7u));
  g.flowers *= saturate(0.55 + 0.9 * waves(world / 9.1, 8u));
  return g;
}
fn grows(world: vec2f) -> Grows { return grows_by_noise(world); }
