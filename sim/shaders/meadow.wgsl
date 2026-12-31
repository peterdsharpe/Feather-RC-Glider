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

// By what the survey says covers the ground (world.wgsl), the farmers' strips and the unevenness of the soil
fn grows(world: vec2f) -> Grows {
  let frayed = world + 0.7 * vec2f(waves(world / 1.3, 1u), waves(world / 1.3, 2u));
  var cover = ground_cover_at(frayed);
  if (max(abs(world.x), abs(world.y)) > COVER_HALF - 2.0) {
    // Beyond the map: Alpine pasture where the ground is green
    let c = ground_albedo(world);
    cover = select(COVER_ROCK, COVER_SHORT, c.g > 1.15 * c.r && c.g > 1.3 * c.b);
  }
  var g = Grows(0.05, 0.0, 0.3, 0.3, 0.05);
  switch cover {
    case COVER_SHORT, COVER_LONG: {
      // Along the valley some strips are mown this week, some a fortnight ago (judged from July photographs)
      let along = vec2f(0.906, 0.423);
      let p = vec2f(dot(frayed, along), dot(frayed, vec2f(-along.y, along.x))) + vec2f(20.0, 14.0);
      let strip = dice(vec2i(floor(p / vec2f(110.0, 38.0))), 3u);
      if (cover == COVER_LONG) { g = Grows(mix(0.20, 0.34, strip.y), 1.0, 0.18, 0.25, 0.6); } else { g = Grows(mix(0.05, 0.11, strip.y), 1.0, mix(0.35, 0.12, strip.y), 0.35, 0.10); }
    }
    case COVER_FOREST: { g = Grows(0.14, 0.18, 0.15, 0.5, 0.05); }
    case COVER_SOIL: { g = Grows(0.05, 0.12, 0.4, 0.4, 0.05); }
    case COVER_ROCK, COVER_SCREE: { g = Grows(0.09, 0.10, 0.35, 0.3, 0.3); }
    case COVER_GRAVEL: { g = Grows(0.05, 0.02, 0.4, 0.5, 0.05); }
    default: { return g; }
  }
  // Uneven soil: patches of some metres
  let rich = waves(world / 7.3, 4u) + 0.6 * waves(world / 2.9, 5u);
  g.height *= 1.0 + 0.28 * rich;
  g.dry = saturate(g.dry - 0.15 * rich + 0.15 * waves(world / 13.0, 6u));
  g.herbs = saturate(g.herbs + 0.25 * waves(world / 3.7, 7u));
  g.flowers *= saturate(0.55 + 0.9 * waves(world / 9.1, 8u));
  return g;
}
