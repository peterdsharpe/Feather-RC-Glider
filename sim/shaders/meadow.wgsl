// What grows where on the meadow: for the grass, and for the ground that is to look like it from afar.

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
fn waves(at: vec2f, salt: u32) -> f32 {
  let turn = f32(salt) * 2.4; // So that no cells line up
  let p = vec2f(at.x * cos(turn) - at.y * sin(turn), at.x * sin(turn) + at.y * cos(turn));
  let i = floor(p);
  let f = p - i;
  let s = f * f * (3.0 - 2.0 * f);
  let a = mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), s.x);
  let b = mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + 1.0), s.x);
  return mix(a, b, s.y) * 2.0 - 1.0;
}

// The color of leaves at a place: the ground's own from the air where it is green, and a green of their own over gravel, rock and soil
fn leaf_albedo(world: vec2f) -> vec3f {
  let c = ground_albedo(world);
  return mix(vec3f(0.058, 0.092, 0.028), c, smoothstep(1.0, 1.25, c.g / max(c.r, 1.4 * c.b)));
}
// Leaves turn every way: seen along the ground they do not become a mirror for the sun behind them
fn no_mirror(n: vec3f, toward: vec3f) -> vec3f { return normalize(n + toward * max(0.5 - dot(n, toward), 0.0)); }
// Smooth noise as `waves`, and how it rises along x and y
fn swell(at: vec2f, salt: u32) -> vec3f {
  let a = f32(salt) * 2.4;
  let c = vec2f(cos(a), sin(a));
  let p = vec2f(at.x * c.x - at.y * c.y, at.x * c.y + at.y * c.x);
  let i = floor(p);
  let f = p - i;
  let s = f * f * (3.0 - 2.0 * f);
  let d = 6.0 * f * (1.0 - f);
  let h = vec4f(hash2(i), hash2(i + vec2f(1.0, 0.0)), hash2(i + vec2f(0.0, 1.0)), hash2(i + 1.0)) * 2.0 - 1.0;
  let rise = d * vec2f(mix(h.y - h.x, h.w - h.z, s.y), mix(h.z - h.x, h.w - h.y, s.x));
  return vec3f(mix(mix(h.x, h.y, s.x), mix(h.z, h.w, s.x), s.y), rise.x * c.x + rise.y * c.y, rise.y * c.x - rise.x * c.y);
}
// The meadow's patches: lush and dark where it is wet or where a cow has been, yellow and straw where the soil is thin; about 1 in the mean.
// The ground wears it too (ground.wgsl), so that blades and ground agree at every distance
fn meadow_tint(world: vec2f) -> vec3f {
  let t = 0.5 + 0.40 * waves(world / 7.1, 31u) + 0.36 * waves(world / 1.9, 32u);
  return mix(vec3f(0.74, 0.86, 0.80), vec3f(1.42, 1.16, 1.18), saturate(t));
}
// Out of the even turf stand clumps of some decimetres, each of one sort of grass or herb that cows leave or that grows faster, lit on one side
struct Clump {
  high: f32,    // How far up its mound a place is, 0 to 1
  slope: vec2f, // Of the canopy there
  shade: f32,   // How deep the place lies in the shadow of one
  sort: f32,    // 0 to 1: dark herbs, sedge, grass, straw
};
const CLUMPS_SIDE = 51.2; // As grass.rs has it [m]
fn clump_at(world: vec2f) -> Clump {
  let p = world / CLUMPS_SIDE;
  let c = textureSampleLevel(meadow_clumps, samp_repeat, p, 0.0);
  let light = globals.light.xyz;
  let toward = light.xy / max(light.z, 0.25) * 0.13 / CLUMPS_SIDE; // From as far off the top of one some 13 cm high throws its shadow here
  let shade = textureSampleLevel(meadow_clumps, samp_repeat, p + toward, 0.0).x;
  let sort = textureSampleLevel(meadow_clumps, samp_repeat, p + 0.37, 4.0).w;
  return Clump(c.x, (c.yz - 0.5) * 2.0, saturate(2.5 * shade) * (1.0 - c.x), saturate(2.0 * sort - 0.5));
}
// What a clump makes of the color of the turf about it
fn clump_tint(clump: Clump) -> vec3f {
  let own = mix(mix(vec3f(0.62, 0.74, 0.60), vec3f(0.84, 0.96, 0.84), saturate(clump.sort * 1.6)), vec3f(1.45, 1.26, 1.15), saturate(clump.sort * 5.0 - 3.6));
  let direct = 1.0 - 0.8 * globals.weather.x; // Under clouds nothing throws a shadow
  return mix(vec3f(1.0), own, 0.9 * smoothstep(0.0, 0.7, clump.high)) * (1.0 - 0.45 * direct * clump.shade);
}
// The tufts that cows leave round their dung: how much of one is at a place
fn left_tuft(world: vec2f) -> f32 {
  let p = world / 2.6;
  let c = vec2i(floor(p));
  let r = dice(c, 34u);
  let size = 0.09 + 0.13 * r.z; // Radius [cells]
  let middle = size + (1.0 - 2.0 * size) * r.xy;
  return select(0.0, smoothstep(size, 0.55 * size, length(p - vec2f(c) - middle)), r.w < 0.45);
}

// By what the survey says covers the ground (world.wgsl); `chance`: a plant's own, by which it crosses an edge or not
fn grows(world: vec2f, chance: vec2f) -> Grows {
  let near = chance * 2.0 - 1.0;
  let frayed = world + 2.6 * vec2f(waves(world / 5.3, 1u), waves(world / 5.3, 2u)) + 1.6 * near * abs(near.yx);
  var cover = ground_cover_at(frayed);
  // None on the asphalt itself, whose edge the map has to a decimetre
  if ((textureSampleLevel(ground_cover, samp, world / (2.0 * COVER_HALF) + 0.5, 0.0).y * 255.0 - 128.0) * 0.1 < 0.12 * chance.x) { cover = COVER_ASPHALT; }
  if (max(abs(world.x), abs(world.y)) > COVER_HALF - 6.0) {
    // Beyond the map: Alpine pasture where the ground is green
    let c = ground_albedo(world);
    cover = select(COVER_ROCK, COVER_SHORT, c.g > 1.15 * c.r && c.g > 1.3 * c.b);
  }
  // Uneven soil: patches of some metres
  let rich = waves(world / 7.3, 4u) + 0.6 * waves(world / 2.9, 5u);
  var g = Grows(0.05, 0.0, 0.3, 0.3, 0.05);
  switch cover {
    case COVER_SHORT: {
      let tuft = left_tuft(world);
      g = Grows(mix(0.070 + 0.025 * waves(world / 0.9, 3u), 0.19, tuft), 1.0, 0.30, 0.55, 0.55 * (1.0 - tuft));
    }
    case COVER_LONG: { g = Grows(0.26 + 0.07 * waves(world / 31.0, 3u), 1.0, 0.18, 0.25, 0.7); }
    case COVER_FOREST: { g = Grows(0.14, 0.18, 0.15, 0.5, 0.05); }
    case COVER_SOIL: { g = Grows(0.05, 0.12, 0.4, 0.4, 0.05); }
    case COVER_ROCK, COVER_SCREE: { g = Grows(0.09, 0.10, 0.35, 0.3, 0.3); }
    case COVER_GRAVEL: { g = Grows(0.05, 0.02, 0.4, 0.5, 0.05); }
    default: { return g; }
  }
  g.height *= 1.0 + 0.26 * rich;
  g.dry = saturate(g.dry - 0.15 * rich + 0.15 * waves(world / 13.0, 6u));
  g.herbs = saturate(g.herbs + 0.25 * waves(world / 3.7, 7u));
  // In drifts, and hardly any between
  g.flowers *= 1.7 * smoothstep(-0.05, 0.7, waves(world / 11.0, 8u) + 0.5 * waves(world / 3.3, 9u));
  return g;
}
