// Which blades and flowers there are to draw. The meadow is a set of lattices, each twice as wide as the one before; a plant has its place, its looks
// and its rank by its lattice and cell alone, so it is the same one in every frame. Far off fewer are drawn, each wider: they thin out one by one by rank,
// as 1 / distance^2, and widen as the distance, so that the canopy hides as much at every distance and no ring shows.

struct Params {
  airplane: mat4x4f,   // World to the airplane's geometry axes
  feet: vec4f,         // Whose feet part the grass: world x, y; radius; whether the airplane is down in it
  reach: vec4f,        // Blades: spacing of the finest lattice, and to what distance it is whole [m]; flowers: the same
  far: vec4f,          // Where the last grass ends [m]; pixels per radian; where the last flowers end; from where on the meadow thins out faster
};
struct Tile { cell: vec2i, level: u32, flowers: u32 };
struct Blade {
  root: vec4f,   // rel; length [m]
  tip: vec4f,    // From the root; half its width [m]
  color: u32,    // unorm8 x 4: albedo as its square root, dryness
  side: u32,     // half x 2: the direction across it
  moved: u32,    // half x 2: of the tip since the last frame [m]
  more: u32,     // unorm8 x 4: kind + 8 x how steep its clump's side is, rows / 16 or which way that leans, how far, canopy height / 0.8 m
};
struct Head {
  at: vec4f,     // rel; size
  axis: vec4f,   // Unit; turn about it [rad]
  moved: vec2f,
  tint: u32,
  far: f32,    // 1: a few strokes that stand for a flower
};

@group(1) @binding(0) var<uniform> params: Params;
@group(1) @binding(1) var<storage, read_write> tiles: array<Tile>;
@group(2) @binding(0) var<storage, read_write> tile_count: array<atomic<u32>, 4>;
@group(2) @binding(0) var<storage, read_write> counts: array<atomic<u32>>; // For each bin: vertices, how many, 0, 0
@group(2) @binding(1) var<storage, read_write> blades: array<Blade>;
@group(2) @binding(2) var<storage, read_write> heads: array<Head>;
@group(2) @binding(3) var lean_field: texture_2d<f32>;

const LEVELS = 8u;
const TILES = 48u;     // Along a level's side
const BLADES = 16;     // Along a tile's side
const LEAN_SIDE = 128.0;
const GAIN = vec3f(3.1, 2.7, 3.4); // So that a meadow has the light and the color of the ground's picture of it (measured)
const SHADOWED = 7.5; // As far as the first cascade goes [m]; and about every second blade only, for the light that goes through them
const BLADE_BINS = 4u; // Near to far, and those near enough to throw shadows
const BLADE_FIRST = array(0u, 50000u, 200000u, 500000u);
const BLADE_ROOM = array(50000u, 150000u, 300000u, 60000u);
const HEAD_KINDS = 10u;
const HEAD_ROOM = 12000u;

fn spacing(level: u32, flowers: u32) -> f32 { return select(params.reach.x, params.reach.z, flowers == 1u) * f32(1u << level); }
fn whole(level: u32, flowers: u32) -> f32 { return select(params.reach.y, params.reach.w, flowers == 1u) * f32(1u << level); }

// Beyond some metres the ground looks as its grass does, and fewer blades will do: as many as would stand at a greater distance
fn thinned(distance: f32) -> f32 { return distance * pow(max(distance / params.far.w, 1.0), 0.3); }

// Whether a ball shows [m]
fn in_view(rel: vec3f, radius: f32) -> bool {
  let v = (globals.view * vec4f(rel, 1.0)).xyz;
  let t = vec2f(globals.lens.x * globals.lens.y, globals.lens.x);
  let out = (abs(v.xy) + v.z * t) / sqrt(1.0 + t * t);
  return v.z < radius && all(out < vec2f(radius));
}

// First: which tiles of each lattice are in reach and in the picture
@compute @workgroup_size(8, 8, 1) fn choose(@builtin(global_invocation_id) id: vec3u) {
  let flowers = id.z / LEVELS;
  let level = id.z % LEVELS;
  let side = spacing(level, flowers) * f32(BLADES);
  let middle = vec2i(floor(globals.eye.xy / side));
  let cell = middle + vec2i(id.xy) - i32(TILES / 2u);
  let world = (vec2f(cell) + 0.5) * side;
  let rel = vec3f(world, ground_at(world)) - globals.eye.xyz;
  let end = 2.0 * whole(level, flowers);
  let radius = side * 0.75 + 0.5;
  if (select(thinned(max(length(rel) - radius, 0.0)), length(rel) - radius, flowers == 1u) > end || length(rel) - radius > select(params.far.x, params.far.z, flowers == 1u) || !in_view(rel + vec3f(0.0, 0.0, 0.2), radius)) { return; }
  // No meadow on a cliff
  let rise = vec2f(ground_at(world + vec2f(1.0, 0.0)), ground_at(world + vec2f(0.0, 1.0))) - rel.z - globals.eye.z;
  if (dot(rise, rise) > 1.4) { return; }
  let i = atomicAdd(&tile_count[0], 1u);
  if (i < arrayLength(&tiles)) { tiles[i] = Tile(cell, level, flowers); } else { atomicSub(&tile_count[0], 1u); }
}

struct Lean { now: vec2f, before: vec2f };
fn lean_at(world: vec2f, stiff: f32, phase: f32) -> Lean {
  let s = textureSampleLevel(lean_field, samp_repeat, world / LEAN_SIDE, 0.0);
  let dt = globals.eye_moved.w;
  let speed = length(wind_at(world));
  // Each leaf flutters by itself on top
  let w = 14.0 + 11.0 * fract(phase * 7.0);
  let amount = 0.018 * speed;
  let t = globals.clock.x;
  let a = phase * 6.2832;
  let d = vec2f(cos(a), sin(a)) * amount;
  return Lean((s.xy + d * sin(w * t + a * 5.0)) * stiff, (s.xy - s.zw * dt + d * sin(w * (t - dt) + a * 5.0)) * stiff);
}
fn tip_of(natural: vec2f, lean: vec2f, length_: f32) -> vec3f {
  let h = natural + lean;
  let a = length(h);
  let angle = 1.5 * a / sqrt(a * a + 2.25); // At most lying down
  return length_ * vec3f(h / max(a, 1e-4) * sin(angle), cos(angle));
}
fn emit_blade(bin: u32, b: Blade) {
  // Of the far ones three corners each, of the others an instance
  let count = bin * 4u + select(1u, 0u, bin == 2u);
  let step = select(1u, 3u, bin == 2u);
  let i = atomicAdd(&counts[count], step) / step;
  if (i >= BLADE_ROOM[bin]) { atomicSub(&counts[count], step); return; }
  blades[BLADE_FIRST[bin] + i] = b;
}

// What lies or stands on the grass: how high it leaves it there [m over the ground], and which way it pushes it
fn pressed(world: vec3f) -> vec3f {
  var push = vec2f(0.0);
  var room = 10.0;
  let away = world.xy - params.feet.xy;
  let d = length(away);
  if (d < params.feet.z) { let k = 1.0 - smoothstep(params.feet.z * 0.55, params.feet.z, d); push += away / max(d, 0.01) * k * 1.6; }
  if (params.feet.w > 0.0) {
    let g = (params.airplane * vec4f(world, 1.0)).xyz; // Below the airplane's own plane, about
    let wing = max(abs(g.x - 0.08) - 0.10, abs(g.y) - 0.76);
    let body = max(abs(g.x - 0.27) - 0.45, abs(g.y) - 0.02);
    let near = min(wing, body);
    if (near < 0.03) { room = max(-g.z - 0.015, 0.01); }
  }
  return vec3f(push, room);
}

// One leaf or culm at a place: its lattice's dice, its tuft's, what grows there, how much of it is left by its rank, and how wide it stands for others
struct Spot { world: vec2f, a: vec4f, b: vec4f, tuft: vec2f, kin: vec4f, left: f32, whole: f32, clump: Clump };
fn grow_blade(o: Spot, g: Grows) {
  let world = o.world; let a = o.a; let b = o.b; let kin = o.kin; let left = o.left;
  let ground = ground_at(world);
  let rel = vec3f(world, ground) - globals.eye.xyz;
  let distance = length(rel);
  let wide = max(thinned(distance) / o.whole, 1.0);
  let far = saturate(log2(wide) / 5.0);
  let out = normalize(world - o.tuft + (b.xy - 0.5) * 0.12);
  // Kinds: 0 fine grass, 1 broad grass, 2 a culm, 3 a herb's leaf
  var kind = select(0u, 1u, kin.x > 0.6);
  let short = smoothstep(0.16, 0.08, g.height);
  var length_ = g.height * (0.65 + 0.6 * b.z) * (0.75 + 0.5 * kin.y) * 1.25;
  var half = select(0.0014, 0.0030, kind == 1u) * (0.7 + 0.6 * b.w) * (1.0 + 0.5 * short);
  var tilt = 0.15 + 0.85 * b.w * b.w + select(0.0, 0.35, kind == 1u) * b.z + 0.7 * short * b.z;
  var stiff = clamp(length_ / 0.35, 0.15, 1.3);
  if (b.y < g.herbs * 0.5 && kin.z < 0.8) {
    kind = 3u; length_ = min(length_ * 0.55, 0.05 + 0.13 * b.z) + 0.012; half = length_ * (0.12 + 0.20 * kin.w + 0.12 * short); tilt = 0.6 + 1.1 * b.w; stiff *= 0.35;
  } else if (b.y > 0.955 && g.height > 0.09) {
    kind = 2u; length_ = g.height * (1.35 + 0.6 * b.z); half = 0.0008; tilt = 0.04 + 0.22 * b.w; stiff = 1.1;
  }
  // The ground's own color from the air is that of all its leaves together, half of them in the others' shade; each about that, by its kind, its
  // tuft and its age. Straw reflects 30, 24 and 13 %
  var color = mix(vec3f(0.80, 0.92, 0.82), vec3f(1.24, 1.09, 1.05), saturate(kin.w + 0.5 * (b.z - 0.5)));
  if (kind == 1u) { color *= vec3f(0.86, 0.96, 1.1); }
  if (kind == 3u) { color = mix(vec3f(0.68, 0.90, 0.80), vec3f(1.05, 1.14, 1.05), kin.z); }
  if (kind == 2u) { color = mix(vec3f(0.85, 0.90, 1.0), vec3f(1.35, 1.08, 1.5), kin.y * kin.y); }
  color *= leaf_albedo(world) * meadow_tint(world) * clump_tint(o.clump) * GAIN;
  let dry = select(0.0, 0.55 + 0.45 * b.z, a.w < g.dry * 0.45) * select(1.0, 0.2, kind == 3u);
  color = mix(color, vec3f(0.30, 0.235, 0.125), dry * 0.85);

  let natural = out * tilt;
  let p = pressed(vec3f(world, ground));
  let lean = lean_at(world, stiff, a.w);
  var tip = tip_of(natural + p.xy, lean.now, length_);
  let was = tip_of(natural + p.xy, lean.before, length_);
  if (tip.z > p.z) { let flat = normalize(tip.xy + 1e-4) * sqrt(max(length_ * length_ - p.z * p.z, 0.0)); tip = vec3f(flat, p.z); }
  // Across: turned a little by chance; far off toward the eye, as a stroke that stands for many
  let turn = (b.x - 0.5) * 2.5;
  let across = vec2f(-out.y * cos(turn) - out.x * sin(turn), out.x * cos(turn) - out.y * sin(turn));
  let square = normalize(vec2f(-rel.y, rel.x)) * select(-1.0, 1.0, dot(across, vec2f(-rel.y, rel.x)) > 0.0);
  let side = normalize(mix(across, square, 0.35 + 0.65 * smoothstep(0.0, 0.3, far)));
  // At the low level, where each stands for more, it still keeps the form of a leaf
  half = select(half * wide, max(half, min(half * wide, 0.3 * length_)), globals.picture.x < 0.5);
  // Not in the lens
  let clear = smoothstep(0.12, 0.35, distance);
  let pixel = length_ * params.far.y / distance;
  let bin = select(select(2u, 1u, pixel > 90.0), 0u, pixel > 380.0);
  // Of the near ones how many rows of corners; of the far ones, all of one row, which way their clump's side leans, and how much
  let slope = length(o.clump.slope);
  let lying = select(0.0, min(slope / 1.5, 1.0), bin == 2u);
  let more = select(f32(array(6u, 3u, 1u)[bin]) / 16.0, atan2(o.clump.slope.y, o.clump.slope.x) / 6.2832 + 0.5, bin == 2u);
  let blade = Blade(vec4f(rel, length_), vec4f(tip, half * left * clear), pack4x8unorm(vec4f(sqrt(color), dry)), pack2x16float(side), pack2x16float((tip - was).xy),
    pack4x8unorm(vec4f((f32(kind) + 8.0 * floor(31.0 * lying)) / 255.0, more, far, g.height / 0.8)));
  emit_blade(bin, blade);
  if (distance < SHADOWED && a.w < 0.45) { emit_blade(3u, blade); }
}

@compute @workgroup_size(16, 16, 1) fn place(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_id) id: vec3u) {
  let tile = tiles[group.x];
  let cell = tile.cell * BLADES + vec2i(id.xy);
  let salt = tile.level + 40u + tile.flowers * 20u;
  let a = dice(cell, salt);
  let b = dice(cell, salt + 100u);
  let step = spacing(tile.level, tile.flowers);
  var world = (vec2f(cell) + a.xy) * step;

  let ground = ground_at(world);
  let rel = vec3f(world, ground) - globals.eye.xyz;
  let distance = length(rel);
  // By rank: where this one ends
  // In a clump they stand thicker, and last farther: from the air it is the clumps that one sees
  let clump = clump_at(world);
  let rank = select(mix(0.75 * a.z, 1.0 - 0.45 * (1.0 - a.z), smoothstep(0.05, 0.5, clump.high)), a.z, tile.flowers == 1u);
  let end = whole(tile.level, tile.flowers) / sqrt(1.0 - 0.75 * rank);
  let last = select(params.far.x, params.far.z, tile.flowers == 1u) * (0.4 + 0.6 * a.w);
  let left = saturate(min(1.0 - select(thinned(distance), distance, tile.flowers == 1u) / end, 1.0 - distance / last) / 0.18);
  if (left <= 0.0) { return; }

  // Tufts: each blade belongs to the nearest one's middle, and leans out from it
  let tuft_side = 0.17;
  var tuft = vec2f(0.0);
  var tuft_cell = vec2i(0);
  var nearest = 1e9;
  for (var k = 0; k < 9; k++) {
    let c = vec2i(floor(world / tuft_side)) + vec2i(k % 3, k / 3) - 1;
    let m = (vec2f(c) + dice(c, 9u).xy) * tuft_side;
    let d = dot(world - m, world - m);
    if (d < nearest) { nearest = d; tuft = m; tuft_cell = c; }
  }
  let kin = dice(tuft_cell, 10u);
  var g = grows(world, b.wz);
  g.height *= 0.85 + 0.65 * clump.high;
  if (b.x > g.cover) { return; }
  let wide = max(distance / whole(0u, tile.flowers), 1.0);
  let far = saturate(log2(wide) / 5.0);
  let out = normalize(world - tuft + (b.xy - 0.5) * 0.12);

  if (tile.flowers == 0u) {
    let spot = Spot(world, a, b, tuft, kin, left, whole(0u, 0u), clump);
    grow_blade(spot, g);
    // Short grass has more shoots: a second one, elsewhere in its tuft
    if (g.height < 0.13 * (0.8 + 0.4 * kin.y)) {
      let c = dice(cell, salt + 200u);
      grow_blade(Spot(world + (c.xy - 0.5) * 1.7 * step, vec4f(a.xyz, c.z), vec4f(c.wz, b.yx), tuft, kin.wzyx, left, spot.whole, clump), g);
    }
    return;
  }

  // Flowers and the grasses' own heads, in drifts by kind
  let drift = dice(vec2i(floor(world / 2.7 + vec2f(waves(world / 1.9, 12u), waves(world / 1.7, 13u)))), 14u);
  var kind = 0u;
  let seeds = b.y < 0.30 || g.flowers < 0.05; // Timothy, panicles, sorrel
  if (seeds) {
    if (g.height < 0.15) { return; }
    kind = select(select(7u, 6u, kin.x < 0.35), 9u, kin.x > 0.85);
  } else {
    if (b.z > g.flowers * 1.3) { return; }
    let r = fract(drift.x + 0.3 * (b.w - 0.5) + 1.0);
    if (g.height < 0.15) {
      // Grazed: those that keep low
      kind = select(select(select(select(5u, 8u, r < 0.985), 0u, r < 0.82), 2u, r < 0.60), 1u, r < 0.34);
    } else {
      kind = select(select(select(select(select(8u, 5u, r > 0.96), 4u, r > 0.80), 3u, r > 0.66), 2u, r > 0.52), 1u, r > 0.36);
      if (r < 0.14) { kind = 0u; }
    }
  }
  let tall = array(1.35, 0.95, 1.35, 1.25, 1.75, 0.9, 1.65, 1.75, 1.15, 1.7)[kind] * (0.8 + 0.4 * b.w);
  let length_ = max(g.height * tall, 0.05) + select(0.0, 0.05 * b.w * b.w, kind == 0u || kind == 8u);
  let p = pressed(vec3f(world, ground));
  let lean = lean_at(world, 1.1, a.w);
  let natural = out * (0.05 + 0.25 * b.w) + p.xy;
  var tip = tip_of(natural, lean.now, length_);
  if (tip.z > p.z) { return; }
  let was = tip_of(natural, lean.before, length_);
  let moved = (tip - was).xy;
  // Its size on the screen [px], and how much larger it is drawn so as not to be lost between pixels
  let pixel = 0.03 * params.far.y / distance;
  let near = pixel > 22.0;
  let swell = clamp(2.0 / pixel, 1.0, 2.0);
  let stem = leaf_albedo(world) * GAIN * select(vec3f(1.05, 1.05, 1.0), vec3f(1.4, 1.1, 1.5), seeds);
  // Clover is red here and white there
  var tint = vec3f(0.8 + 0.2 * b.z);
  if (kind == 1u && fract(drift.y * 7.0 + 0.3 * kin.x) < 0.6) { tint *= vec3f(0.80, 0.34, 0.55); }
  let half = select(0.0009, 0.0016, kind == 4u) * left * max(distance * 1.1 / params.far.y / 0.0018, 1.0);
  if (distance < 14.0) {
    let side = normalize(vec2f(-rel.y, rel.x));
    let bin = select(2u, 1u, near);
    emit_blade(bin, Blade(vec4f(rel, length_), vec4f(tip, half), pack4x8unorm(vec4f(sqrt(stem), 0.3)), pack2x16float(side), pack2x16float(moved),
      pack4x8unorm(vec4f(2.0 / 255.0, select(1.0, 3.0, near) / 16.0, far, g.height / 0.8))));
  }
  // As grass.wgsl's curve ends
  let axis = normalize(tip - vec3f(tip.xy * 0.2, 0.5 * tip.z + 0.25 * length_));
  let bin = BLADE_BINS + kind * 3u + select(select(1u, 2u, pixel < 4.5), 0u, near);
  let i = atomicAdd(&counts[bin * 4u + 1u], 1u);
  if (i >= HEAD_ROOM) { atomicSub(&counts[bin * 4u + 1u], 1u); return; }
  heads[(bin - BLADE_BINS) * HEAD_ROOM + i] = Head(vec4f(rel + tip, swell * left * smoothstep(0.2, 0.45, length(rel + tip)) * (0.8 + 0.4 * b.x)), vec4f(axis, a.x * 6.2832), moved, pack4x8unorm(vec4f(tint, 1.0)), select(1.0, far, near));
}
