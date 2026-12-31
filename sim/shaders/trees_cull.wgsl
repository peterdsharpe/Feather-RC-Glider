// Which trees show, and in what detail: by how high each is on the screen, one level dithering over into the next.

@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var<storage, read_write> counts: array<atomic<u32>>; // For each bin the five numbers of an indexed draw
@group(1) @binding(3) var<storage, read_write> instances: array<Instance>;

fn emit(bin: u32, i: Instance) {
  // Of the small ones six corners each, of the others an instance
  let small = bin >= FAR + 2u && bin < NEAR_SHADOW;
  let count = bin * 5u + select(1u, 0u, small);
  let step = select(1u, 6u, small);
  let k = atomicAdd(&counts[count], step) / step;
  if (k >= forest.bins[bin].y) { atomicSub(&counts[count], step); return; }
  instances[forest.bins[bin].x + k] = i;
}

// The pictures from afar, those with their crown's depth and the small ones without, in rings of distance so that the near ones are drawn first and hide
// the rest
const FAR = KINDS * LEVELS;
const RINGS = 5u;
fn far_bin(pixels: f32, distance: f32) -> u32 {
  if (pixels > SMALL) { return FAR + select(0u, 1u, distance > 250.0); }
  return FAR + 2u + u32(clamp(log2(distance / 200.0), 0.0, f32(RINGS) - 1.0));
}
const NEAR_SHADOW = FAR + 2u + RINGS;
const FAR_SHADOW = NEAR_SHADOW + 2u * KINDS;

// A forest from afar is many trees deep: the smaller they are on the screen, the fewer stand for all, the low ones gone first, and each somewhat wider.
// How much so; 0: not this one
fn stands_for(t: Tree, height: f32, pixels: f32) -> f32 {
  let share = clamp(pixels / 30.0, 0.25, 1.0);
  let rank = mix(fract(t.seed.x * 61.7), 1.0 - saturate(height / 32.0), 0.4);
  return saturate((share * 1.15 - rank) / 0.15) / sqrt(share);
}

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 4096u;
  if (i >= u32(forest.place.w)) { return; }
  let t = tree_of(i, trees[i]);
  let s = forest.shapes[t.shape];
  let size = vec2f(s.w * t.scale.x, s.z * t.scale.y); // Radius and height
  let middle = t.rel + vec3f(0.0, 0.0, size.y * 0.5);
  let radius = length(vec2f(size.x, size.y * 0.5));
  let distance = max(length(middle), 0.1);
  let v = (globals.view * vec4f(middle, 1.0)).xyz;
  let k = vec2f(globals.lens.x * globals.lens.y, globals.lens.x);
  let out = (abs(v.xy) + v.z * k) / sqrt(1.0 + k * k);
  let pixels = max(size.y, 4.0 * size.x) * forest.view.x / distance; // Its height, or as much more as a wide crown gets of its picture's width
  if (v.z < radius && all(out < vec2f(radius)) && pixels > 1.2) {
    let wind = wind_at(t.rel.xy + globals.eye.xy);
    // Whole down to so many pixels of height, gone at 0.85 of it
    let steps = array(forest.view.y, forest.view.z);
    let ends = array(130.0, 450.0); // However near a zoomed view brings them [m]
    var above = 1.0;
    for (var level = 0u; level < LEVELS; level++) {
      let have = smoothstep(steps[level] * 0.85, steps[level], pixels) * step(distance, ends[level]);
      if (have > 0.0 && above > 0.0) { emit(level * KINDS + t.shape, Instance(i, select(have, -1.0 + above, above < 1.0), wind)); }
      if (above < 1.0) { return; }
      above = 1.0 - have;
      if (above == 0.0) { return; }
    }
    let wide = stands_for(t, size.y, pixels);
    if (wide > 0.0) { emit(far_bin(pixels, distance), Instance(i, select(-1.0 + above, wide, pixels <= SMALL), wind)); }
  }
}

// The same for the shadows' cascades, whose light sees trees that the eye does not
@compute @workgroup_size(64) fn shadows(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 4096u;
  if (i >= u32(forest.place.w)) { return; }
  let t = tree_of(i, trees[i]);
  let s = forest.shapes[t.shape];
  let size = vec2f(s.w * t.scale.x, s.z * t.scale.y);
  let middle = t.rel + vec3f(0.0, 0.0, size.y * 0.5);
  let radius = length(vec2f(size.x, size.y * 0.5));
  for (var c = 0u; c < 4u; c++) {
    let m = globals.cascades[c];
    let p = (m * vec4f(middle, 1.0)).xyz;
    let r = radius * length(vec3f(m[0].x, m[1].x, m[2].x));
    let deep = radius * length(vec3f(m[0].z, m[1].z, m[2].z));
    if (any(abs(p.xy) > vec2f(1.0 + r)) || p.z < -deep || p.z > 1.0 + deep) { continue; }
    if (radius < globals.cascade_texel[c] * 0.6) { continue; }
    let wind = wind_at(t.rel.xy + globals.eye.xy);
    if (f32(c) < forest.view.w) { emit(NEAR_SHADOW + c * KINDS + t.shape, Instance(i, 1.0, wind)); } else { emit(FAR_SHADOW + c, Instance(i, 1.0, wind)); }
  }
}
