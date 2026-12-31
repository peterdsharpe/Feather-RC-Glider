// Which trees show, and in what detail: by how high each is on the screen, one level dithering over into the next.

@group(1) @binding(0) var<uniform> forest: Forest;
@group(1) @binding(1) var<storage, read> trees: array<vec2u>;
@group(1) @binding(2) var<storage, read_write> counts: array<atomic<u32>>; // For each bin the five numbers of an indexed draw
@group(1) @binding(3) var<storage, read_write> instances: array<Instance>;

fn emit(bin: u32, i: Instance) {
  let k = atomicAdd(&counts[bin * 5u + 1u], 1u);
  if (k >= forest.bins[bin].y) { atomicSub(&counts[bin * 5u + 1u], 1u); return; }
  instances[forest.bins[bin].x + k] = i;
}

const NEAR_SHADOW = KINDS * LEVELS + 2u; // After the pictures from afar: those with their depth, and the small ones without
const FAR_SHADOW = NEAR_SHADOW + 2u * KINDS;

@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x + id.y * 4096u;
  if (i >= u32(forest.place.w)) { return; }
  let t = tree_of(i, trees[i]);
  let s = forest.shapes[t.shape];
  let size = vec2f(s.w * t.scale.x, s.z * t.scale.y); // Radius and height
  let middle = t.rel + vec3f(0.0, 0.0, size.y * 0.5);
  let radius = length(vec2f(size.x, size.y * 0.5));
  let distance = max(length(middle), 0.1);
  let wind = wind_at(t.rel.xy + globals.eye.xy);

  let v = (globals.view * vec4f(middle, 1.0)).xyz;
  let k = vec2f(globals.lens.x * globals.lens.y, globals.lens.x);
  let out = (abs(v.xy) + v.z * k) / sqrt(1.0 + k * k);
  let pixels = max(size.y, 4.0 * size.x) * forest.view.x / distance; // Its height, or as much more as a wide crown gets of its picture's width
  if (v.z < radius && all(out < vec2f(radius)) && pixels > 1.2) {
    // Whole down to so many pixels of height, gone at 0.85 of it
    let steps = array(forest.view.y, forest.view.z);
    let ends = array(130.0, 450.0); // However near a zoomed view brings them [m]
    var above = 1.0;
    for (var level = 0u; level < LEVELS; level++) {
      let have = smoothstep(steps[level] * 0.85, steps[level], pixels) * step(distance, ends[level]);
      if (have > 0.0 && above > 0.0) { emit(t.shape * LEVELS + level, Instance(i, select(have, -1.0 + above, above < 1.0), wind)); }
      if (above < 1.0) { return; }
      above = 1.0 - have;
      if (above == 0.0) { return; }
    }
    emit(KINDS * LEVELS + select(0u, 1u, pixels < SMALL), Instance(i, -1.0 + above, wind));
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
  let wind = wind_at(t.rel.xy + globals.eye.xy);
  for (var c = 0u; c < 4u; c++) {
    let m = globals.cascades[c];
    let p = (m * vec4f(middle, 1.0)).xyz;
    let r = radius * length(vec3f(m[0].x, m[1].x, m[2].x));
    let deep = radius * length(vec3f(m[0].z, m[1].z, m[2].z));
    if (any(abs(p.xy) > vec2f(1.0 + r)) || p.z < -deep || p.z > 1.0 + deep) { continue; }
    if (radius < globals.cascade_texel[c] * 0.6) { continue; }
    if (c < 2u) { emit(NEAR_SHADOW + c * KINDS + t.shape, Instance(i, 1.0, wind)); } else { emit(FAR_SHADOW + c - 2u, Instance(i, 1.0, wind)); }
  }
}
