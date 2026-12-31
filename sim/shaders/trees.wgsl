// Trees: where each stands, which of the grown ones stands for it, how it moves, and the frames of the pictures that stand for it from afar.

const KINDS = 14u; // As trees_grow.rs has them
const LEVELS = 2u;
const SMALL = 80.0; // Below this height on the screen a picture from afar goes without its crown's depth [px]
struct Forest {
  place: vec4f,                // Side of the square [m], its lowest height over the world's zero, step of height [m]; how many trees
  view: vec4f,                 // Pixels per radian; down to what height on the screen each level goes [px]; from which cascade on pictures throw the shadows
  shapes: array<vec4f, KINDS>, // Height and radius as grown; and what they reach
  bins: array<vec4u, 80>,      // First instance, room
};
struct Tree { rel: vec3f, turn: f32, scale: vec2f, kind: u32, shape: u32, seed: vec2f, group: f32 }; // scale: across and up; seed: two random numbers; group: -1 to 1, like its neighbors
struct Instance { tree: u32, fade: f32, wind: vec2f }; // fade: of the small ones, how wide it is drawn
// A tree's matter goes to the G-buffer in its own shade of green
// (needles from above are nearly black, those of the young ones greener); one conifer in seventy is dead, and grey
fn own_green(t: Tree) -> vec3f {
  let old = saturate(t.scale.y * forest.shapes[t.shape].x / 30.0);
  let shade = mix(vec3f(0.66, 0.74, 0.90), vec3f(1.12, 1.03, 0.90), fract(t.seed.y + 0.35 * t.group)) * (0.78 + 0.36 * t.seed.x) * mix(1.12, 0.86, old);
  if (dead(t)) { return vec3f(1.9, 1.2, 2.2) * (0.8 + 0.5 * t.seed.y); }
  return shade;
}
fn dead(t: Tree) -> bool { return (t.kind == 0u || t.kind == 2u) && fract(t.seed.x * 173.0) < 0.014; }
// How far out of the vertical its top is for each metre of height: most by a degree or so, a few by up to seven
fn lean_of(t: Tree) -> vec2f {
  let a = t.seed.y * 40.0;
  let far = fract(t.seed.x * 31.0);
  return vec2f(cos(a), sin(a)) * (0.018 * fract(t.seed.y * 7.0) + 0.11 * pow(far, 14.0));
}

fn tree_dice(i: u32) -> vec4f {
  var v = vec2u(i * 1664525u + 1013904223u, i * 22695477u + 1u);
  v = v ^ (v >> vec2u(16u)); v *= 73244475u; v = v ^ (v >> vec2u(16u)); v *= 73244475u; v = v ^ (v >> vec2u(16u));
  return vec4f(vec4u(v & vec2u(0xffffu), v >> vec2u(16u))) / 65536.0;
}
fn tree_of(i: u32, bits: vec2u) -> Tree {
  let r = tree_dice(i);
  let at = vec2f(vec2u(bits.x & 0xffffu, bits.x >> 16u)) * (forest.place.x / 65536.0) - forest.place.x / 2.0 + (r.xy - 0.5) * 0.18;
  let z = f32(bits.y & 0xffffu) * forest.place.z + forest.place.y;
  let height = f32((bits.y >> 16u) & 0xffu) * 0.2;
  let radius = f32((bits.y >> 24u) & 31u) * 0.25;
  let kind = bits.y >> 29u;
  let b = select(0u, 1u, r.z > 0.5);
  var shape = 0u;
  if (kind == 0u) { shape = select(select(select(5u, 4u, height > 6.0), select(2u + b, 13u, r.x > 0.72), height > 12.0), select(b, 12u, r.x > 0.76), height > 21.0); }
  else if (kind == 1u) { shape = select(select(8u, 7u, height > 10.0), 6u, height > 15.0); }
  else if (kind == 2u) { shape = 9u; }
  else { shape = 10u + b; }
  let s = forest.shapes[shape];
  let up = height / s.x;
  // The crowns as measured, within what a tree of its kind can have
  let own = select(1.15, 1.22, kind == 0u || kind == 2u); // The outline of its own takes some of a conifer's
  let across = clamp(radius * own / s.y, 0.75 * up, 1.6 * up);
  return Tree(vec3f(at, z - 0.15) - globals.eye.xyz, r.w * 2.0 * PI, vec2f(across, up), kind, shape, r.xz, sin(at.x / 23.0 + 2.0 * sin(at.y / 31.0)) * sin(at.y / 19.0));
}
fn wave(x: f32) -> f32 { let t = fract(x) * 2.0 - 1.0; return 4.0 * t * (1.0 - abs(t)); } // Nearly a sine, of period 1
// No two conifers have one outline: at a height (0 to 1) and a side (-1 to 1, the cosine to `outline_way`), how wide its crown is
// over the grown one's. More of a spire or more of a column, and uneven in waves that differ from side to side; never over 1
fn girth(own: vec4f, up: f32, side: f32) -> f32 {
  let taper = 1.0 - select(own.x * up, -own.x * (1.0 - up), own.x < 0.0);
  return mix(1.0, taper * (0.87 + 0.13 * wave(own.y * up + own.z + 0.32 * side)), own.w);
}
// Of a tree: how it tapers, how its waves run, and whether it has them
fn outline(t: Tree) -> vec4f {
  let c = fract(t.seed.y * 53.0) * 2.0 - 1.0;
  return vec4f(c * select(0.32, 0.42, c > 0.0), 1.8 + 2.0 * fract(t.seed.x * 71.0), 6.4 * t.seed.x, f32(t.kind == 0u || t.kind == 2u));
}
fn outline_way(own: vec4f) -> vec2f { return vec2f(cos(own.z * 10.0), sin(own.z * 10.0)); }
fn shaped(t: Tree, p: vec3f) -> vec3f { // A grown point as this tree has it
  let own = outline(t);
  return vec3f(p.xy * girth(own, saturate(p.z / forest.shapes[t.shape].z), dot(p.xy, outline_way(own)) / max(length(p.xy), 1e-3)), p.z);
}
fn turned(v: vec3f, turn: f32) -> vec3f { let c = cos(turn); let s = sin(turn); return vec3f(v.x * c - v.y * s, v.x * s + v.y * c, v.z); }

// How far a part has gone with the wind [m]: a trunk of 28 m sways at a quarter of a hertz and gives 0.4 m at its top in 8 m/s, a branch shivers
fn sway(t: Tree, wind: vec2f, local: vec3f, swing: f32, phase: f32, time: f32) -> vec3f {
  let speed = length(wind);
  let height = t.scale.y * forest.shapes[t.shape].x;
  let up = saturate(local.z / forest.shapes[t.shape].x);
  let w = 1.6 * pow(28.0 / max(height, 1.5), 0.7);
  let a = t.seed.x * 6.28 + w * time;
  let give = 0.0065 * speed * (height / 28.0) * up * up;
  let trunk = give * (wind * (1.0 + 0.6 * sin(a)) + 0.35 * vec2f(-wind.y, wind.x) * sin(1.13 * a + 2.0));
  let b = 6.28 * (phase + t.seed.y) + (7.0 + 5.0 * phase) * time;
  let k = 0.010 * speed * swing * (1.0 + 0.5 * sin(0.7 * time + 9.0 * t.seed.x));
  return vec3f(trunk + lean_of(t) * max(local.z, 0.0) * t.scale.y + k * vec2f(sin(b), cos(1.3 * b)), k * 1.2 * sin(1.1 * b + 1.0));
}

// ---- The pictures from afar: from FRAMES x FRAMES directions over the upper half of the sphere, by the hemi-octahedral map
const FRAMES = 8u;
fn direction_of(frame: vec2u) -> vec3f {
  let e = vec2f(frame) / f32(FRAMES - 1u) * 2.0 - 1.0;
  let p = vec2f(e.x + e.y, e.x - e.y) * 0.5;
  return normalize(vec3f(p, 1.0 - abs(p.x) - abs(p.y)));
}
fn frame_place(d: vec3f) -> vec2f {
  let p = d.xy / (abs(d.x) + abs(d.y) + max(d.z, 0.0));
  return (vec2f(p.x + p.y, p.x - p.y) * 0.5 + 0.5) * f32(FRAMES - 1u);
}
struct View { right: vec3f, up: vec3f, half: vec3f }; // half: what the frame shows to each side, and in depth [m]
fn view_from(d: vec3f, shape: u32) -> View {
  let s = forest.shapes[shape];
  let right = normalize(select(vec3f(-d.y, d.x, 0.0), vec3f(0.0, 1.0, 0.0), d.z > 0.999));
  let c = length(d.xy);
  return View(right, cross(d, right), vec3f(s.w, s.z * 0.5 * c + s.w * d.z, s.z * 0.5 * d.z + s.w * c) * 1.04);
}
fn middle_of(shape: u32) -> vec3f { return vec3f(0.0, 0.0, forest.shapes[shape].z * 0.5); }
