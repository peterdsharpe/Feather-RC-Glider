// The airplane's parts where the flight puts them (render/src/airplane.rs, whose structs these are).

const STATIONS = 33u;
const RINGS = 24u;
struct Shape { bones: array<mat4x4f, 15>, flex: array<vec4f, STATIONS>, boom: vec4f }; // From geometry axes to rel; bend [m], twist [rad], slope, shift [m]; the boom as in airplane.rs
struct Moving {
  shapes: array<Shape, 2>,  // Now; and in the last frame, from this frame's eye
  spar: array<vec4f, 2>,    // The right wing's, at the root (w: the half span) and at the tip (w: 1 if ribbons are drawn for what is thin)
  spin: vec4f,              // The propeller's angle, and how far it turned while the shutter was open [rad]; the stations of the left and the right half that have a kink
  clip: mat4x4f,            // From rel to the picture's clip space
  blade: array<array<vec4f, 2>, RINGS>,
  paint: vec4f,             // 1 with the forces' colors on the surface (airplane_paint.wgsl); the wing tip's y; the body's nose, x, and its length [m]
  tail: vec4f,              // A panel's cosine and sine of the dihedral, the hinge's z, its span
  plan: array<vec4f, 17>,   // From root to tip, leading edge and chord: the wing's, the tail's
};
struct Part { grain: vec3f, material: f32, chance: f32, thick: f32, thin: f32, spare: f32 }; // `chance`: 0 to 1, its own; `thick` [mm]; `thin`: 1 if a ribbon can stand for it

struct In { @location(0) place: vec3f, @location(1) normal: vec2f, @location(2) uv: vec2f, @location(3) part: u32 }; // Part, bone (8 bits), weight (8 bits)
struct Out {
  @builtin(position) position: vec4f,
  @location(0) rel: vec3f,
  @location(1) moved: vec3f,
  @location(2) normal: vec3f,
  @location(3) along: vec3f, // The grain or the fibers, world axes
  @location(4) place: vec3f, // Geometry axes, at rest
  @location(5) uv: vec2f,
  @location(6) @interpolate(flat) part: u32,
};

struct Placed { rel: vec3f, normal: vec3f, along: vec3f };
fn octahedral(e: vec2f) -> vec3f {
  let n = vec3f(e, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  return normalize(vec3f(n.xy + select(vec2f(t), vec2f(-t), n.xy >= vec2f(0.0)), n.z));
}
// A cubic through the stations' values, so that the wing has no kinks where they are; but one in the root, where its halves meet, and where it is broken
fn kinked(i: u32) -> bool { return i == STATIONS / 2u || i == u32(moving.spin.z) || i == u32(moving.spin.w); }
fn flexed(shape: u32, y: f32) -> vec4f {
  let at = clamp((0.5 + 0.5 * y / moving.spar[0].w) * f32(STATIONS - 1u), 0.0, f32(STATIONS - 1u) - 1e-3);
  let i = u32(at);
  let t = at - f32(i);
  let b = moving.shapes[shape].flex[i];
  let c = moving.shapes[shape].flex[i + 1u];
  let a = select(2.0 * b - c, moving.shapes[shape].flex[max(i, 1u) - 1u], i != 0u && !kinked(i));
  let d = select(2.0 * c - b, moving.shapes[shape].flex[min(i + 2u, STATIONS - 1u)], i + 2u < STATIONS && !kinked(i + 1u));
  return b + 0.5 * t * (c - a + t * (2.0 * a - 5.0 * b + 4.0 * c - d + t * (3.0 * (b - c) + d - a)));
}
fn placed(shape: u32, v: In, along: vec3f) -> Placed {
  let bone = (v.part >> 16u) & 255u;
  let weight = f32(v.part >> 24u) / 255.0;
  var p = v.place;
  var n = octahedral(v.normal);
  var g = along;
  if (bone == 1u) {
    let q = flexed(shape, p.y);
    let axis = mix(moving.spar[0].xyz, moving.spar[1].xyz, abs(p.y) / moving.spar[1].y) * vec3f(1.0, select(-1.0, 1.0, p.y >= 0.0), 1.0);
    let turn = vec3f(q.z, q.y, 0.0); // The bend's slope about x, the twist about y: small angles
    p += vec3f(0.0, q.w, q.x) + cross(turn, vec3f(p.x - axis.x, 0.0, p.z - axis.z));
    n = normalize(n + cross(turn, n));
    g += cross(turn, g);
  }
  if (bone == 13u || bone == 4u || bone == 5u) { // The boom, and the rods along it: a rod held in front and loaded at its end, straight beyond it
    let boom = moving.shapes[shape].boom;
    let s = max((p.x - boom.z) / boom.w, 0.0);
    p += vec3f(0.0, boom.yx) * select(1.5 * s - 0.5, s * s * (1.5 - 0.5 * s), s < 1.0);
  }
  let base = array(0u, 0u, 11u, 12u, 9u, 10u)[min(bone, 5u)]; // What the part's other end hangs on
  let m = moving.shapes[shape].bones[select(bone, 0u, bone == 1u)] * weight + moving.shapes[shape].bones[base] * (1.0 - weight);
  return Placed((m * vec4f(p, 1.0)).xyz, normalize((m * vec4f(n, 0.0)).xyz), (m * vec4f(g, 0.0)).xyz);
}
