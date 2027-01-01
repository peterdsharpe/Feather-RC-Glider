// The pilot: how his parts move (sim/world/pilot.py made them, sim/render/src/pilot.rs says how he stands).

struct Stance {
  body: mat4x4f,  // From his own axes (x right, y ahead, z up, from his feet) to rel
  head: vec4f,    // Turned against the shoulders: to the right, up, toward his right shoulder [rad]; how far his lids are closed
  eyes: vec4f,    // Turned in the head: the left one to the right and up, the right one the same [rad]
  sway: vec4f,    // His hips' way to the right and ahead [m], the shoulders' turn to the right against the feet [rad], and his breath [m]
};
struct Pilot {
  now: Stance,
  before: Stance,
  neck: vec4f,               // Where the head turns
  eye: array<vec4f, 2>,      // The eyes' middles and radii, the left one first
};
struct Vertex {
  @location(0) place: vec4f,  // / 2 m; how far the breath moves it
  @location(1) normal: vec4f,
  @location(2) uv: vec2f,
  @location(3) tint: vec4f,   // Square root of its color; how open it is to the sky
  @location(4) what: vec4f,   // Kind / 255, share of the head's turn, two numbers of the kind's own
  @location(5) moved: vec4f,  // / 5 cm
};
const HOODIE = 0u;
const CHINO = 1u;
const COTTON = 2u;
const STUFF = 3u;
const METAL = 4u;
const HAND = 5u;
const SKIN = 6u;
const EYE = 7u;
const HAIR = 8u;
const LASH = 9u;
const LENS = 10u;

fn kind_of(v: Vertex) -> u32 { return u32(v.what.x * 255.0 + 0.5); }

fn about_x(p: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(p.x, c * p.y - s * p.z, s * p.y + c * p.z); }
fn about_y(p: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(c * p.x + s * p.z, p.y, c * p.z - s * p.x); }
fn about_z(p: vec3f, a: f32) -> vec3f { let c = cos(a); let s = sin(a); return vec3f(c * p.x - s * p.y, s * p.x + c * p.y, p.z); }

// A direction of a part as he holds it; `way` from the eye's or the head's axes to his own
fn in_eye(d: vec3f, e: vec2f) -> vec3f { return about_z(about_x(d, e.y), -e.x); }
fn in_head(d: vec3f, h: vec4f, share: f32) -> vec3f { return about_z(about_y(about_x(d, h.y * share), h.z * share), -h.x * share); }
fn twist(z: f32, s: Stance) -> f32 { return -s.sway.z * smoothstep(0.15, 1.2, z); }

fn held(v: Vertex, s: Stance) -> vec3f {
  var p = v.place.xyz * 2.0;
  let kind = kind_of(v);
  if (kind == EYE) {
    let k = u32(v.what.w + 0.5);
    p = pilot.eye[k].xyz + in_eye(p - pilot.eye[k].xyz, select(s.eyes.xy, s.eyes.zw, k == 1u));
  } else if (kind == SKIN || kind == LASH) {
    p += v.moved.xyz * 0.05 * s.head.w;
  }
  p += v.normal.xyz * v.place.w * s.sway.w;
  p.z += 0.6 * s.sway.w * smoothstep(1.15, 1.45, p.z); // The shoulders rise a little with it
  let share = v.what.y;
  p = pilot.neck.xyz + in_head(p - pilot.neck.xyz, s.head, share);
  p = about_z(p, twist(p.z, s));
  let high = smoothstep(0.0, 1.0, p.z);
  return p + vec3f(s.sway.xy * high * (1.0 - 0.35 * smoothstep(1.0, 1.8, p.z)), 0.0);
}
// The same for a direction, of a normal or a strand
fn facing(d: vec3f, v: Vertex, s: Stance) -> vec3f {
  var n = d;
  if (kind_of(v) == EYE) { n = in_eye(n, select(s.eyes.xy, s.eyes.zw, v.what.w > 0.5)); }
  n = about_z(in_head(n, s.head, v.what.y), twist(v.place.z * 2.0, s));
  return (s.body * vec4f(n, 0.0)).xyz;
}

fn soft_noise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i), hash2(i + vec2f(1.0, 0.0)), u.x), mix(hash2(i + vec2f(0.0, 1.0)), hash2(i + 1.0), u.x), u.y);
}
