// Houses, posts, walls, the pilot and his things (sim/world/shapes.py has their form).

// A cow's `air` has the turn of its moves as x
struct Place { now: mat4x4f, before: mat4x4f, air: vec4f, air_before: vec4f }; // To rel, now and in the last frame; the wind's x and y at the ribbon, how far it has run, time
struct Vertex {
  @location(0) place: vec3f,
  @location(1) normal: vec4f,
  @location(2) uv: vec2f,
  @location(3) tint: vec4f,
  @location(4) skin: vec4u,
};
const SKIN_PLAIN = 32u;
const SKIN_TIN = 33u;
const SKIN_GLASS = 34u;
const SKIN_CLOTH = 35u;
const SKIN_RIBBON = 36u;
const SKIN_HIDE = 37u;
const SKIN_WIRE = 38u;
const SKIN_TILES = 39u;
const SKIN_SLATES = 40u;
const SKIN_SHINGLES = 41u;
const SKIN_SEAM = 42u;
const SKIN_SKIN = 43u;
const SKIN_RUBBLE = 44u;
const SKIN_PAINT = 45u;

const RIBBON = vec2f(0.75, 0.018); // Its length and width [m]
const FALL_SPEED = 1.7; // Wind that lifts silk ribbon to 45 degrees [m/s], judged: 40 g/m2 of cloth at a drag coefficient of about 0.25

// Where a point of the ribbon is from the rod's tip, `s` along it and `v` across: hanging in still air, streaming and fluttering in wind
fn ribbon_at(s: f32, v: f32, air: vec4f) -> vec3f {
  let speed = length(air.xy);
  let way = select(vec2f(1.0, 0.0), air.xy / max(speed, 1e-3), speed > 0.05);
  let lift = atan(speed * speed / (FALL_SPEED * FALL_SPEED)); // From straight down
  let x = s * RIBBON.x;
  let flutter = min(speed * 0.35, 1.0);
  let wave = sin(9.0 * x - 5.0 * air.z) * 0.6 + sin(17.0 * x - 9.0 * air.z + 1.3) * 0.3 + 0.35 * sin(3.0 * x - 1.7 * air.w) ;
  let across = vec2f(-way.y, way.x);
  let out = x * sin(lift) + 0.02 * s;
  let down = x * cos(lift);
  let twist = 1.4 * s * sin(2.1 * air.w + 5.0 * s) * flutter + 0.6 * s;
  let edge = (v - 0.5) * RIBBON.y;
  let p = way * out + across * (wave * 0.09 * s * flutter + 0.02 * s * sin(air.w));
  return vec3f(p + across * edge * sin(twist), -down + wave * 0.03 * s * flutter + edge * cos(twist));
}
fn local(v: Vertex, air: vec4f) -> vec3f {
  if (v.skin.w == SKIN_RIBBON) { return ribbon_at(v.uv.x, v.uv.y, air); }
  if (v.skin.w == SKIN_HIDE) { // The head goes about the grass, the tail against flies
    let head = smoothstep(0.55, 1.1, v.place.y);
    let tail = smoothstep(-0.9, -1.0, v.place.y) * smoothstep(1.2, 0.5, v.place.z);
    let t = air.w;
    let swish = sin(2.3 * t + air.x) * max(sin(0.31 * t + 2.0 * air.x), 0.0);
    return v.place + vec3f(head * 0.10 * sin(0.45 * t + air.x) + tail * 0.22 * swish, 0.0, head * 0.02 * sin(1.7 * t + 3.0 * air.x));
  }
  return v.place;
}
