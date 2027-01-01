// What every shader shares: the frame, the samplers, and the G-buffer.
//
// World axes: x east, y north, z up [m]. A "rel" position is a world position less the camera's (globals.eye), so that floats stay fine far
// from the origin. Depth is reversed and infinite: 1 at the near plane, 0 at the horizon and the sky.
// Light: illuminance in klx, luminance in kcd/m^2. The sun is about 128 klx above the atmosphere, a clear sky some 2 to 8 kcd/m^2.

struct Globals {
  view_proj: mat4x4f,       // rel to clip, with this frame's jitter
  inv_view_proj: mat4x4f,
  view_proj_plain: mat4x4f, // Without the jitter
  prev_view_proj: mat4x4f,  // The last frame's, without jitter, from a rel position of this frame
  view: mat4x4f,            // rel to view axes: x right, y up, z back
  eye: vec4f,               // The camera, world axes; w: its height above the sea [m]
  eye_moved: vec4f,         // Since the last frame; w: the frame's duration [s]
  sun: vec4f,               // Toward the sun; w: illuminance above the atmosphere [klx]
  moon: vec4f,              // Toward the moon; w: the same
  size: vec4f,              // Of the picture as rendered [px], and 1 / size
  out_size: vec4f,          // Of what is averaged over time: the canvas's, at the low level the same as `size`
  jitter: vec4f,            // Of this frame and of the last [clip units]
  lens: vec4f,              // tan(half the vertical field of view), aspect, near plane [m], exposure (luminance times this is 1 at white)
  clock: vec4f,             // Time [s, wraps at 4096], frame number (wraps at 65536), hour, day of the year
  wind: vec4f,              // Mean wind at 10 m, x and y [m/s]; the gusts' rms; side of the wind map [m]
  weather: vec4f,           // Cloud cover, cloud base [m, world z], visibility [m], sun's elevation [rad]
  wind_map: vec4f,          // The wind map's lower left corner, world x and y [m]; the light's gain by night (night_gain); the shadow cascades that this frame draws, a bit each
  cascades: array<mat4x4f, 4>, // rel to each shadow cascade's clip, xy and depth
  cascade_far: vec4f,       // To what distance each goes [m]
  cascade_texel: vec4f,     // Size of each one's texel on the ground [m]
  cascade_depth: vec4f,     // From each one's near plane to its far one, along the light [m]
  light: vec4f,             // Toward what lights the world and throws the shadows, the sun or, once that is well down, the moon; w: its illuminance above the atmosphere [klx]
  picture: vec4f,           // Level of quality (0 to 3); 1 if all stands still and frames are averaged; night to the eye (0 to 1); aperture [m]
  focus: vec4f,             // Distance in focus [m]; the exposure over the last frame's; pixels of the picture as rendered to one of the canvas; and to one of the light from around
  white: vec4f,             // What the picture's red, green and blue are multiplied by, as an eye is used to the light's color (render/src/eye.rs)
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(0) @binding(1) var samp: sampler;          // Trilinear, clamped
@group(0) @binding(2) var samp_repeat: sampler;   // Trilinear, 8x anisotropic, repeating
@group(0) @binding(3) var samp_point: sampler;    // Nearest, clamped
@group(0) @binding(4) var samp_shadow: sampler_comparison;
@group(0) @binding(5) var blue_noise: texture_2d<f32>; // 64 x 64, four independent channels, tiles

const PI = 3.14159265359;

// By night light would fall under what half floats hold: then every illuminance and luminance, the sun's and moon's in the globals too, is kept
// times this, and the exposure (lens.w) takes it back out. By day it is 1. Whatever shines by itself must be multiplied by it.
fn night_gain() -> f32 { return globals.wind_map.z; }

fn saturate3(v: vec3f) -> vec3f { return clamp(v, vec3f(0.0), vec3f(1.0)); }
// The lit picture, and what passes over it add, is kept times the exposure (white is about 1): a night's light would fall under what half floats hold
fn exposed(luminance: vec3f) -> vec3f { return min(luminance * globals.lens.w, vec3f(60000.0)); }
fn luminance(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// Blue noise at a pixel, a new pattern each frame [0, 1)
fn noise_at(pixel: vec2u) -> vec4f {
  let n = textureLoad(blue_noise, pixel % 64u, 0);
  return fract(n + globals.clock.y * vec4f(0.61803399, 0.75487767, 0.56984029, 0.81917251));
}

fn hash2(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let r = q + dot(q, q.yx + 33.33);
  return fract((r.x + r.y) * r.x);
}

// A triangle over the whole target: draw 3 vertices. uv is (0, 0) at the top left
struct Full { @builtin(position) position: vec4f, @location(0) uv: vec2f };
fn full_triangle(i: u32) -> Full {
  let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Full(vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}

fn rel_of(uv: vec2f, depth: f32) -> vec3f {
  let p = globals.inv_view_proj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
  return p.xyz / p.w;
}
fn ray_of(uv: vec2f) -> vec3f { return normalize(rel_of(uv, 0.5)); }

// Where a point of the picture was in the last frame [uv]: `rel` now, and `moved` since then (world axes, 0 for what stands still)
fn uv_before(rel: vec3f, moved: vec3f) -> vec2f {
  let p = globals.prev_view_proj * vec4f(rel - moved + globals.eye_moved.xyz, 1.0);
  return vec2f(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w);
}

fn oct_encode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let q = select((1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0)), p, n.z >= 0.0);
  return q * 0.5 + 0.5;
}
fn oct_decode(e: vec2f) -> vec3f {
  let p = e * 2.0 - 1.0;
  var n = vec3f(p, 1.0 - abs(p.x) - abs(p.y));
  let t = max(-n.z, 0.0);
  n = vec3f(n.xy + select(vec2f(t), vec2f(-t), n.xy >= vec2f(0.0)), n.z);
  return normalize(n);
}

// ---- The G-buffer: what an opaque surface says of itself, for shaders/lighting.wgsl to light

const KIND_PLAIN = 0u;
const KIND_LEAF = 1u;   // Thin: light comes through it from behind, `through` of what falls on it, in the albedo's color; `coat` 1: it is no plant's
const KIND_COATED = 2u; // A clear, smooth coat over it: `coat`
const KIND_GLOW = 3u;   // Its albedo times `coat` * 64 is its luminance [kcd/m^2]

struct Surface {
  albedo: vec3f,    // Linear
  normal: vec3f,    // World axes
  roughness: f32,   // Perceptual, 0 to 1
  metal: f32,
  occlusion: f32,   // 1: open to the whole sky
  through: f32,
  coat: f32,
  kind: u32,
};
fn surface(albedo: vec3f, normal: vec3f, roughness: f32) -> Surface { return Surface(albedo, normal, roughness, 0.0, 1.0, 0.0, 0.0, KIND_PLAIN); }

struct GBuffer {
  @location(0) albedo: vec4f,   // rgba8unorm-srgb: albedo, occlusion
  @location(1) normal: vec4f,   // rgb10a2unorm: octahedral normal, roughness, kind / 3
  @location(2) matter: vec4f,   // rgba8unorm: metal, through, coat
  @location(3) motion: vec2f,   // rg16float: uv now less uv in the last frame, without jitter
};
// `rel` and `moved` as in uv_before
fn motion_of(rel: vec3f, moved: vec3f) -> vec2f {
  let p = globals.view_proj_plain * vec4f(rel, 1.0);
  return vec2f(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w) - uv_before(rel, moved);
}
fn gbuffer_moving(s: Surface, motion: vec2f) -> GBuffer {
  return GBuffer(vec4f(s.albedo, s.occlusion), vec4f(oct_encode(s.normal), s.roughness, f32(s.kind) / 3.0), vec4f(s.metal, s.through, s.coat, 0.0), motion);
}
fn gbuffer(s: Surface, rel: vec3f, moved: vec3f) -> GBuffer { return gbuffer_moving(s, motion_of(rel, moved)); }
