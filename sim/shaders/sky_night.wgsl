// The moon, the stars and the Milky Way: light added to the sky's where nothing stands before it, through the air and the clouds.

struct Night {
  turn: mat4x4f,      // From the equator's axes (x to the vernal point, z to the pole) to the world's
  moon_right: vec4f,  // Of the moon's disc, world axes; w: 1 if its picture is there
  moon_up: vec4f,
};
struct Star { toward: vec3f, light: f32, color: vec3f, spare: f32 }; // Equator's axes; above the air [klx]
@group(1) @binding(0) var<uniform> night: Night;
@group(1) @binding(1) var<storage, read> stars: array<Star>;
@group(1) @binding(2) var moon_picture: texture_2d<f32>;
@group(1) @binding(3) var milky_way: texture_2d<f32>; // By right ascension, growing to the left from 0 h in the middle, and declination

struct Out { @builtin(position) position: vec4f, @location(0) at: vec2f, @location(1) light: vec3f };
fn quad(i: u32) -> vec2f { return array(vec2f(-1, -1), vec2f(1, -1), vec2f(1, 1), vec2f(-1, -1), vec2f(1, 1), vec2f(-1, 1))[i]; }
fn before_it(position: vec4f, dir: vec3f) -> vec3f { // What air and clouds let through
  return textureSampleLevel(clouds, samp, position.xy * globals.size.zw, 0.0).a * to_top(globals.eye.w, dir.z)
    * exp(-mist_strength() * mist_above(globals.eye.z) / max(dir.z, 0.02)) * smoothstep(0.0, 0.01, dir.z);
}

const STAR_SIZE = 0.75; // [px], a Gaussian's
@vertex fn star(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> Out {
  let s = stars[k];
  let dir = (night.turn * vec4f(s.toward, 0.0)).xyz;
  var p = globals.view_proj * vec4f(dir, 0.0);
  let pixel = 2.0 * globals.lens.x * globals.size.w; // [rad]
  let at = quad(i) * 3.0;
  if (dir.z < 0.0 || p.w <= 0.0) { p = vec4f(2.0, 2.0, 0.0, 1.0); }
  let twinkle = 1.0 + 0.35 * (1.0 - dir.z) * (textureLoad(blue_noise, vec2u(vec2f(f32(k) * 7.0, globals.clock.x * 14.0)) % 64u, 0).x - 0.5);
  let light = night_gain() * s.light * s.color * to_top(globals.eye.w, dir.z) * twinkle / (2.0 * PI * STAR_SIZE * STAR_SIZE * pixel * pixel);
  return Out(vec4f(p.xy / p.w + at * STAR_SIZE * 2.0 * globals.size.zw, 0.0, 1.0), at, light);
}
@fragment fn star_light(v: Out) -> @location(0) vec4f {
  return vec4f(exposed(v.light * exp(-0.5 * dot(v.at, v.at)) * textureSampleLevel(clouds, samp, v.position.xy * globals.size.zw, 0.0).a), 0.0);
}

const MOON_RADIUS = 0.00452; // [rad]
@vertex fn moon(@builtin(vertex_index) i: u32) -> Out {
  let at = quad(i) * 1.15;
  let dir = globals.moon.xyz + MOON_RADIUS * (at.x * night.moon_right.xyz + at.y * night.moon_up.xyz);
  let p = globals.view_proj * vec4f(dir, 0.0);
  return Out(vec4f(p.xy, 0.0, p.w), at, vec3f(0.0));
}
@fragment fn moon_light(v: Out) -> @location(0) vec4f {
  let r2 = dot(v.at, v.at);
  let r = sqrt(r2);
  let edge = 1.0 - smoothstep(1.0 - fwidth(r), 1.0 + fwidth(r) * 0.2, r);
  let depth = sqrt(max(1.0 - r2, 0.0));
  let n = v.at.x * night.moon_right.xyz + v.at.y * night.moon_up.xyz - depth * globals.moon.xyz;
  let sun = dot(n, globals.sun.xyz);
  let dust = select(0.0, 2.0 * sun / (sun + depth + 1e-3), sun > 0.0); // Lommel and Seeliger: as bright at the full moon's limb as in its middle
  let tone = mix(1.0, textureSampleLevel(moon_picture, samp, vec2f(0.5 + 0.5 * v.at.x, 0.5 - 0.5 * v.at.y), 0.0).r * 1.7, night.moon_right.w);
  let earthshine = 4e-7;
  return vec4f(exposed(night_gain() * (5.0 * dust + earthshine) * vec3f(1.05, 1.0, 0.88) * tone * edge * before_it(v.position, globals.moon.xyz)), 0.0);
}

struct Whole { @builtin(position) position: vec4f, @location(0) uv: vec2f };
@vertex fn whole(@builtin(vertex_index) i: u32) -> Whole { let f = full_triangle(i); return Whole(f.position, f.uv); }
@fragment fn milky_light(v: Whole) -> @location(0) vec4f {
  let dir = ray_of(v.uv);
  let e = transpose(night.turn) * vec4f(dir, 0.0);
  let uv = vec2f(fract(0.5 - atan2(e.y, e.x) / (2.0 * PI)), 0.5 - asin(clamp(e.z, -1.0, 1.0)) / PI);
  let c = textureSampleLevel(milky_way, samp, uv, 0.0).rgb;
  return vec4f(exposed(night_gain() * c * 1.3e-6 * before_it(v.position, dir)), 0.0); // Its brightest clouds: 20 magnitudes a square second of arc
}
