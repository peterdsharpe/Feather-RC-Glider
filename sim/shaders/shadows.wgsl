// The sun's shadows from the cascades, as soft as the sun is wide and what throws them is far.

const LIGHT_SPREAD = 0.00465; // Tangent of the sun's (and the moon's) angular radius, 0.266 degrees

// Numbers known to the compiler, and no way out of a loop: the graphics card then asks for all of a loop's texels at once, and waits once
const LOOKS = 3;
const TAPS = 4;

// How many cascades end before a distance. Counted in whole numbers: a dot() of constants alone is one of doubles in Firefox's HLSL, which its compiler refuses.
fn cascades_before(distance: f32) -> i32 {
  let past = vec4f(distance) > globals.cascade_far;
  return i32(past.x) + i32(past.y) + i32(past.z) + i32(past.w);
}

fn vogel(k: i32, n: i32, turn: f32) -> vec2f {
  let a = f32(k) * 2.39996323 + turn;
  return sqrt((f32(k) + 0.5) / f32(n)) * vec2f(cos(a), sin(a));
}

// The share of the light that reaches a point of a surface: 0 in shadow
fn sun_visibility(rel: vec3f, normal: vec3f, pixel: vec2u) -> f32 {
  let noise = noise_at(pixel);
  let distance = length(rel) * (1.0 + 0.12 * noise.z); // Cascades mix pixel by pixel where they meet; shaders/temporal.wgsl smooths it
  let i = cascades_before(distance);
  if (i == 4) { return 1.0; }
  let texel = globals.cascade_texel[i];
  let m = globals.cascades[i];
  let side = f32(textureDimensions(shadow_map).x);
  let radius = texel * side * 0.5;         // Of the cascade [m]
  let depth = globals.cascade_depth[i];    // From its near to its far plane [m]
  let toward = globals.light.xyz;
  // How the surface falls away from the light across the map, so that a wide filter does not find the surface itself
  let right = vec3f(m[0].x, m[1].x, m[2].x) * radius;
  let up = vec3f(m[0].y, m[1].y, m[2].y) * radius;
  let square = max(dot(normal, toward), 0.25);
  let slope = vec2f(dot(normal, right), dot(normal, up)) / square * radius / depth;
  let grazing = sqrt(max(1.0 - pow(dot(normal, toward), 2.0), 0.0));
  let p = (m * vec4f(rel + normal * texel * (0.8 + 1.8 * grazing), 1.0)).xyz;
  let turn = noise.x * 2.0 * PI;

  // What stands in the way, on average, within the cone that sees the sun's disc
  let search = clamp(min(p.z * depth, 80.0) * LIGHT_SPREAD, 1.5 * texel, 24.0 * texel) / radius;
  // Four texels to a look
  var found = 0.0;
  var blocker = 0.0;
  for (var k = 0; k < LOOKS; k++) {
    let o = vogel(k, LOOKS, turn) * search;
    let q = p.xy + o;
    let z = textureGather(shadow_map, samp_point, vec2f(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y), i);
    let nearer = select(vec4f(0.0), vec4f(1.0), z < vec4f(p.z + dot(slope, o)));
    found += dot(nearer, vec4f(0.25));
    blocker += dot(nearer, z) * 0.25;
  }
  if (found == 0.0) { return 1.0; }
  let end = smoothstep(0.9, 1.0, distance / globals.cascade_far[3]); // Beyond, terrain_shadow has the mountains'
  if (found == f32(LOOKS)) { return end; }
  let away = max(p.z - blocker / found, 0.0) * depth;
  let soft = clamp(away * LIGHT_SPREAD, 0.9 * texel, 24.0 * texel) / radius;
  var lit = 0.0;
  for (var k = 0; k < TAPS; k++) {
    let o = vogel(k, TAPS, turn + 1.7) * soft;
    let q = p.xy + o;
    lit += textureSampleCompareLevel(shadow_map, samp_shadow, vec2f(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y), i, p.z + dot(slope, o));
  }
  return mix(lit / f32(TAPS), 1.0, end);
}

// The same by two looks, with an edge of a texel or two whatever throws it
fn sun_visibility_simple(rel: vec3f, normal: vec3f, pixel: vec2u) -> f32 {
  let noise = noise_at(pixel);
  let distance = length(rel) * (1.0 + 0.12 * noise.z);
  let i = cascades_before(distance);
  if (i == 4) { return 1.0; }
  let texel = globals.cascade_texel[i];
  let p = (globals.cascades[i] * vec4f(rel + normal * texel * 2.4 + globals.light.xyz * texel, 1.0)).xyz;
  let o = vogel(0, 1, noise.x * 2.0 * PI) * 1.5 / f32(textureDimensions(shadow_map).x);
  let uv = vec2f(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y);
  let lit = 0.5 * (textureSampleCompareLevel(shadow_map, samp_shadow, uv + o, i, p.z) + textureSampleCompareLevel(shadow_map, samp_shadow, uv - o, i, p.z));
  return mix(lit, 1.0, smoothstep(0.9, 1.0, distance / globals.cascade_far[3]));
}
