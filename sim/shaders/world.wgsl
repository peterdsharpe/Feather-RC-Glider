// The light and the air around every surface (bound in Frame::world), the terrain and the wind (in Frame::land: a shader can have the ones or the
// others, as WebGPU promises only 16 textures to a stage; which is which: WORLD and LAND in renderer.rs). What fills these
// textures: shaders/sky*.wgsl, clouds*.wgsl, the shadow pass, terrain.rs, and the app (the wind map).

@group(0) @binding(6) var transmittance_lut: texture_2d<f32>;   // Of the air toward the top, by height and zenith angle
@group(0) @binding(7) var sky_view_lut: texture_2d<f32>;        // The sky's luminance round the camera, without the sun's disc
@group(0) @binding(8) var<uniform> sky_light: array<vec4f, 9>; // The sky's (and the ground's) irradiance as spherical harmonics
@group(0) @binding(9) var aerial_lut: texture_3d<f32>;          // The air's own light and what its mist lets through, over the picture and the distance
@group(0) @binding(10) var shadow_map: texture_depth_2d_array;
@group(0) @binding(11) var cloud_shadow: texture_2d<f32>;       // Optical depth of the clouds along the sun's light, and between what heights [m]
@group(0) @binding(12) var wind_texture: texture_2d<f32>;       // Wind near the ground round the camera, x and y [m/s]
@group(0) @binding(13) var ground_height: texture_2d<f32>;      // Height of the terrain round the origin [m]
@group(0) @binding(14) var clouds: texture_2d<f32>;             // Over the picture: the clouds' light and that of the air before them, and what they let through
@group(0) @binding(15) var cloud_span: texture_2d<f32>;         // And at what distances they begin and end [km]
@group(0) @binding(16) var sky_dome: texture_2d<f32>;           // The sky and the lit land all round (octahedral), each mip as a rougher surface mirrors it

// The wind at a place near the ground [m/s], gusts and all
fn wind_at(world: vec2f) -> vec2f {
  return textureSampleLevel(wind_texture, samp, (world - globals.wind_map.xy) / globals.wind.w, 0.0).xy;
}

// ---- The terrain (sim/world, terrain.rs): squares about the origin, the first two here, two wider ones in ground.wgsl

@group(0) @binding(17) var ground_height_wide: texture_2d<f32>; // As ground_height, of the second square
@group(0) @binding(18) var ground_color: texture_2d<f32>;       // Albedo, from the air, of the first square
@group(0) @binding(19) var ground_color_wide: texture_2d<f32>;  // and of the second
@group(0) @binding(20) var ground_cover: texture_2d<f32>;       // What covers it, COVER_HALF about: COVER_ kind / 255; distance to the road's edge and to the stream's (0.5: at it, over 0.5: outside, 0.1 m a step of 1/255)
@group(0) @binding(21) var ground_shade: texture_2d_array<f32>; // The mountains' shadow, by place: under what height the sun is all hidden, over what height all there is [m]; near and far
@group(0) @binding(22) var ground_open: texture_2d<f32>;        // Share of the sky that the ground sees over the mountains, and how hollow it is over 7 m and over 25 m (0.5: a plane), SHADE_HALF.x about
@group(0) @binding(23) var meadow_clumps: texture_2d<f32>;      // The clumps of grass that stand out of the turf (grass.rs), CLUMPS_SIDE about, repeating: how high, slope x and y (0.5: none), uneven noise

const LAYER_HALF = array(512.0, 3072.0, 12288.0, 49152.0); // Half of each square's side [m]
// The same for one that is not known beforehand: an array's place in it is slow to look up on an Intel
fn layer_half(k: i32) -> f32 { return select(768.0 * f32(1u << (2u * u32(k))), 512.0, k == 0); }
const SEAM = 0.1; // Over this last share of its half side a square goes over into the next
const COVER_HALF = 1024.0;
const SHADE_HALF = vec2f(3072.0, 49152.0);

const COVER_SHORT = 0u;  // Mown or grazed meadow
const COVER_LONG = 1u;   // Hay meadow
const COVER_SOIL = 2u;   // Paths, trodden and bare earth
const COVER_GRAVEL = 3u;
const COVER_ROCK = 4u;
const COVER_SCREE = 5u;
const COVER_ASPHALT = 6u;
const COVER_FOREST = 7u; // Under trees
const COVER_SNOW = 8u;
const COVER_WATER = 9u;
const COVER_BUILT = 10u; // Under a house

fn between(t: texture_2d<f32>, world: vec2f, half: f32) -> f32 {
  let n = vec2i(textureDimensions(t));
  let p = (world + half) / (2.0 * half) * vec2f(n) - 0.5;
  let i = clamp(vec2i(floor(p)), vec2i(0), max(n - 2, vec2i(0)));
  let f = saturate(p - vec2f(i));
  let h = vec4f(textureLoad(t, i, 0).x, textureLoad(t, i + vec2i(1, 0), 0).x, textureLoad(t, i + vec2i(0, 1), 0).x, textureLoad(t, i + 1, 0).x);
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
// Height of the ground [m], within 3 km of the origin: what the airplane lands on
fn ground_at(world: vec2f) -> f32 {
  let far = max(abs(world.x), abs(world.y)) / LAYER_HALF[0];
  let over = saturate((far - 1.0 + SEAM) / SEAM);
  if (over == 0.0) { return between(ground_height, world, LAYER_HALF[0]); }
  let wide = between(ground_height_wide, world, LAYER_HALF[1]);
  if (over == 1.0) { return wide; }
  return mix(between(ground_height, world, LAYER_HALF[0]), wide, over);
}
// Albedo of the ground as seen from afar: grass, soil and all, some half a metre of it averaged, within 3 km of the origin
fn ground_albedo(world: vec2f) -> vec3f {
  let far = max(abs(world.x), abs(world.y)) / LAYER_HALF[0];
  let near = textureSampleLevel(ground_color, samp, world / (2.0 * LAYER_HALF[0]) + 0.5, 1.0).rgb;
  let wide = textureSampleLevel(ground_color_wide, samp, world / (2.0 * LAYER_HALF[1]) + 0.5, 0.0).rgb;
  return mix(near, wide, saturate((far - 1.0 + SEAM) / SEAM));
}
// What covers the ground: one of COVER_
fn ground_cover_at(world: vec2f) -> u32 {
  let n = vec2i(textureDimensions(ground_cover));
  let i = clamp(vec2i(floor((world / (2.0 * COVER_HALF) + 0.5) * vec2f(n))), vec2i(0), n - 1);
  return u32(textureLoad(ground_cover, i, 0).x * 255.0 + 0.5);
}
// The share of the sun's disc that stands over the mountains, seen from a rel position: at any height, in the air too
fn terrain_shadow(rel: vec3f) -> f32 {
  let p = rel + globals.eye.xyz;
  let far = max(abs(p.x), abs(p.y)) / SHADE_HALF.x;
  let k = select(0, 1, far > 1.0 - 0.5 * SEAM);
  let s = textureSampleLevel(ground_shade, samp, p.xy / (2.0 * SHADE_HALF[k]) + 0.5, k, 0.0).xy;
  let slack = 0.4 + 0.002 * abs(p.z); // The heights' own rounding
  return smoothstep(s.x, max(s.y, s.x + 0.1), p.z + slack);
}
