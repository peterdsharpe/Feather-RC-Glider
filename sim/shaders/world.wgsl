// The light and the air around every surface, for passes that draw with the whole frame bound (Frame::world). What fills these
// textures: shaders/sky*.wgsl, clouds*.wgsl, the shadow pass, terrain.rs, and the app (the wind map).

@group(0) @binding(6) var transmittance_lut: texture_2d<f32>;   // Of the air toward the top, by height and zenith angle
@group(0) @binding(7) var sky_view_lut: texture_2d<f32>;        // The sky's luminance round the camera, without the sun's disc
@group(0) @binding(8) var<storage, read> sky_light: array<vec4f, 9>; // The sky's (and the ground's) irradiance as spherical harmonics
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

// The terrain near the origin: 2048 x 2048 heights, GROUND_STEP apart, the middle one at the world's origin. 0 where terrain.rs has not filled it
const GROUND_STEP = 0.5;
fn ground_at(world: vec2f) -> f32 {
  let p = world / GROUND_STEP + 1023.5;
  let i = clamp(vec2i(floor(p)), vec2i(0), vec2i(2046));
  let f = saturate(p - vec2f(i));
  let h = vec4f(textureLoad(ground_height, i, 0).x, textureLoad(ground_height, i + vec2i(1, 0), 0).x, textureLoad(ground_height, i + vec2i(0, 1), 0).x, textureLoad(ground_height, i + 1, 0).x);
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
