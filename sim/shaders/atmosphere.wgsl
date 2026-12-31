// The air's light: what it is made of, and what every shader asks of it. The tables behind it are made in sky_tables.wgsl, clouds in clouds*.wgsl.
//
// After Hillaire, "A Scalable and Production Ready Sky and Atmosphere Rendering Technique" (2020). Red, green and blue are linear sRGB, and the
// coefficients those that agree best with the spectrum over 0.3 to 38 air masses (tables/sky_colors.py). Heights are above the sea [m].

const PLANET = 6371000.0;
const GROUND = 1300.0;   // The planet of the tables ends here: the valley's floor and what one sees over the passes
const TOP = 100000.0;
const RAYLEIGH = vec3f(6.51e-6, 12.0e-6, 27.5e-6);       // [1/m] at the sea, 8 km to a factor of e
const OZONE = vec3f(2.01e-6, 1.71e-6, 0.0);              // [1/m] at 25 km, none 15 km above and below: 300 Dobson
const AEROSOL = vec3f(0.85, 1.05, 1.38);                 // Of its extinction at 550 nm: Angstrom exponent 1.3
const AEROSOL_ALBEDO = 0.93;                             // Continental background aerosol of the Alps
const AEROSOL_HEIGHT = 1400.0;                           // The boundary layer, as a factor of e
const SUN_COLOR = vec3f(1.092, 0.977, 0.958);            // Above the air, luminance 1
const SUN_RADIUS = 0.00465;                              // [rad]
const EARTH_ALBEDO = vec3f(0.100, 0.103, 0.088);         // Meadows, woods, rock, roads and roofs together: white walls over it are neutral to bluish in the shade (judged by photographs)

struct Air { rayleigh: vec3f, aerosol: vec3f, ozone: vec3f }; // Extinction [1/m]
fn aerosol_at_ground() -> f32 { return max(3.912 / globals.weather.z - 1.0e-5, 1.0e-6); } // Koschmieder's visibility, less the molecules' part
fn air_at(h: f32) -> Air {
  return Air(RAYLEIGH * exp(-h / 8000.0), AEROSOL * aerosol_at_ground() * exp(-(h - GROUND) / AEROSOL_HEIGHT), OZONE * max(0.0, 1.0 - abs(h - 25000.0) / 15000.0));
}
fn extinction(a: Air) -> vec3f { return a.rayleigh + a.aerosol + a.ozone; }

fn rayleigh_phase(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }
fn henyey(c: f32, g: f32) -> f32 { return (1.0 - g * g) / (4.0 * PI * pow(max(1.0 + g * g - 2.0 * g * c, 1e-6), 1.5)); }
fn aerosol_phase(c: f32) -> f32 { return mix(henyey(c, 0.05), henyey(c, 0.78), 0.82); } // Two lobes, mean cosine 0.65
// Of droplets some 12 micrometres wide: Jendersie and d'Eon, "An Approximate Mie Scattering Function for Fog and Cloud Rendering" (2023). The
// foremost peak is blunted, as a picture cannot hold it. `flat`: 0 as it is, to 1 for light that has been scattered often
fn droplet_phase(c: f32, flat: f32) -> f32 {
  let g = mix(0.97, 0.25, flat);
  let d = mix(0.51, 0.1, flat);
  let draine = henyey(c, d) * (1.0 + 26.0 * c * c) / (1.0 + 26.0 * (1.0 + 2.0 * d * d) / 3.0);
  return mix(henyey(c, g), draine, mix(0.47, 0.3, flat));
}

// ---- The morning's mist on the valley's floor: droplets, as dense everywhere up to MIST_TOP, then thinning out

const MIST_TOP = 28.0;  // Over the meadow [m, world z]
const MIST_EDGE = 9.0;  // [m] to a factor of e above it
fn mist_strength() -> f32 { // [1/m]: 700 m of sight at its best
  let hour = globals.clock.z;
  let time = smoothstep(2.5, 5.0, hour) * (1.0 - smoothstep(6.6, 8.8, hour)) + 0.35 * smoothstep(20.5, 22.5, hour) + 0.35 * (1.0 - smoothstep(1.0, 2.5, hour));
  return 0.0055 * time * exp(-dot(globals.wind.xy, globals.wind.xy) / 6.0) * (1.0 - 0.8 * globals.weather.x);
}
fn mist_profile(z: f32) -> f32 { return 1.0 / (1.0 + exp((z - MIST_TOP) / MIST_EDGE)); }
fn mist_above(z: f32) -> f32 { return MIST_EDGE * log(1.0 + exp(min(-(z - MIST_TOP) / MIST_EDGE, 60.0))); } // Integral of the profile from z up [m]

// ---- The tables' coordinates

// Of a path from height h toward the top at a cosine to the zenith (Bruneton 2017)
fn transmittance_uv(h: f32, mu: f32) -> vec2f {
  let bottom = PLANET + GROUND;
  let r = PLANET + max(h, GROUND + 1.0);
  let top = PLANET + TOP;
  let H = sqrt(top * top - bottom * bottom);
  let rho = sqrt(max(r * r - bottom * bottom, 0.0));
  let d = max(-r * mu + sqrt(max(r * r * (mu * mu - 1.0) + top * top, 0.0)), 0.0);
  let least = top - r;
  return vec2f((d - least) / max(rho + H - least, 1.0), rho / H) * vec2f(255.0 / 256.0, 63.0 / 64.0) + vec2f(0.5 / 256.0, 0.5 / 64.0);
}
fn to_top(h: f32, mu: f32) -> vec3f { return textureSampleLevel(transmittance_lut, samp, transmittance_uv(h, mu), 0.0).rgb; }
// Of a far light's disc over the planet's edge, seen from height h
fn over_edge(h: f32, mu: f32) -> f32 {
  let s = (PLANET + GROUND) / (PLANET + max(h, GROUND + 1.0));
  return smoothstep(-SUN_RADIUS, SUN_RADIUS, mu + sqrt(max(1.0 - s * s, 0.0)));
}

// The sky round the camera: azimuth from the light, finest next to it; height finest at the horizon
const BELOW = 0.2;
fn sky_view_uv(dir: vec3f) -> vec2f {
  let l = globals.light.xyz;
  let a = atan2(l.x * dir.y - l.y * dir.x, l.x * dir.x + l.y * dir.y) / PI;
  let e = asin(clamp(dir.z, -1.0, 1.0)) / (0.5 * PI);
  let v = select(BELOW - BELOW * sqrt(max(-e, 0.0)), BELOW + (1.0 - BELOW) * sqrt(max(e, 0.0)), e >= 0.0);
  return vec2f((0.5 + 0.5 * sign(a) * sqrt(abs(a))) * 255.0 / 256.0 + 0.5 / 256.0, v); // Both outermost columns look straight away from the light
}
fn sky_view_dir(uv: vec2f) -> vec3f {
  let l = globals.light.xyz;
  let u = (uv.x * 256.0 - 0.5) / 255.0 * 2.0 - 1.0;
  let a = PI * u * abs(u) + atan2(l.y, l.x);
  let k = select((uv.y - BELOW) / (1.0 - BELOW), (BELOW - uv.y) / BELOW, uv.y < BELOW);
  let e = 0.5 * PI * k * k * select(1.0, -1.0, uv.y < BELOW);
  return vec3f(cos(a) * cos(e), sin(a) * cos(e), sin(e));
}

// The air between: slices whose distance grows as an exponential
const AERIAL_FAR = 60000.0;
const AERIAL_GROWTH = 7.0;
fn aerial_distance(w: f32) -> f32 { return AERIAL_FAR * (exp(AERIAL_GROWTH * w) - 1.0) / (exp(AERIAL_GROWTH) - 1.0); }
fn aerial_w(d: f32) -> f32 { return log(1.0 + d / AERIAL_FAR * (exp(AERIAL_GROWTH) - 1.0)) / AERIAL_GROWTH; }

// ---- What the other shaders ask

// Of the sun (by night the moon: globals.light) at a rel position, before clouds and shadows [klx], square to it
fn sun_light(rel: vec3f) -> vec3f {
  let h = globals.eye.w + rel.z;
  let mu = globals.light.z;
  let mist = exp(-mist_strength() * mist_above(globals.eye.z + rel.z) / max(mu, 0.02));
  return globals.light.w * SUN_COLOR * to_top(h, mu) * over_edge(h, mu) * mist;
}
// The clear sky's luminance in a direction [kcd/m^2]; with the sun's disc or without
fn sky_luminance(dir: vec3f, with_sun: bool) -> vec3f {
  var c = textureSampleLevel(sky_view_lut, samp, sky_view_uv(dir), 0.0).rgb;
  if (with_sun) { c += sun_disc(dir); }
  return c;
}
// Darker toward its limb (Hestroffer and Magnan 1998)
fn sun_disc(dir: vec3f) -> vec3f {
  let x = length(dir - globals.sun.xyz) / SUN_RADIUS;
  if (x >= 1.0 || dir.z < 0.0) { return vec3f(0.0); }
  let limb = pow(vec3f(1.0 - x * x), vec3f(0.397, 0.503, 0.652) * 0.5) * vec3f(1.2, 1.25, 1.33);
  let mist = exp(-mist_strength() * mist_above(globals.eye.z) / max(dir.z, 0.02));
  return min(globals.sun.w * SUN_COLOR * limb * to_top(globals.eye.w, dir.z) * mist / (PI * SUN_RADIUS * SUN_RADIUS), vec3f(60000.0));
}
// The whole sky behind the picture at a pixel, in the direction it looks: with the sun and the clouds
fn sky_behind(dir: vec3f, uv: vec2f) -> vec3f {
  let c = textureSampleLevel(clouds, samp, uv, 0.0);
  return c.rgb + c.a * sky_luminance(dir, true);
}
// The sky's and the lit land's luminance in a direction, clouds and all, blurred as a surface of that roughness mirrors it [kcd/m^2]
fn sky_reflection(dir: vec3f, roughness: f32) -> vec3f {
  return textureSampleLevel(sky_dome, samp, oct_encode(dir), dome_level(roughness)).rgb;
}
fn dome_level(roughness: f32) -> f32 { return 5.0 * sqrt(saturate(roughness)); }
// The irradiance of the sky, its clouds and the lit land on a surface [klx]
fn sky_irradiance(n: vec3f) -> vec3f {
  let c = sky_light[0].rgb + sky_light[1].rgb * n.x + sky_light[2].rgb * n.y + sky_light[3].rgb * n.z + sky_light[4].rgb * n.x * n.y + sky_light[5].rgb * n.y * n.z
    + sky_light[6].rgb * (3.0 * n.z * n.z - 1.0) + sky_light[7].rgb * n.x * n.z + sky_light[8].rgb * (n.x * n.x - n.y * n.y);
  return max(c, vec3f(0.0));
}
// What clear air lets through between the camera and a rel position
fn clear_between(rel: vec3f) -> vec3f {
  let a = air_at(globals.eye.w);
  return exp(-length(rel) * (a.rayleigh * mean_exp(rel.z / 8000.0) + a.aerosol * mean_exp(rel.z / AEROSOL_HEIGHT)));
}
fn mean_exp(x: f32) -> f32 { if (abs(x) < 1e-3) { return 1.0 - 0.5 * x; } return (1.0 - exp(-x)) / x; } // Of exp(-x s) for s from 0 to 1
const LOWEST_CLOUD = 1178.0; // The lowest summit's cloud (slab in render/src/clouds.rs) [m, world z]
// A luminance seen at `rel` through the air between, its mist and its clouds; `uv`: where in the picture
fn through_air(color: vec3f, rel: vec3f, uv: vec2f) -> vec3f {
  let d = length(rel);
  let air = air_between(d, uv);
  if (d < 150.0) { return color * clear_between(rel) * air.a + air.rgb; } // No cloud comes so near
  var clear = color * clear_between(rel) * air.a + air.rgb;
  // The land's map ends some 49 km off, while there is land and haze for 150 km: toward its end it goes over into the sky behind, or a line would show there
  if (d > 22000.0) { clear = mix(clear, sky_luminance(rel / d, false), smoothstep(22000.0, 46000.0, d)); }
  if (max(globals.eye.z, globals.eye.z + rel.z) < min(globals.weather.y, LOWEST_CLOUD) - 80.0) { return clear; } // Under all clouds
  let c = textureSampleLevel(clouds, samp, uv, 0.0);
  let span = textureSampleLevel(cloud_span, samp, uv, 0.0).xy * 1000.0; // Where the cloud on this ray begins and ends [m]
  let in_front = saturate((d - span.x) / max(span.y - span.x, 1.0));
  return clear * mix(1.0, c.a, in_front) + c.rgb * in_front;
}
// The light that the air itself sends from up to a distance, and what its mist lets through
fn air_between(d: f32, uv: vec2f) -> vec4f {
  let first = aerial_distance(0.5 / f32(textureDimensions(aerial_lut).z));
  let air = textureSampleLevel(aerial_lut, samp, vec3f(uv, aerial_w(max(d, first))), 0.0);
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), air, saturate(d / first));
}
// What the clouds let through of the sun at a place. The map lies over the world at the clouds' base, and is seen along the light
const CLOUD_SIDE = 32768.0; // Of the clouds' maps [m], about the origin
fn cloud_light(rel: vec3f) -> f32 {
  let p = globals.eye.xyz + rel;
  let l = globals.light.xyz;
  let at = p.xy + l.xy / max(l.z, 0.03) * (globals.weather.y - p.z);
  let uv = at / CLOUD_SIDE + 0.5;
  let c = textureSampleLevel(cloud_shadow, samp, uv, 0.0); // Optical depth, and between what heights
  let edge = smoothstep(0.5, 0.46, max(abs(uv.x - 0.5), abs(uv.y - 0.5)));
  return exp(-c.r * edge * saturate((c.b - p.z) / max(c.b - c.g, 1.0)));
}
