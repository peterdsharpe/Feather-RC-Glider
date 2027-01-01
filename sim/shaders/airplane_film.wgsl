// The wing's film: 7.5 micrometres of polyester on the ribs' tops, clear but for its two faces' reflection. (Its thin-film colors are not left
// out: at this thickness the orders lie 12 nm apart, and what an eye or a camera sees as red, green or blue averages 8 of them or more: under
// 0.05 percent of tint is left at any angle, by its own integral over the wavelengths. They show under 2 micrometres.)
@group(1) @binding(0) var<uniform> moving: Moving;

const INDEX = 1.65; // Of polyester
const HAZE = 0.01;  // What it scatters, as clear polyester film's data sheets have it (0.5 to 1.5 percent): most of it onward, near to where the light goes

@vertex fn vs(v: In) -> Out {
  let now = placed(0u, v, vec3f(0, 1, 0));
  // Half a millimetre nearer than it is, so that no rib's cap comes through what is glued to it
  let p = moving.clip * vec4f(now.rel, 1.0);
  // Shadows on it are too faint to see: it has the sun as a point over the airplane has it
  let over = moving.shapes[0].bones[0][3].xyz + globals.light.xyz * 1.5;
  let sun = sun_light(over) * cloud_light(over) * sun_visibility_simple(over, globals.light.xyz, vec2u(0u));
  return Out(vec4f(p.xy, p.z * (1.0 + 0.0005 / max(p.w, 0.02)), p.w), now.rel, sun, now.normal, now.rel - placed(1u, v, vec3f(0, 1, 0)).rel, v.place, v.uv, 0u);
}

fn bumps(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash2(i), hash2(i + vec2f(1, 0)), u.x), mix(hash2(i + vec2f(0, 1)), hash2(i + 1.0), u.x), u.y) - 0.5;
}
// The height [m] of what the iron has left in it: faint folds that run out of each bay's corners, and a slow unevenness of the whole
fn height(place: vec3f, uv: vec2f) -> f32 {
  let bay = floor(uv.y);
  let across = fract(uv.y);
  let corner = vec2f(select(1.0 - uv.x, uv.x, uv.x < 0.5), min(across, 1.0 - across)) * vec2f(0.13, 0.148);
  let r = length(corner);
  let own = bay * 4.0 + select(0.0, 1.0, uv.x < 0.5) + select(0.0, 2.0, across < 0.5) + select(0.0, 40.0, place.y < 0.0);
  let angle = atan2(corner.y, corner.x);
  let strength = 0.35 + hash2(vec2f(own, 3.7));
  let folds = sin(angle * (13.0 + 9.0 * hash2(vec2f(own, 1.3))) + 6.0 * hash2(vec2f(own, 8.1)) + 1.5 * bumps(vec2f(r * 90.0, own)));
  return folds * r * exp(-r / 0.022) * smoothstep(0.0, 0.004, r) * 0.0045 * strength + bumps(place.xy / vec2f(0.022, 0.035)) * 3.5e-5;
}

// Its motion too: before the sky or the ground the film is at once glass and what moves
struct Film { @location(0) color: vec4f, @location(1) motion: vec2f };
@fragment fn fs(v: Out) -> Film {
  let view = normalize(-v.rel);
  var n = normalize(v.normal);
  // Its slope from its height at the pixel's neighbours, on the surface
  let h = height(v.place, v.uv);
  let dx = dpdx(v.rel);
  let dy = dpdy(v.rel);
  let r1 = cross(dy, n);
  let r2 = cross(n, dx);
  let det = dot(dx, r1);
  let fade = 1.0 - smoothstep(0.0015, 0.006, max(length(dx), length(dy)));
  n = normalize(n - sign(det) * (dpdx(h) * r1 + dpdy(h) * r2) / max(abs(det), 1e-12) * fade);
  if (dot(n, view) < 0.0) { n = -n; }
  let c = max(dot(n, view), 0.02);
  // Of a sheet: what its two faces send back, each polarization by Fresnel's own law, all orders added
  let t = sqrt(1.0 - (1.0 - c * c) / (INDEX * INDEX));
  let one = vec2f((c - INDEX * t) / (c + INDEX * t), (INDEX * c - t) / (INDEX * c + t));
  let r = 2.0 * one * one / (1.0 + one * one);
  let back = 0.5 * (r.x + r.y);
  let sun = v.moved; // Its vertices bring it there
  let l = globals.light.xyz;
  if (moving.paint.x > 0.5) { // The forces' colors, on the side that is seen
    let top = dot(v.normal, view) > 0.0;
    let color = lit(wing_color(v.place, top), n);
    return Film(vec4f(color, 1.0) * saturate((1.0 - v.uv.x) / max(fwidth(v.uv.x), 1e-6)), motion_of(v.rel, v.along));
  }
  let half = normalize(l + view);
  let a = 0.012; // About the sun's own half width: what the film spreads is less
  var color = back * sky_reflection(reflect(-view, n), 0.02);
  color += back * ggx(saturate(dot(n, half)), a) * smith(saturate(dot(n, l)), c, a) * saturate(dot(n, l)) * sun;
  let onward = select(0.3, 0.7 + 8.0 * pow(saturate(dot(-l, view)), 12.0), dot(n, l) < 0.0); // (The shares judged)
  color += HAZE * (0.3 * sky_irradiance(n) + 0.7 * sky_irradiance(-n) + onward * abs(dot(n, l)) * sun) / PI;
  let clip = globals.view_proj * vec4f(v.rel, 1.0);
  let plain = globals.view_proj_plain * vec4f(v.rel, 1.0);
  let motion = vec2f(0.5, -0.5) * plain.xy / plain.w + 0.5 - uv_before(v.rel, v.along);
  // It ends at the wing's rear edge, over the last pixel
  let ends = saturate((1.0 - v.uv.x) / max(fwidth(v.uv.x), 1e-6));
  return Film(vec4f(exposed(through_air(color / (back + HAZE), v.rel, vec2f(0.5, -0.5) * clip.xy / clip.w + 0.5) * (back + HAZE)), back + HAZE) * ends, motion);
}
