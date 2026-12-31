// The turning propeller as a shutter open for 1/500 s sees it: at each place of its disc, the share of that time in which a blade is there. The
// share follows from the blade's outline at that radius and the arc that it sweeps, so it is right at every speed; the arc's place is the
// frame's own, so that it stands, drifts or runs backward on the screen as a filmed one does.
@group(1) @binding(0) var<uniform> moving: Moving;

const PIECES = 128u;
struct Blur { @builtin(position) position: vec4f, @location(0) rel: vec3f, @location(1) angle: f32, @location(2) edges: vec2f, @location(3) pitch: f32 };

@vertex fn vs(@builtin(vertex_index) i: u32) -> Blur {
  let corner = array(vec2u(0, 0), vec2u(1, 0), vec2u(1, 1), vec2u(0, 0), vec2u(1, 1), vec2u(0, 1))[i % 6u];
  let ring = i / 6u / PIECES + corner.x;
  let angle = f32(i / 6u % PIECES + corner.y) / f32(PIECES) * 2.0 * PI;
  let b = moving.blade[ring];
  let radius = b[0].x;
  // About the axis: the bone of the motor's lean, and the place of the blade's middle
  let place = vec3f(0.5 * (b[0].w + b[1].x), radius * cos(angle), radius * sin(angle)) + vec3f(0.0, moving.blade[0][1].z, moving.blade[0][1].w);
  let rel = (moving.shapes[0].bones[14] * vec4f(place, 1.0)).xyz;
  return Blur(moving.clip * vec4f(rel, 1.0), rel, angle, b[0].yz, (b[1].x - b[0].w) / max((b[0].z - b[0].y) * radius, 1e-5));
}

@fragment fn fs(v: Blur) -> @location(0) vec4f {
  let swept = moving.spin.y;
  // The blade turns about forward, which is backward about x: from angle -spin.x to that, less what it sweeps
  let first = -moving.spin.x - max(swept, 0.0);
  let arc = max(abs(swept), 1e-3);
  var share = 0.0;
  for (var k = -8; k <= 8; k++) { // Both blades, whatever turns they are ahead
    let q = v.angle - first - f32(k) * PI;
    share += max(min(q - v.edges.x, arc) - max(q - v.edges.y, 0.0), 0.0);
  }
  share = min(share / arc, 1.0);
  if (share < 0.002) { discard; }
  let axis = normalize((moving.shapes[0].bones[14] * vec4f(1, 0, 0, 0)).xyz);
  let round = (moving.shapes[0].bones[14] * vec4f(0.0, -sin(v.angle), cos(v.angle), 0.0)).xyz;
  var n = normalize(axis - v.pitch * round);
  let view = normalize(-v.rel);
  if (dot(n, view) < 0.0) { n = -n; }
  let sun = sun_light(v.rel) * cloud_light(v.rel) * sun_visibility(v.rel, n, vec2u(v.position.xy));
  return vec4f(exposed(shade(surface(vec3f(0.022, 0.022, 0.024), n, 0.38), view, sun, 1.0)), 1.0) * share;
}
