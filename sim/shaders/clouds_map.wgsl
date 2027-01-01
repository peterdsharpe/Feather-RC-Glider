// Where the clouds stand: a map of how high they reach over the land, some rows a frame.
//
// A cumulus is a crowd of domes on one flat base. Over the valley it stands on a thermal of the air's, on some summits it hangs always; farther
// out, and where the air names no thermals, clouds stand on places of their own, one to a square of a grid that drifts with the wind, and each
// grows, stands and falls apart in 20 to 40 minutes.

struct Cumulus {
  at: vec2f,     // World axes [m]
  radius: f32,   // Full grown [m]
  life: f32,     // 0: born, 1: gone
  base: f32,     // [m, world z]
  growth: f32,   // How tall the day lets it stand
  seed: f32,
  spare: f32,
};
struct Named { count: vec4f, valley: vec4f, clouds: array<Cumulus, 160> }; // Of the thermals and summits; y: the grid's step [m]; z: a seed of the day; w: the day's growth; valley.x: half the side of the
// square about the origin in which the thermals' clouds are the only ones [m]
@group(1) @binding(1) var<uniform> named: Named;
@group(1) @binding(3) var map_out: texture_storage_2d<rgba16float, write>;
const TYPICAL = 400.0; // Radius [m]

fn random(x: i32, y: i32, z: i32) -> vec3f { // pcg3d (Jarzynski and Olano 2020)
  var v = vec3u(vec3i(x, y, z) + 100000) * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v >> vec3u(8u)) / 16777216.0;
}

// A dome is half an ellipsoid. What is kept is the square of its height, and how steeply that falls outward [km^2 and km]: both are smooth right
// through its rim, so that the map's texels do not show in the clouds
fn add(best: vec4f, p: vec2f, c: Cumulus) -> vec4f {
  let torn = max((c.life - 0.6) / 0.4, 0.0);
  let r = c.radius * sqrt(min(c.life / 0.3, 1.0) * sqrt(1.0 - max((c.life - 0.75) / 0.25, 0.0)));
  if (r < 70.0 || distance(p, c.at) > 2.6 * r) { return best; }
  var b = best;
  let crowd = 4 + i32(min(r / 90.0, 9.0));
  for (var k = 0; k < crowd; k++) {
    let chance = random(i32(c.seed), k, 5);
    let a = 2.0 * PI * chance.x;
    let out = 0.75 * sqrt(f32(k) / f32(crowd));
    let own = r * (0.62 - 0.3 * out + 0.18 * chance.y);
    let height = max(own * (0.7 + 0.7 * chance.z) * (0.55 + 0.85 * c.growth) * (1.0 - 0.45 * torn), 50.0) / 1000.0;
    let q = length(p - c.at - vec2f(cos(a), 0.8 * sin(a)) * r * out) / own;
    let square = height * height * (1.0 - q * q);
    if (square > b.x) { b = vec4f(square, 2000.0 * height * height * q / own, c.base, torn); }
  }
  return b;
}

@compute @workgroup_size(8, 8) fn map(@builtin(global_invocation_id) id: vec3u) {
  let pixel = id.xy + vec2u(0u, u32(cloudy.drift.w));
  let p = ((vec2f(pixel) + 0.5) / vec2f(textureDimensions(map_out)) - 0.5) * CLOUD_SIDE;
  var best = vec4f(-0.5, 1.0, globals.weather.y, 0.0);
  let count = i32(named.count.x);
  var summit = false;
  for (var i = 0; i < count; i++) {
    let c = named.clouds[i];
    best = add(best, p, c);
    summit = summit || (c.spare > 0.0 && distance(p, c.at) < 1100.0); // It has the sky about it to itself, as its base is lower
  }
  let step = named.count.y;
  if (step > 0.0 && !summit) {
    let cell = vec2i(floor((p - cloudy.drift.xy) / step));
    for (var i = 0; i < 25; i++) {
      let o = cell + vec2i(i % 5, i / 5) - 2;
      let own = random(o.x, o.y, i32(named.count.z));
      let turn = globals.clock.x / (1300.0 + 900.0 * own.x) + own.y;
      let place = random(o.x, o.y, i32(named.count.z) + 1 + i32(turn));
      let at = cloudy.drift.xy + (vec2f(o) + 0.15 + 0.7 * place.xy) * step;
      if (max(abs(at.x), abs(at.y)) < named.valley.x) { continue; }
      let radius = TYPICAL * (0.3 + 1.1 * place.z * place.z);
      best = add(best, p, Cumulus(at, radius, fract(turn), globals.weather.y, named.count.w, floor(place.x * 1e6), 0.0));
    }
  }
  textureStore(map_out, pixel, best);
}
