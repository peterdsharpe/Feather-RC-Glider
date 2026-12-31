// The valley's surface: its height at any detail, and what it is made of.

struct Tile { corner: vec2f, step: f32, reach: f32, over: f32 }; // South-west corner, world axes; its grid's step and to what distance its level goes; the eye's height over the ground [m]
struct Out { @builtin(position) position: vec4f, @location(0) rel: vec3f };

@group(1) @binding(0) var<storage, read> tiles: array<Tile>;
@group(1) @binding(1) var height_2: texture_2d<f32>;
@group(1) @binding(2) var height_3: texture_2d<f32>;
@group(1) @binding(3) var slope_0: texture_2d<f32>; // Of each square: how much the ground rises toward the east and the north
@group(1) @binding(4) var slope_1: texture_2d<f32>;
@group(1) @binding(5) var slope_2: texture_2d<f32>;
@group(1) @binding(6) var slope_3: texture_2d<f32>;
@group(1) @binding(7) var color_2: texture_2d<f32>;
@group(1) @binding(8) var color_3: texture_2d<f32>;
@group(1) @binding(9) var<storage, read> through_road: array<f32>; // The Klausen road's axis: its y at every fourth metre of x from -COVER_HALF on [m]
@group(2) @binding(0) var colors: texture_2d_array<f32>;
@group(2) @binding(1) var shapes: texture_2d_array<f32>;

fn height_mip(t: texture_2d<f32>, world: vec2f, half: f32, mip: i32) -> f32 {
  let n = vec2i(textureDimensions(t, mip));
  let p = (world + half) / (2.0 * half) * vec2f(n) - 0.5;
  let i = clamp(vec2i(floor(p)), vec2i(0), max(n - 2, vec2i(0)));
  let f = saturate(p - vec2f(i));
  let h = vec4f(textureLoad(t, i, mip).x, textureLoad(t, i + vec2i(1, 0), mip).x, textureLoad(t, i + vec2i(0, 1), mip).x, textureLoad(t, i + 1, mip).x);
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
// Of one square, `detail` being how often the finest step of half a metre is doubled
fn height_in(k: i32, world: vec2f, detail: f32) -> f32 {
  let own = select(log2(layer_half(k) / LAYER_HALF[0]), 2.0, k == 1); // Of its own cells
  var most = 6;
  let mip = clamp(detail - own, 0.0, f32(most));
  let a = i32(mip);
  let b = min(a + 1, most);
  let half = layer_half(k);
  switch k {
    case 0: { return mix(height_mip(ground_height, world, half, a), height_mip(ground_height, world, half, b), mip - f32(a)); }
    case 1: { return mix(height_mip(ground_height_wide, world, half, a), height_mip(ground_height_wide, world, half, b), mip - f32(a)); }
    case 2: { return mix(height_mip(height_2, world, half, a), height_mip(height_2, world, half, b), mip - f32(a)); }
    default: { return mix(height_mip(height_3, world, half, a), height_mip(height_3, world, half, b), mip - f32(a)); }
  }
}
// Which square a place is in, and how far it has gone over into the next
struct Within { k: i32, over: f32 };
fn within(world: vec2f) -> Within {
  let far = max(abs(world.x), abs(world.y));
  var k = 0;
  while (k < 3 && far >= layer_half(k)) { k++; }
  return Within(k, select(saturate((far / layer_half(k) - 1.0 + SEAM) / SEAM), 0.0, k == 3));
}
fn height_of(world: vec2f, detail: f32) -> f32 {
  let w = within(world);
  let h = height_in(w.k, world, detail);
  if (w.over == 0.0) { return h; }
  return mix(h, height_in(w.k + 1, world, detail), w.over);
}

fn slope_in(k: i32, world: vec2f, dx: vec2f, dy: vec2f) -> vec2f {
  let side = 2.0 * layer_half(k);
  let uv = world / side + 0.5;
  switch k {
    case 0: { return textureSampleGrad(slope_0, samp_repeat, uv, dx / side, dy / side).xy; }
    case 1: { return textureSampleGrad(slope_1, samp_repeat, uv, dx / side, dy / side).xy; }
    case 2: { return textureSampleGrad(slope_2, samp_repeat, uv, dx / side, dy / side).xy; }
    default: { return textureSampleGrad(slope_3, samp_repeat, uv, dx / side, dy / side).xy; }
  }
}
fn color_in(k: i32, world: vec2f, dx: vec2f, dy: vec2f) -> vec3f {
  let side = 2.0 * layer_half(k);
  let uv = world / side + 0.5;
  switch k {
    case 0: { return textureSampleGrad(ground_color, samp_repeat, uv, dx / side, dy / side).rgb; }
    case 1: { return textureSampleGrad(ground_color_wide, samp_repeat, uv, dx / side, dy / side).rgb; }
    case 2: { return textureSampleGrad(color_2, samp_repeat, uv, dx / side, dy / side).rgb; }
    default: { return textureSampleGrad(color_3, samp_repeat, uv, dx / side, dy / side).rgb; }
  }
}

fn stuff(k: i32, p: vec2f, dx: vec2f, dy: vec2f) -> Material { return material(colors, shapes, k, p, dx, dy); }

// Rock from three sides, its height and roughness, and its slope as a push to the normal
fn rock_side(k: i32, p: vec2f, dx: vec2f, dy: vec2f, once: bool) -> Material {
  if (once) { return material_once(colors, shapes, k, p / MAT_SIDE[k], dx / MAT_SIDE[k], dy / MAT_SIDE[k]); }
  return stuff(k, p, dx, dy);
}
struct Rock { color: vec3f, height: f32, push: vec3f, roughness: f32 };
fn rock_at(k: i32, scale: f32, p: vec3f, n: vec3f, dx: vec3f, dy: vec3f, once: bool) -> Rock {
  var w3 = pow(abs(n), vec3f(6.0));
  w3 = max(w3 - 0.6 * max(w3.x, max(w3.y, w3.z)), vec3f(0.0)); // Mostly one side alone, for speed
  let w = w3 / (w3.x + w3.y + w3.z);
  var r = Rock(vec3f(0.0), 0.0, vec3f(0.0), 0.0);
  if (w.x > 0.0) {
    let m = rock_side(k, p.yz * scale, dx.yz * scale, dy.yz * scale, once);
    r = Rock(r.color + w.x * m.color, r.height + w.x * m.height, r.push + w.x * vec3f(0.0, m.slope), r.roughness + w.x * m.roughness);
  }
  if (w.y > 0.0) {
    let m = rock_side(k, p.xz * scale, dx.xz * scale, dy.xz * scale, once);
    r = Rock(r.color + w.y * m.color, r.height + w.y * m.height, r.push + w.y * vec3f(m.slope.x, 0.0, m.slope.y), r.roughness + w.y * m.roughness);
  }
  if (w.z > 0.0) {
    let m = rock_side(k, p.xy * scale, dx.xy * scale, dy.xy * scale, once);
    r = Rock(r.color + w.z * m.color, r.height + w.z * m.height, r.push + w.z * vec3f(m.slope, 0.0), r.roughness + w.z * m.roughness);
  }
  return r;
}

// Of the beds of a wall: how pale at a height (in beds), -1 to 1, and how its face leans; nothing of what is finer than a pixel
fn bed(z: f32, pixel: f32) -> vec2f {
  let i = floor(z);
  let f = z - i;
  let a = hash2(vec2f(i, 3.7));
  let b = hash2(vec2f(i + 1.0, 3.7));
  let step_ = smoothstep(0.72, 0.95, f);
  let ledge = (step_ * (1.0 - step_)) * 4.0 * (b - a); // Where one gives way to the next
  return vec2f(mix(a, b, step_) * 2.0 - 1.0, ledge) * (1.0 - smoothstep(0.2, 0.7, pixel));
}

// Clefts that split a wall from top to bottom, `size` metres apart and five times as long: how deep in one a place is, 0 to 1, and how its sides push the
// normal; nothing of what is finer than a pixel
fn cleft(world: vec3f, size: f32, pixel: f32) -> vec4f {
  let p = vec3f(world.xy + 0.12 * size * sin(world.z / size * vec2f(1.3, 1.9)), world.z * 0.2) / size;
  let i = floor(p.z);
  let f = p.z - i;
  let s = f * f * (3.0 - 2.0 * f);
  let n = mix(swell(p.xy + 17.3 * i, 3u), swell(p.xy + 17.3 * (i + 1.0), 3u), s);
  let shown = 1.0 - smoothstep(0.1, 0.3, pixel / size);
  let in_ = (1.0 - smoothstep(0.0, 0.22, abs(n.x))) * shown;
  // Between two clefts stands a rib, round from side to side
  return vec4f(in_, sign(n.x) * n.yz * -0.35 * shown * (1.0 + in_), 0.0);
}

fn material_of(cover: u32) -> i32 {
  return array(MAT_GRASS, MAT_GRASS, MAT_SOIL, MAT_GRAVEL, MAT_ROCK, MAT_SCREE, MAT_ASPHALT, MAT_FOREST, MAT_SNOW, MAT_GRAVEL, MAT_GRAVEL)[min(cover, 10u)];
}

// What a meadow shows from 5 to 900 m: clumps with a lit side and a dark one, mown lines, damp hollows, and on slopes the steps that cattle tread along them
// The map's cells are a metre wide: what lies there frays over their edges, tuft by tuft [m]
// and by broader waves, as from farther off the tufts are gone
fn frays(world: vec2f, clumps: Material) -> vec2f {
  let p = world.yx * vec2f(1.7, 2.1);
  let broad = sin(p + 2.0 * sin(p.yx * 0.43 + 0.9) + sin(p * 2.7 + 1.3 * p.yx));
  return clamp(1.6 * clumps.slope, vec2f(-0.8), vec2f(0.8)) + 0.6 * broad;
}
struct Meadow { tint: vec3f, push: vec2f, open_: f32 };
fn meadow_look(world: vec3f, normal: vec3f, hollow: f32, pixel: f32, distance: f32, clumps: Material) -> Meadow {
  var m = Meadow(vec3f(1.0), vec2f(0.0), 1.0);
  if (distance < 400.0) { m.tint = mix(meadow_tint(world.xy), vec3f(1.0), smoothstep(150.0, 400.0, distance)); }
  // Near by the blades are drawn, each for itself
  let shown = smoothstep(4.0, 25.0, distance);
  m.tint *= mix(vec3f(1.0), clumps.color, 0.65 * shown);
  m.push = 0.8 * clumps.slope * shown;
  // Damp ground is dark and lush
  m.tint *= mix(vec3f(1.0), vec3f(0.68, 0.82, 0.68), saturate(9.0 * hollow - 0.15));
  if (normal.z > 0.985 && pixel < 1.8) { // Each swath of the mower lies the other way
    let field = smoothstep(0.45, 0.62, smooth_noise(world.xy / 83.0 + 5.0)) * smoothstep(0.985, 0.995, normal.z) * (1.0 - smoothstep(0.6, 1.8, pixel));
    let across = (0.906 * world.y - 0.423 * world.x + 0.4 * clumps.height) / 2.6;
    m.tint *= 1.0 + 0.085 * field * (smoothstep(-0.25, 0.25, sin(PI * across)) * 2.0 - 1.0);
  } else if (normal.z < 0.93 && pixel < 0.8) {
    let trodden = smoothstep(0.93, 0.88, normal.z) * (1.0 - smoothstep(0.25, 0.8, pixel));
    let step_ = fract(world.z / 0.62 + 1.6 * smooth_noise(world.xy / 5.0) + 0.6 * clumps.height);
    let edge = smoothstep(0.62, 0.8, step_) * smoothstep(1.0, 0.9, step_) * trodden;
    m.tint = mix(m.tint, m.tint * vec3f(1.25, 0.88, 0.8), 0.7 * edge);
    m.open_ *= 1.0 - 0.3 * edge;
  }
  return m;
}

// How far a place is from the asphalt's edge and from the stream's [m], where the map has them; else far
fn edges_at(world: vec2f, distance: f32) -> vec2f {
  if (distance >= 1500.0 || max(abs(world.x), abs(world.y)) >= COVER_HALF - 2.0) { return vec2f(1e3); }
  return (textureSampleLevel(ground_cover, samp, world / (2.0 * COVER_HALF) + 0.5, 0.0).yz * 255.0 - 128.0) * 0.1;
}

// At a wall's foot the map's cells and the picture's do not
// meet: there it goes over into the wall's own mean, so that no white scraps lie along it
fn subdued(color: vec3f, k: i32, world: vec2f) -> vec3f {
  let pale = smoothstep(0.10, 0.20, luminance(color));
  if (k > 1 || pale == 0.0) { return color; }
  let foot = smoothstep(0.45, 1.1, length(slope_in(k, world, vec2f(8.0, 0.0), vec2f(0.0, 8.0))));
  let calm = textureSampleLevel(ground_color_wide, samp, world / (2.0 * LAYER_HALF[1]) + 0.5, 3.6).rgb;
  return mix(color, 0.7 * calm, 0.8 * foot * pale);
}

fn ground_surface(rel: vec3f) -> Surface {
  let world = rel + globals.eye.xyz;
  let dx = dpdx(rel);
  let dy = dpdy(rel);
  let distance = length(rel);
  let w = within(world.xy);
  let pixel_ = max(length(dx.xy), length(dy.xy));
  let edges = edges_at(world.xy, distance);
  var way = Road(0.0, vec2f(0.0, 1.0), edges.x, 0.0);
  if (edges.x < VERGE + pixel_) { way = road_at(world.xy, edges.x); }
  // The picture and the map are too coarse for the through road's edge: what lies beside it is what lies as far beyond its verge
  var place = world.xy;
  if (way.own > 0.0 && way.edge > -0.4) { place += way.left * sign(way.off) * 2.0 * saturate((VERGE - way.edge) / VERGE) * VERGE * way.own; }
  var slope = slope_in(w.k, world.xy, dx.xy, dy.xy);
  var color = color_in(w.k, place, dx.xy, dy.xy);
  if (w.over > 0.0) {
    slope = mix(slope, slope_in(w.k + 1, world.xy, dx.xy, dy.xy), w.over);
    color = mix(color, color_in(w.k + 1, place, dx.xy, dy.xy), w.over);
  }
  color = subdued(color, w.k, world.xy);
  var normal = normalize(vec3f(-slope, 1.0));
  var roughness = 0.95;
  var occlusion = 1.0;
  var hollow = vec2f(0.0); // Over 7 m and over 25 m: over 0 in gullies, under it on crests
  if (w.k <= 1) {
    let open_ = textureSampleLevel(ground_open, samp, world.xy / (2.0 * SHADE_HALF.x) + 0.5, 0.0).xyz;
    occlusion = open_.x;
    hollow = 2.0 * open_.yz - 1.0;
  }

  if (edges.x < -0.3 - pixel_) { // Asphalt and nothing else
    var s = surface(color, normal, 0.95);
    s.occlusion = occlusion;
    s.kind = KIND_LEAF;
    let close = 1.0 - smoothstep(40.0, 150.0, distance);
    road(&s, world.xy, way.edge, pixel_, close, dx.xy, dy.xy);
    if (way.own > 0.0) { wear(&s, world.xy, way, dx.xy, dy.xy); }
    return s;
  }

  // Bare rock where it is too steep for soil
  var steep = 0.0;
  if (normal.z < 0.72) { steep = smoothstep(0.66, 0.55, normal.z + 0.12 * (smooth_noise(world.xy / 9.0) - 0.5)); }
  let near = 1.0 - smoothstep(40.0, 150.0, distance);
  if (steep > 0.0 && distance < 9000.0) {
    let big = rock_at(MAT_CLIFF, 0.2, world, normal, dx, dy, true);      // 100 m a tile: walls and ledges
    var some = rock_at(MAT_CLIFF, 1.0, world + 31.0, normal, dx, dy, distance > 400.0); // 20 m
    var tint = big.color * some.color;
    var push = 1.1 * big.push + 0.8 * some.push;
    if (near > 0.0) {
      let fine = rock_at(MAT_ROCK, 0.7, world, normal, dx, dy, false);
      tint *= mix(vec3f(1.0), fine.color, near);
      push += 0.8 * near * fine.push;
    }
    let away = 1.0 - smoothstep(4000.0, 9000.0, distance);
    // A picture and heights from above smear a wall downward: it takes its color from the mean of some 12 m, and its lines from the clefts that split
    // it from top to bottom, and more faintly from the limestone's beds, which lie nearly flat, a few metres thick, the hard ones pale and standing out
    if (w.k <= 1) {
      let calm = textureSampleLevel(ground_color_wide, samp, world.xy / (2.0 * LAYER_HALF[1]) + 0.5, 3.6).rgb;
      color = mix(color, calm, 0.75 * steep);
      color = mix(color, luminance(color) * vec3f(1.02, 1.0, 0.92), 0.7 * steep); // Moss and grass hang on its ledges only
      color *= 1.0 - 0.3 * steep;
    }
    let tilt = world.z + 0.05 * world.x + 0.03 * world.y + 7.0 * smooth_noise(world.xy / 70.0) + 1.5 * smooth_noise(world.xy / 9.0);
    let pixel = max(length(dx), length(dy));
    let beds = bed(tilt / 11.0, pixel / 11.0) * 0.55 + bed(tilt / 3.7 + 40.0, pixel / 3.7) * 0.45;
    tint *= 1.0 + 0.16 * beds.x;
    push.z += 0.3 * beds.y;
    var wide_cleft = vec4f(0.0);
    var fine_cleft = vec4f(0.0);
    if (pixel < 5.1) { wide_cleft = cleft(world, 17.0, pixel); }
    if (pixel < 1.6) { fine_cleft = cleft(world + 300.0, 5.3, pixel); }
    push += 0.9 * wide_cleft.yzw + 0.6 * fine_cleft.yzw;
    let deep = 1.0 - (1.0 - 0.62 * wide_cleft.x) * (1.0 - 0.45 * fine_cleft.x);
    let gully = saturate(2.2 * hollow.x + 1.2 * hollow.y);
    tint *= (1.0 - 0.75 * deep) * (1.0 - 0.55 * gully) * (1.0 + 0.5 * saturate(-2.0 * hollow.x)); // Wet, mossy and never lit within; crests weather pale
    occlusion *= mix(1.0, (1.0 - 0.6 * deep) * (1.0 - 0.45 * gully), steep * away);
    color *= mix(vec3f(1.0), clamp(tint, vec3f(0.12), vec3f(2.2)), steep * away);
    normal = normalize(normal - push * steep * away);
    roughness = mix(roughness, 0.85, steep);
  }
  var meadow = false;
  var clumps = Material(vec3f(1.0), 0.5, vec2f(0.0), 0.95);
  var frayed = vec2f(0.0);
  if (max(abs(world.x), abs(world.y)) < COVER_HALF - 6.0 && steep < 1.0) {
    if (distance < 900.0) { // Another piece of the picture from patch to patch, without a blend, as `material` has it: among tufts no seam shows
      let side = MAT_SIDE[MAT_CLUMPS];
      let shift = sin(vec2f(3.0, 7.0) * floor(smooth_noise(world.xy / 34.0 + 17.0) * 8.0));
      clumps = material_once(colors, shapes, MAT_CLUMPS, world.xy / side + shift, dx.xy / side, dy.xy / side);
    }
    frayed = frays(world.xy, clumps);
    meadow = ground_cover_at(place + frayed) <= COVER_LONG;
  }
  let far = 1.0 - smoothstep(600.0, 900.0, distance);
  if (meadow && distance < 900.0) {
    let m = meadow_look(world, normal, hollow.y, max(length(dx.xy), length(dy.xy)), distance, clumps);
    color *= mix(vec3f(1.0), m.tint, far);
    normal = normalize(normal - vec3f(m.push * far, 0.0));
    occlusion *= mix(1.0, m.open_, far);
  } else if (distance < 900.0 && steep < 1.0) {
    // The picture's pixel is a quarter of a metre at best, and mostly one: molehills and cattle's paths finer than that, from the grass close by seen at some times its size
    let a = textureSampleGrad(colors, samp_repeat, world.xy / 6.3, MAT_GRASS, dx.xy / 6.3, dy.xy / 6.3).g;
    color *= mix(1.0, clamp(0.35 + 0.65 * 5.0 * a, 0.5, 1.6), (1.0 - steep) * far);
  }
  let close = select(near, 1.0 - smoothstep(12.0, 28.0, distance), meadow); // The clumps are a meadow's from there on
  if (close > 0.0 && steep < 1.0) {
    let m = layers_at(place + frayed, world.xy, dx.xy, dy.xy);
    let t = close * (1.0 - steep);
    // Between the blades that are drawn close by one looks down on straw and soil in their shade; farther off the picture's color is the whole meadow's
    let leaf = saturate((0.92 - color.r / color.g) / 0.15) * saturate((0.7 - color.b / color.g) / 0.2);
    let under = leaf * (1.0 - smoothstep(12.0, 70.0, distance)) * (1.0 - steep);
    color = mix(color, luminance(color) * vec3f(0.58, 0.68, 0.28), 0.65 * under);
    color *= mix(vec3f(1.0), m.color, t);
    normal = normalize(vec3f(normal.xy - m.slope * t * normal.z, normal.z));
    roughness = mix(roughness, m.roughness, t);
    occlusion *= mix(1.0, 0.55 + 0.45 * smoothstep(0.0, 0.5, m.height), t);
  }
  if (meadow) { normal = no_mirror(normal, normalize(-rel)); }
  // Rock, rubble and soil are as matt as grass: as rough mirrors they were white against the sun
  var s = surface(color, normal, max(roughness, 0.9));
  s.occlusion = occlusion;
  s.kind = KIND_LEAF;
  if (edges.x < 1.0 + pixel_) {
    road(&s, world.xy, way.edge, pixel_, near, dx.xy, dy.xy);
    if (way.own > 0.0) { wear(&s, world.xy, way, dx.xy, dy.xy); }
  }
  if (edges.y < 2.0 + pixel_) { stream(&s, world.xy, edges.y, pixel_, near); }
  return s;
}

// Asphalt that has seen forty winters: grey, darker in the wheels' tracks' middle where oil drips, sand along its frayed edge
fn road(s: ptr<function, Surface>, world: vec2f, edge: f32, pixel: f32, near: f32, dx: vec2f, dy: vec2f) {
  let frayed = edge + 0.12 * (smooth_noise(world * 3.0) - 0.5) + 0.05;
  let on = 1.0 - smoothstep(-0.03 - 0.5 * pixel, 0.03 + 0.5 * pixel, frayed);
  if (on <= 0.0) { return; }
  var m = Material(vec3f(1.0), 0.5, vec2f(0.0), 0.9);
  if (near > 0.0) { m = stuff(MAT_ASPHALT, world, dx, dy); }
  let worn = 0.92 + 0.16 * smooth_noise(world * 0.35);
  let sand = smoothstep(-0.7, 0.0, frayed) * smooth_noise(world * 5.0 + 9.0);
  let color = mix(vec3f(0.120, 0.120, 0.111) * worn * mix(vec3f(1.0), m.color * m.color, near), vec3f(0.24, 0.22, 0.19), 0.5 * sand);
  (*s).albedo = mix((*s).albedo, color, on);
  (*s).normal = normalize(mix((*s).normal, normalize((*s).normal - vec3f(m.slope * 0.6 * near, 0.0)), on));
  (*s).roughness = mix((*s).roughness, 0.75, on); // Some of the sheen that asphalt has against the sun
}

// The Klausen road, 5.6 m wide: how far left of its axis a place is [m], which way that is, the distance to the asphalt's edge (`edge`, by the map, where the
// map knows no better), and how surely the edge is this road's own: not where another joins it
struct Road { off: f32, left: vec2f, edge: f32, own: f32 };
const ROAD_HALF = 2.8;
const VERGE = 1.5;
const LINE = vec2f(0.15, 0.06); // Of the white line along its edge, its middle from the edge, and half its width [m] (judged by a photograph)
fn axis(x: f32) -> vec2f { // The axis's y, and its slope: a cubic through the table's values
  let at = clamp((x + COVER_HALF) / 4.0, 1.0, f32(arrayLength(&through_road)) - 2.001);
  let i = u32(at);
  let t = at - f32(i);
  let a = through_road[i - 1u];
  let b = through_road[i];
  let c = through_road[i + 1u];
  let d = through_road[i + 2u];
  let q = vec3f(c - a, 2.0 * a - 5.0 * b + 4.0 * c - d, 3.0 * (b - c) + d - a);
  return vec2f(b + 0.5 * t * (q.x + t * (q.y + t * q.z)), (0.5 * q.x + t * (q.y + 1.5 * t * q.z)) / 4.0);
}
fn road_at(world: vec2f, edge: f32) -> Road {
  let first = axis(world.x);
  let long = sqrt(1.0 + first.y * first.y);
  let off = (world.y - first.x) / long;
  if (abs(off) > ROAD_HALF + 2.0 * VERGE) { return Road(0.0, vec2f(0.0, 1.0), edge, 0.0); }
  let foot = world.x + off * first.y / long; // Square to the axis from there
  let a = axis(foot);
  let left = vec2f(-a.y, 1.0) / sqrt(1.0 + a.y * a.y);
  let o = dot(world - vec2f(foot, a.x), left);
  let mine = abs(o) - ROAD_HALF;
  let own = 1.0 - smoothstep(0.3, 0.6, mine - edge);
  return Road(o, left, mix(edge, mine, own), own);
}
// How much of a pixel of this width [m] a line covers whose middle is so far off
fn line_share(off: f32, half: f32, pixel: f32) -> f32 { return saturate((min(off + 0.5 * pixel, half) - max(off - 0.5 * pixel, -half)) / pixel); }

// What only the through road has: white lines along its edges, wheels' tracks worn pale, patches of younger asphalt, and cracks that were filled with tar
fn wear(s: ptr<function, Surface>, world: vec2f, r: Road, dx: vec2f, dy: vec2f) {
  let across = max(abs(dot(r.left, dx)) + abs(dot(r.left, dy)), 1e-4); // A pixel's width square to the road
  let on = saturate(0.5 - (r.edge + 0.03) / across) * r.own;
  if (on <= 0.0) { return; }
  let noise = smooth_noise(world * 0.5 + 3.0);
  let along = world.x + 0.25 * r.off;
  let lane = abs(abs(r.off) - 1.4); // From the middle of a lane, whose wheels run 0.75 m to each side
  var tone = 0.72 + 0.20 * noise + 0.12 * (1.0 - smoothstep(0.12, 0.45, abs(lane - 0.75))) * (0.5 + noise);
  let patch_ = vec2f(floor(along / 6.5 + 0.3 * step(0.0, r.off)), step(0.0, r.off));
  if (hash2(patch_ + 11.3) < 0.25) { tone *= 0.72 + 0.14 * hash2(patch_ + 4.1); }
  // Where a pipe was laid, along a lane for some tens of metres
  let trench = vec2f(floor(along / 47.0), 3.0 + step(0.0, r.off));
  if (hash2(trench) < 0.45 && abs(abs(r.off) - 1.0 + 0.1 * (noise - 0.5)) < 0.38) { tone *= 1.18; }
  var color = (*s).albedo * tone * vec3f(0.97, 1.0, 1.04);
  // Along the joint of the two lanes, and here and there across one
  var crack = 0.0;
  if (abs(r.off) < 0.2) {
    let off = r.off + 0.22 * (smooth_noise(world * 1.1) - 0.5) + 0.05 * (smooth_noise(world * 6.0) - 0.5);
    crack = line_share(off, 0.011, across) * smoothstep(0.45, 0.6, smooth_noise(world * 0.11 + 7.0));
  }
  let cell = floor(along / 11.0);
  let cut = along - 11.0 * (cell + 0.2 + 0.6 * hash2(vec2f(cell, 2.9)));
  let length_ = max(abs(dx.x + 0.25 * dot(r.left, dx)) + abs(dy.x + 0.25 * dot(r.left, dy)), 1e-4);
  if (abs(cut) < 0.3 + length_ && hash2(vec2f(cell, 8.7)) < 0.6) {
    crack = max(crack, line_share(cut + 0.35 * (smooth_noise(world * 1.4 + 5.0) - 0.5) + 0.06 * (smooth_noise(world * 7.0) - 0.5), 0.011, length_));
  }
  color *= 1.0 - 0.6 * crack;
  // Paint that forty winters' ploughs have scraped
  var paint = line_share(abs(r.off) - ROAD_HALF + LINE.x, LINE.y, across);
  if (paint > 0.0) {
    let scraped = smooth_noise(world * 7.0);
    paint *= 1.0 - 0.6 * smoothstep(0.72, 0.95, 0.65 * scraped + 0.5 * noise) - 0.15 * scraped;
  }
  color = mix(color, vec3f(0.62, 0.61, 0.57), paint);
  (*s).albedo = mix((*s).albedo, color, on);
  (*s).roughness = mix((*s).roughness, 0.6, paint * on);
}

// Height of the water's ripples as they pass a place
fn ripples(p: vec2f) -> f32 { return 0.6 * smooth_noise(p * 1.3) + 0.3 * smooth_noise(p * 3.1 + 7.0) + 0.14 * smooth_noise(p * 7.7 + 3.0); }

// How surely water can lie on a surface: not up a wall that the brook runs along, which would shine white against the sun
fn in_bed(normal: vec3f) -> f32 { return 1.0 - smoothstep(0.6, 0.9, length(normal.xy) / max(normal.z, 0.05)); }

// The Fatschbach and its brooks: clear, quick, knee-deep water over limestone, white where it falls; wet stones beside it
fn stream(s: ptr<function, Surface>, world: vec2f, edge: f32, pixel: f32, near: f32) {
  let bed_ = in_bed((*s).normal);
  let wet = bed_ * (1.0 - smoothstep(0.0, 1.4, edge + 0.6 * (smooth_noise(world * 2.0) - 0.5)));
  (*s).albedo *= 1.0 - 0.45 * wet;
  (*s).roughness = mix((*s).roughness, 0.45, wet);
  let on = bed_ * (1.0 - smoothstep(-0.1 - 0.5 * pixel, 0.1 + 0.5 * pixel, edge + 0.5 * (smooth_noise(world * 1.1) - 0.5)));
  if (on <= 0.0) { return; }
  let uv = world / (2.0 * LAYER_HALF[1]) + 0.5;
  let fall = textureSampleLevel(slope_1, samp, uv, 3.0).xy;
  let own = (*s).normal.xy / max((*s).normal.z, 0.05);
  let steep = min(length(fall), length(own)); // The mean over some metres has the bank in it, or a wall that the brook runs along
  let way = -fall / max(steep, 1e-3);
  let speed = 0.8 + 6.0 * min(steep, 0.4);
  // Two trains of ripples carried downstream, each fading in as the other starts anew
  let phase = fract(globals.clock.x * 0.4 + 0.5 * smooth_noise(world * 0.2) + vec2f(0.0, 0.5));
  let share = abs(1.0 - 2.0 * phase.x);
  let a = world - way * speed * phase.x * 2.5;
  let b = world - way * speed * phase.y * 2.5 + 21.0;
  let e = max(0.06, pixel);
  let h = mix(ripples(a), ripples(b), share);
  let hx = mix(ripples(a + vec2f(e, 0.0)), ripples(b + vec2f(e, 0.0)), share);
  let hy = mix(ripples(a + vec2f(0.0, e)), ripples(b + vec2f(0.0, e)), share);
  let calm = 1.0 / (1.0 + pixel * 2.0);
  let push = vec2f(hx - h, hy - h) / e * (0.10 + 0.8 * min(steep, 0.3)) * calm;
  // Froth in threads, where ripples stand high and the bed falls
  let thread = mix(smooth_noise(a * vec2f(9.0, 9.0) + h * 4.0), smooth_noise(b * vec2f(9.0, 9.0) + h * 4.0), share);
  let foam = smoothstep(0.62, 0.95, h + 1.5 * min(steep, 0.3) - 0.12 + 0.35 * (thread - 0.5)) * mix(0.25, 0.75, mix(smooth_noise(a * 31.0), smooth_noise(b * 31.0), share));
  let deep = smoothstep(0.0, 1.5, -edge);
  let bed = mix(vec3f(0.10, 0.10, 0.08), vec3f(0.035, 0.055, 0.05), deep);
  (*s).albedo = mix((*s).albedo, mix(bed, vec3f(0.75), foam), on);
  (*s).normal = normalize(mix((*s).normal, normalize(vec3f(-push - fall * steep / max(length(fall), 1e-3), 1.0)), on));
  (*s).roughness = mix((*s).roughness, mix(0.06, 0.7, foam) + 0.1 * min(pixel, 2.0), on);
  (*s).occlusion = mix((*s).occlusion, 1.0, 0.5 * on);
}

// The one or two materials that lie at a place, by the map of what covers it, each where it stands higher
fn layers_at(frayed: vec2f, world: vec2f, dx: vec2f, dy: vec2f) -> Material {
  let n = vec2f(textureDimensions(ground_cover));
  let p = (frayed / (2.0 * COVER_HALF) + 0.5) * n - 0.5;
  let i = vec2i(floor(p));
  let f = p - floor(p);
  let last = vec2i(n) - 1;
  var kinds: array<i32, 4>;
  let shares = array((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  var a = 0;
  for (var k = 0; k < 4; k++) {
    let c = textureLoad(ground_cover, clamp(i + vec2i(k & 1, k >> 1u), vec2i(0), last), 0).x;
    kinds[k] = material_of(u32(c * 255.0 + 0.5));
    if (shares[k] > shares[a]) { a = k; }
  }
  var share = 0.0;
  var other = -1;
  for (var k = 0; k < 4; k++) {
    if (kinds[k] == kinds[a]) { share += shares[k]; } else if (other < 0 || shares[k] > shares[other]) { other = k; }
  }
  let first = stuff(kinds[a], world, dx, dy);
  if (other < 0 || share > 0.8) { return first; }
  let second = stuff(kinds[other], world, dx, dy);
  return material_mix(second, first, smoothstep(-0.2, 0.2, (first.height - second.height) * 0.4 + share * 2.0 - 1.0));
}
