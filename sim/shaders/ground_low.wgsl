// The ground for a small GPU: what ground.wgsl makes of it, with a texture or two for each of its terms. Where two things meet, pixels go to one or
// the other by the noise, which shaders/temporal.wgsl smooths, so that each reads one alone.

// Of a material, its color over its own mean, and its slope
fn plain_color(k: i32, p: vec2f, dx: vec2f, dy: vec2f, side: f32) -> vec3f { return 5.0 * textureSampleGrad(colors, samp_repeat, p / side, k, dx / side, dy / side).rgb; }
fn plain_slope(k: i32, p: vec2f, dx: vec2f, dy: vec2f, side: f32) -> vec2f {
  let n = textureSampleGrad(shapes, samp_repeat, p / side, k, dx / side, dy / side).xy * 2.0 - 1.0;
  return vec2f(-n.x, n.y);
}

fn ground_low(rel: vec3f, pixel: vec2u) -> Surface {
  let world = rel + globals.eye.xyz;
  let dx = dpdx(rel);
  let dy = dpdy(rel);
  let distance = length(rel);
  let size = max(length(dx), length(dy));
  let noise = noise_at(pixel);
  let w = within(world.xy);
  let k = w.k + select(0, 1, noise.x < w.over);
  var color = subdued(color_in(k, world.xy, dx.xy, dy.xy), k, world.xy);
  var normal = normalize(vec3f(-slope_in(k, world.xy, dx.xy, dy.xy), 1.0));
  var roughness = 0.95;
  var occlusion = 1.0;
  var hollow = vec2f(0.0);
  if (k <= 1) {
    let open_ = textureSampleLevel(ground_open, samp, world.xy / (2.0 * SHADE_HALF.x) + 0.5, 0.0).xyz;
    occlusion = open_.x;
    hollow = 2.0 * open_.yz - 1.0;
  }

  let steep = smoothstep(0.66, 0.55, normal.z + 0.06 * (noise.y - 0.5));
  if (steep > 0.0 && distance < 9000.0) { // Bare rock, seen from the side it faces most
    let away = steep * (1.0 - smoothstep(4000.0, 9000.0, distance));
    let west = abs(normal.x) > abs(normal.y);
    let p = select(world.xz, world.yz, west);
    let px = select(dx.xz, dx.yz, west);
    let py = select(dy.xz, dy.yz, west);
    if (k <= 1) {
      let calm = textureSampleLevel(ground_color_wide, samp, world.xy / (2.0 * LAYER_HALF[1]) + 0.5, 3.6).rgb;
      color = mix(color, calm, 0.75 * steep);
      color = mix(color, luminance(color) * vec3f(1.02, 1.0, 0.92), 0.7 * steep) * (1.0 - 0.3 * steep);
    }
    var tint = plain_color(MAT_CLIFF, p, px, py, 100.0) * plain_color(MAT_CLIFF, p + 31.0, px, py, 20.0);
    let slope = plain_slope(MAT_CLIFF, p, px, py, 100.0) + plain_slope(MAT_CLIFF, p + 31.0, px, py, 20.0);
    let beds = bed((world.z + 0.05 * world.x + 0.03 * world.y + 7.0 * smooth_noise(world.xy / 70.0)) / 7.0, size / 7.0);
    tint *= 1.0 + 0.16 * beds.x;
    // Clefts from top to bottom, and gullies
    let split = smooth_noise(vec2f(p.x, 0.2 * p.y) / 13.0) - 0.5;
    let deep = (1.0 - smoothstep(0.0, 0.12, abs(split))) * (1.0 - smoothstep(2.0, 7.0, size));
    tint *= (1.0 - 0.45 * deep) * (1.0 - 0.55 * saturate(2.2 * hollow.x + 1.2 * hollow.y)) * (1.0 + 0.5 * saturate(-2.0 * hollow.x));
    color *= mix(vec3f(1.0), clamp(tint, vec3f(0.12), vec3f(2.2)), away);
    normal = normalize(normal - away * vec3f(select(vec2f(slope.x, 0.0), vec2f(0.0, slope.x), west), slope.y + 0.3 * beds.y));
    roughness = 0.85;
  } else if (max(abs(world.x), abs(world.y)) < COVER_HALF - 6.0) {
    // The map's cells melt into one another
    let cover = ground_cover_at(world.xy + 1.1 * (noise.zw - 0.5) * (1.0 - smoothstep(40.0, 150.0, distance)));
    let meadow = cover <= COVER_LONG;
    // On a meadow blades near by, and from some way off the clumps as one looks down on them; elsewhere what lies there
    let leaves = 1.0 - smoothstep(3.0, 9.0, distance);
    let near = select(1.0 - smoothstep(40.0, 150.0, distance), 1.0, meadow) * (1.0 - smoothstep(600.0, 900.0, distance));
    if (near > 0.0) {
      let m = select(material_of(cover), MAT_CLUMPS, meadow && noise.w > leaves);
      if (meadow) {
        if (distance < 400.0) { color *= mix(meadow_tint(world.xy), vec3f(1.0), smoothstep(150.0, 400.0, distance)); }
        color *= mix(vec3f(1.0), vec3f(0.68, 0.82, 0.68), saturate(9.0 * hollow.y - 0.15));
        color = mix(color, luminance(color) * vec3f(0.58, 0.68, 0.28), 0.65 * (1.0 - smoothstep(12.0, 70.0, distance)));
      }
      color *= mix(vec3f(1.0), plain_color(m, world.xy, dx.xy, dy.xy, MAT_SIDE[m]), near * select(1.0, 0.65, meadow));
      normal = normalize(vec3f(normal.xy - plain_slope(m, world.xy, dx.xy, dy.xy, MAT_SIDE[m]) * near, normal.z));
    }
    if (meadow) { normal = no_mirror(normal, normalize(-rel)); }
    let edges = (textureSampleLevel(ground_cover, samp, world.xy / (2.0 * COVER_HALF) + 0.5, 0.0).yz * 255.0 - 128.0) * 0.1;
    if (edges.x < 0.5 * size && distance < 1500.0) {
      let r = road_at(world.xy, edges.x);
      let on = 1.0 - smoothstep(-0.03 - 0.5 * size, 0.03 + 0.5 * size, r.edge);
      let across = max(abs(dot(r.left, dx.xy)) + abs(dot(r.left, dy.xy)), 1e-4);
      let paint = r.own * line_share(abs(r.off) - ROAD_HALF + LINE.x, LINE.y, across);
      color = mix(color, mix(vec3f(0.120, 0.120, 0.111) * (1.0 + 0.25 * r.own), vec3f(0.55), paint), on);
      normal = normalize(mix(normal, vec3f(0.0, 0.0, 1.0), 0.5 * on));
      roughness = mix(roughness, 0.75, on);
    }
    if (edges.y < 1.0 + 0.5 * size && distance < 1500.0) {
      let fall = textureSampleLevel(slope_1, samp, world.xy / (2.0 * LAYER_HALF[1]) + 0.5, 3.0).xy;
      let bed = in_bed(normal);
      let wet = bed * (1.0 - smoothstep(0.0, 1.0, edges.y));
      let on = bed * (1.0 - smoothstep(-0.1 - 0.5 * size, 0.1 + 0.5 * size, edges.y));
      // Not that of a bank, nor by a wall, where the mean over some metres has the wall in it
      let steep_ = min(length(fall), length(normal.xy) / max(normal.z, 0.05)) * smoothstep(0.7, 0.35, length(fall));
      let run = world.xy + fract(globals.clock.x * 0.1) * 16.0 * fall / max(length(fall), 0.05); // By whole squares of the picture, more or less
      let ripples = plain_slope(MAT_SNOW, run, dx.xy, dy.xy, 1.6);
      color = mix(color * (1.0 - 0.45 * wet), mix(vec3f(0.05, 0.065, 0.055), vec3f(0.6), smoothstep(0.1, 0.5, steep_ + 0.6 * abs(ripples.x))), on);
      normal = normalize(mix(normal, normalize(vec3f(-fall * steep_ / max(length(fall), 1e-3) - 0.25 * ripples, 1.0)), on));
      roughness = mix(mix(roughness, 0.6, wet), 0.1, on);
    }
  }
  var s = surface(color, normal, roughness);
  s.occlusion = occlusion;
  s.kind = KIND_LEAF; // Matt, as in ground.wgsl
  return s;
}
