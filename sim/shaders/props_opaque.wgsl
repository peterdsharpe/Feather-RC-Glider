@group(1) @binding(0) var<uniform> place: Place;
@group(2) @binding(0) var colors: texture_2d_array<f32>;
@group(2) @binding(1) var shapes: texture_2d_array<f32>;

struct Out {
  @builtin(position) position: vec4f,
  @location(0) rel: vec3f,
  @location(1) moved: vec3f,
  @location(2) normal: vec3f,
  @location(3) uv: vec2f,
  @location(4) tint: vec4f,
  @location(5) @interpolate(flat) skin: u32,
};
@vertex fn vs(v: Vertex) -> Out {
  var rel = (place.now * vec4f(local(v, place.air), 1.0)).xyz;
  var was = (place.before * vec4f(local(v, place.air_before), 1.0)).xyz;
  var tint = v.tint;
  if (v.skin.w == SKIN_WIRE) { // At least a pixel wide, then as faint as it is too wide
    let radius = v.tint.a * 0.05;
    let wide = max(radius, 0.55 * length(rel) * 2.0 * globals.lens.x * globals.size.w);
    rel += v.normal.xyz * (wide - radius);
    was += v.normal.xyz * (wide - radius);
    tint.a = radius / wide;
  }
  return Out(globals.view_proj * vec4f(rel, 1.0), rel, rel - was, (place.now * vec4f(v.normal.xyz, 0.0)).xyz, v.uv, tint, v.skin.w);
}

fn place_of(rel: vec3f) -> vec3f { return rel + globals.eye.xyz; }
// A normal tilted by the slopes of a height along u and v, by how those run over the picture (Mikkelsen 2010)
fn tilted(n: vec3f, dx: vec3f, dy: vec3f, ux: vec2f, uy: vec2f, slope: vec2f) -> vec3f {
  let r1 = cross(dy, n);
  let r2 = cross(n, dx);
  let d = dot(dx, r1);
  let hx = dot(slope, ux);
  let hy = dot(slope, uy);
  return normalize(abs(d) * n - sign(d) * (hx * r1 + hy * r2));
}

// What covers a roof in rows, each lying over the one below: its size, how far its lower corners are rounded off, and how unlike one another two of them are
struct Laid { shade: f32, tone: f32, slope: vec2f };
fn laid(uv: vec2f, size: vec2f, round_: f32, uneven: f32, pixel: f32) -> Laid {
  var at = uv / size;
  var row = floor(at.y);
  var u = at.x + 0.5 * (row - 2.0 * floor(0.5 * row)) + uneven * 0.3 * hash2(vec2f(row, 7.0));
  let side = 2.0 * fract(u) - 1.0;
  let cut = round_ * side * side + uneven * 0.25 * (hash2(vec2f(floor(u), row)) - 0.5);
  if (at.y - row < cut) { // Beside its rounded end one sees those below
    row -= 1.0;
    u += 0.5;
  }
  let up = at.y - row; // 0 at its lower end
  let one = hash2(vec2f(floor(u), row) + 0.5);
  let shown = 1.0 - smoothstep(0.3, 0.9, pixel / size.y);
  let edge = 1.0 + cut;
  let shadow = smoothstep(edge - 0.22, edge, up) * step(up, edge + 0.6); // Under the end of the next row
  let gap = 1.0 - smoothstep(0.0, 0.07, 1.0 - abs(2.0 * fract(u) - 1.0));
  let sorted = (one - 0.5) * (1.0 - smoothstep(0.8, 3.0, pixel / size.y));
  return Laid(1.0 - shown * max(0.6 * shadow, 0.45 * gap) - 0.10 * (1.0 - shown), 1.0 + (0.45 + uneven) * sorted, shown * vec2f(0.16 * (fract(one * 7.0) - 0.5), 0.10 * (one - 0.5) - 0.12));
}

@fragment fn fs(v: Out, @builtin(front_facing) front: bool) -> GBuffer {
  let dx = dpdx(v.rel);
  let dy = dpdy(v.rel);
  let ux = dpdx(v.uv);
  let uy = dpdy(v.uv);
  let face = normalize(cross(dy, dx)); // Toward the viewer
  var n = normalize(v.normal);
  let tint = v.tint.rgb * v.tint.rgb;
  let number = v.tint.a;
  let pixel = max(length(ux), length(uy));
  var s = surface(tint, n, number);
  if (v.skin < 32u) {
    let k = i32(v.skin);
    let m = material(colors, shapes, k, v.uv, ux, uy);
    // Rain has greyed and streaked what is out in it
    let old = smooth_noise(vec2f(v.uv.y * 1.3, v.uv.x * 0.35) + 11.0 * number);
    s.albedo = tint * m.color * (0.8 + 0.4 * old);
    s.normal = tilted(n, dx, dy, ux, uy, m.slope);
    s.roughness = clamp(m.roughness, 0.35, 1.0);
    s.occlusion = 0.6 + 0.4 * smoothstep(0.0, 0.4, m.height);
  } else if (v.skin >= SKIN_TILES && v.skin <= SKIN_SHINGLES) {
    // Plain tiles of 18 cm with round ends, slates of fibre cement, split shingles; moss and lichen on them in patches, more of it lower down
    var l: Laid;
    if (v.skin == SKIN_TILES) { l = laid(v.uv, vec2f(0.18, 0.155), 0.45, 0.1, pixel); }
    else if (v.skin == SKIN_SLATES) { l = laid(v.uv, vec2f(0.30, 0.22), 0.0, 0.0, pixel); }
    else { l = laid(v.uv, vec2f(0.12, 0.17), 0.0, 0.5, pixel); }
    let wide = smooth_noise(v.uv * vec2f(0.45, 0.30) + 40.0);
    let fine = smooth_noise(v.uv * vec2f(3.1, 1.3));
    let spots = smooth_noise(v.uv * 11.0);
    let moss = smoothstep(0.62, 0.95, wide * 0.75 + fine * 0.35 + spots * 0.15) * select(0.35, 0.15 + 0.6 * number, v.skin == SKIN_TILES);
    s.albedo = mix(tint * l.tone * (0.72 + 0.35 * fine + 0.2 * wide), select(vec3f(0.12, 0.12, 0.10), vec3f(0.088, 0.086, 0.036), v.skin == SKIN_TILES), moss) * l.shade;
    s.normal = tilted(n, dx, dy, ux, uy, l.slope + 0.1 * moss * (vec2f(fine, spots) - 0.5));
    s.roughness = 0.82 + 0.12 * moss;
    s.occlusion = l.shade;
  } else if (v.skin == SKIN_RUBBLE) {
    // A wall of field stones in rough courses, their joints filled with a paler mortar
    let bent = v.uv + (vec2f(smooth_noise(v.uv * 2.6), smooth_noise(v.uv * vec2f(1.7, 3.1) + 30.0)) - 0.5) * vec2f(0.45, 0.22);
    let l = laid(bent, vec2f(0.36, 0.20), 0.12, 0.6, pixel);
    let grain = smooth_noise(v.uv * 9.0) * 0.6 + smooth_noise(v.uv * 31.0) * 0.4;
    let joint = smoothstep(0.95, 0.65, l.shade);
    s.albedo = tint * mix(l.tone * (0.65 + 0.6 * grain), 0.9, joint);
    s.normal = tilted(n, dx, dy, ux, uy, l.slope + vec2f(0.0, 0.12) + 0.5 * (vec2f(grain, smooth_noise(v.uv * 8.0 + 50.0)) - 0.5) * (1.0 - smoothstep(0.03, 0.15, pixel)));
    s.roughness = 0.9;
    s.occlusion = 1.0 - 0.4 * joint;
  } else if (v.skin == SKIN_PAINT) {
    // Paint with a summer's dust on it
    s.roughness = 0.5;
    s.kind = KIND_COATED;
    s.coat = 0.5;
  } else if (v.skin == SKIN_SKIN) {
    // Pores close by; blood carries some light round into the shade
    let pore = smooth_noise(v.uv * 900.0) * (1.0 - smoothstep(0.0005, 0.002, pixel));
    s.albedo = tint * (0.96 + 0.08 * pore);
    s.normal = normalize(n + 0.05 * (pore - 0.5) * vec3f(0.5, 0.7, 1.0));
    s.roughness = 0.52;
  } else if (v.skin == SKIN_SEAM) {
    // Sheets of copper or tin with standing seams every 0.55 m, lapped every 2 m; rain runs down them in streaks
    let w = abs(fract(v.uv.x / 0.55) - 0.5) * 0.55;
    let x = abs(fract(v.uv.y / 1.1 + 0.5 * hash2(vec2f(floor(v.uv.x / 0.55), 3.0))) - 0.5) * 1.1;
    let shown = 1.0 - smoothstep(0.02, 0.09, pixel);
    let seam = (1.0 - smoothstep(0.008, 0.02, w)) * shown;
    let lap = (1.0 - smoothstep(0.004, 0.012, x)) * shown;
    let one = hash2(floor(vec2f(v.uv.x / 0.55, v.uv.y / 1.1 + 0.5 * hash2(vec2f(floor(v.uv.x / 0.55), 3.0)))));
    let streak = smooth_noise(v.uv * vec2f(9.0, 0.7)) * 0.6 + smooth_noise(v.uv * vec2f(2.0, 0.9) + 9.0) * 0.4;
    s.albedo = tint * (0.55 + 0.7 * streak + 0.3 * one) * (1.0 - 0.5 * lap) * (1.0 + 0.5 * seam);
    s.normal = tilted(n, dx, dy, ux, uy, vec2f(sign(fract(v.uv.x / 0.55) - 0.5) * seam * -0.7, 0.03 * (one - 0.5)));
    s.roughness = 0.40 + 0.25 * streak;
  } else if (v.skin == SKIN_TIN) {
    // Trapezoid sheets, a rib every 0.2 m, with lichen and rust at their laps
    let ribs = v.uv.x / 0.2;
    let shown = 1.0 - smoothstep(0.15, 0.5, pixel / 0.2);
    let w = fract(ribs);
    let slope = (smoothstep(0.55, 0.62, w) * (1.0 - smoothstep(0.62, 0.69, w)) - smoothstep(0.86, 0.93, w) * (1.0 - smoothstep(0.93, 1.0, w))) * 1.1 * shown;
    let old = smooth_noise(v.uv * vec2f(2.3, 0.6)) * 0.6 + smooth_noise(v.uv * 6.0) * 0.4;
    s.albedo = mix(tint, vec3f(0.13, 0.075, 0.045), 0.45 * smoothstep(0.55, 0.85, old)) * (0.85 + 0.3 * old);
    s.normal = tilted(n, dx, dy, ux, uy, vec2f(slope, 0.0));
    s.roughness = 0.42 + 0.35 * old;
  } else if (v.skin == SKIN_GLASS) {
    // Old panes are not quite flat; behind them it is dark, with a pale curtain here and there
    let bent = vec2f(smooth_noise(v.uv * 2.0), smooth_noise(v.uv * 2.0 + 31.0)) - 0.5;
    let room = smooth_noise(floor(v.uv * 0.9) + 5.0);
    s = surface(mix(vec3f(0.012), vec3f(0.16, 0.15, 0.13), smoothstep(0.55, 0.6, room) * step(number, 0.55)), tilted(n, dx, dy, ux, uy, bent * 0.03), 0.05);
    s.kind = KIND_COATED;
    s.coat = 1.0;
    // After sunset there is a lamp on behind some, but not in the church or a parked car
    let hour = hash2(floor(place_of(v.rel).xy * 0.31) + 3.0);
    if (globals.sun.z < -0.02 - 0.12 * hour && hour < 0.45 && number < 0.55) {
      s.kind = KIND_GLOW;
      s.albedo = vec3f(0.62, 0.36, 0.13) * (0.5 + 0.5 * smooth_noise(v.uv * 3.0));
      s.coat = 1.0 / 255.0; // Some 0.1 kcd/m^2
    }
  } else if (v.skin == SKIN_CLOTH) {
    // Woven: a grain that shows close by
    let near = 1.0 - smoothstep(0.00015, 0.0005, pixel);
    let weave = sin(v.uv.x * 5200.0) * sin(v.uv.y * 5200.0) * near;
    s.albedo = tint * (1.0 + 0.25 * weave) * (0.9 + 0.2 * smooth_noise(v.uv * 23.0));
    s.roughness = 0.88;
  } else if (v.skin == SKIN_WIRE) {
    if (noise_at(vec2u(v.position.xy)).x > number) { discard; }
    s.roughness = 0.45;
  } else if (v.skin == SKIN_HIDE) {
    // Short hair, brushed downward, that catches the light in patches where the muscles turn it
    let hair = smooth_noise(v.uv * vec2f(190.0, 45.0)) * 0.6 + smooth_noise(v.uv * vec2f(17.0, 9.0)) * 0.4;
    s.albedo = tint * (0.82 + 0.36 * hair);
    s.normal = normalize(n + 0.35 * (hair - 0.5) * vec3f(0.3, 0.3, 1.0));
    s.roughness = 0.78;
  } else if (v.skin == SKIN_RIBBON) {
    s.normal = face;
    s.through = 0.5;
    s.kind = KIND_LEAF;
    s.roughness = 0.45;
  } else {
    s.albedo = tint * (0.92 + 0.16 * smooth_noise(v.uv * 31.0));
  }
  if (dot(s.normal, face) < 0.02) { s.normal = normalize(s.normal + face * (0.04 - dot(s.normal, face))); }
  return gbuffer(s, v.rel, v.moved);
}
