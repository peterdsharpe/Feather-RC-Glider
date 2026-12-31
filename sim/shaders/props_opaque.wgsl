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
    s = surface(mix(vec3f(0.012), vec3f(0.16, 0.15, 0.13), smoothstep(0.55, 0.6, room)), tilted(n, dx, dy, ux, uy, bent * 0.03), 0.05);
    s.kind = KIND_COATED;
    s.coat = 1.0;
    // After sunset there is a lamp on behind some
    let hour = hash2(floor(place_of(v.rel).xy * 0.31) + 3.0);
    if (globals.sun.z < -0.02 - 0.12 * hour && hour < 0.45) {
      s.kind = KIND_GLOW;
      s.albedo = vec3f(0.62, 0.36, 0.13) * (0.5 + 0.5 * smooth_noise(v.uv * 3.0));
      s.coat = 1.0 / 255.0; // Some 0.1 kcd/m^2
    }
  } else if (v.skin == SKIN_CLOTH) {
    // Woven: a grain that shows close by
    let near = 1.0 - smoothstep(0.0004, 0.002, pixel);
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
