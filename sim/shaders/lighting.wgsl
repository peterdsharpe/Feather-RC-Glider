// Light on every opaque surface, from the G-buffer; the sky where there is none.

@group(1) @binding(0) var g_albedo: texture_2d<f32>;
@group(1) @binding(1) var g_normal: texture_2d<f32>;
@group(1) @binding(2) var g_matter: texture_2d<f32>;
@group(1) @binding(3) var g_depth: texture_depth_2d;
@group(1) @binding(4) var around_both: texture_2d_array<f32>; // Light and opening (shaders/occlusion.wgsl), settled, at half the size
@group(1) @binding(5) var picture_before: texture_2d<f32>;

override SIMPLE: bool = false; // At the low level: no mirrored things, no contact shadows, and the others with an even soft edge

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

fn depth_at(uv: vec2f) -> f32 { return textureLoad(g_depth, clamp(vec2i(uv * globals.size.xy), vec2i(0), vec2i(globals.size.xy) - 1), 0); }

// What is too small for the shadow map: a short way toward the light through the picture's depth
const CONTACTS = 4;
fn contact(rel: vec3f, normal: vec3f, noise: f32) -> f32 {
  let z = along_view(rel);
  let long = clamp(z * 0.045, 0.02, 3.0);
  let start = rel + normal * z * 0.0012;
  let a = to_screen(start);
  let b = to_screen(way_end(start, globals.light.xyz, long));
  var lit = 1.0;
  for (var k = 0; k < CONTACTS; k++) {
    let t = (f32(k) + 0.2 + 0.8 * noise) / f32(CONTACTS);
    let p = mix(a, b, t);
    let d = depth_at(p.xy);
    let hides = d > p.z * 1.0008 && globals.lens.z / p.z - globals.lens.z / d < long * 0.3 && all(p.xy == saturate(p.xy));
    lit = min(lit, select(1.0, smoothstep(0.6, 1.0, t), hides)); // The nearest one's
  }
  return lit;
}

// What stands in a mirrored ray, from the last picture; and how surely
fn mirror_ray(rel: vec3f, ray: vec3f, noise: f32) -> vec4f {
  let z = along_view(rel);
  let a = to_screen(rel);
  let b = to_screen(way_end(rel, ray, 40.0 + 6.0 * z));
  let steps = 12 + 12 * i32(globals.picture.x);
  var last = 0.0;
  for (var k = 0; k < steps; k++) {
    let s = (f32(k) + noise) / f32(steps);
    let t = s * s;
    let p = mix(a, b, t);
    if (any(p.xy < vec2f(0.0)) || any(p.xy > vec2f(1.0))) { return vec4f(0.0); }
    let d = depth_at(p.xy);
    if (d > p.z) {
      var low = last;
      var high = t;
      for (var i = 0; i < 5; i++) {
        let m = 0.5 * (low + high);
        let q = mix(a, b, m);
        if (depth_at(q.xy) > q.z) { high = m; } else { low = m; }
      }
      let q = mix(a, b, high);
      let behind = globals.lens.z / q.z - globals.lens.z / depth_at(q.xy);
      if (behind < (globals.lens.z / q.z) * 0.03 + 0.05 && high > 1e-4) {
        let was = uv_before(rel_of(q.xy, q.z), vec3f(0.0));
        let edge = min(was, 1.0 - was);
        let sure = smoothstep(0.0, 0.08, min(edge.x, edge.y));
        return vec4f(min(textureSampleLevel(picture_before, samp, was, 0.0).rgb, vec3f(20.0)) * globals.focus.y / globals.lens.w, sure);
      }
    }
    last = t;
  }
  return vec4f(0.0);
}

// Of the half-size neighbours: the mean where all four lie on one surface, or else the one whose distance is nearest to this place's
fn around_at(uv: vec2f, z: f32, normal: vec3f) -> Around {
  let far = textureGather(2, around_both, samp, uv, 1);
  let off = abs(far - z);
  let least = min(min(off.x, off.y), min(off.z, off.w));
  var at = uv;
  if (max(max(off.x, off.y), max(off.z, off.w)) > least + 0.03 * z) {
    let size = vec2f(textureDimensions(around_both));
    let side = select(select(select(vec2f(0.5, -0.5), vec2f(-0.5), off.w == least), vec2f(0.5), off.y == least), vec2f(-0.5, 0.5), off.x == least);
    at = (floor(uv * size + 0.5) + side) / size;
  }
  let light = textureSampleLevel(around_both, samp, at, 0, 0.0);
  let open = oct_decode(textureSampleLevel(around_both, samp, at, 1, 0.0).xy);
  return Around(light.a, normalize(open + normal * 0.5), light.rgb / globals.lens.w, vec4f(0.0));
}

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let pixel = vec2u(v.position.xy);
  let depth = textureLoad(g_depth, pixel, 0);
  if (depth == 0.0) { return vec4f(exposed(sky_behind(ray_of(v.uv), v.uv)), 0.0); }
  let rel = rel_of(v.uv, depth);
  let a = textureLoad(g_albedo, pixel, 0);
  let n = textureLoad(g_normal, pixel, 0);
  let m = textureLoad(g_matter, pixel, 0);
  let s = Surface(a.rgb, oct_decode(n.xy), n.z, m.x, a.a, m.y, m.z, u32(round(n.w * 3.0)));
  let view = normalize(-rel);
  let noise = noise_at(pixel);
  var around = around_at(v.uv, globals.lens.z / depth, s.normal);
  around.sky = min(around.sky, s.occlusion);
  let coat = select(0.0, s.coat, s.kind == KIND_COATED);
  if (!SIMPLE && (s.roughness < 0.3 || coat > 0.0)) {
    around.mirror = mirror_ray(rel + s.normal * length(rel) * 0.001, reflect(-view, s.normal), noise.y);
    around.mirror.a *= max(smoothstep(0.3, 0.15, s.roughness), coat);
  }
  var sun = sun_light(rel) * cloud_light(rel) * terrain_shadow(rel);
  if (sun.g > 0.0 && (dot(s.normal, globals.light.xyz) > 0.0 || (s.kind == KIND_LEAF && s.through > 0.0))) {
    // Sheets and panels lit from behind are looked at from their lit side, or they would be in their own shadow
    let behind = s.kind == KIND_LEAF && s.coat > 0.0 && dot(s.normal, globals.light.xyz) < 0.0;
    let facing = select(s.normal, -s.normal, behind);
    if (SIMPLE) {
      sun *= sun_visibility_simple(rel, facing, pixel);
    } else {
    let seen = sun_visibility(rel, facing, pixel);
    sun *= seen;
    if (seen > 0.0 && !behind && depth > globals.lens.z / 80.0) { sun *= contact(rel, s.normal, noise.w); }
    }
  }
  return vec4f(exposed(through_air(shade_in(s, view, sun, around), rel, v.uv)), 1.0);
}
