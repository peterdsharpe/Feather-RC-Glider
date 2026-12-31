// The clouds over the picture, at half its size: each frame one pixel in four is traced, the rest comes from the last frames, moved as the clouds
// themselves did. No surface has a part in it, so that nothing smears where one passes before them (through_air does the sorting).

@group(1) @binding(3) var now_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(4) var span_out: texture_storage_2d<rgba16float, write>;
@group(1) @binding(5) var now: texture_2d<f32>;
@group(1) @binding(6) var now_span: texture_2d<f32>;

fn traced_corner() -> vec2i { return array(vec2i(0, 0), vec2i(1, 1), vec2i(1, 0), vec2i(0, 1))[u32(globals.clock.y) % 4u]; }

@group(1) @binding(9) var<storage, read> skyline: array<f32, SKYLINE>; // sky_dome.wgsl
fn hidden(dir: vec3f) -> bool {
  let a = (atan2(dir.y, dir.x) / PI * 0.5 + 0.5) * f32(SKYLINE);
  let i = u32(a) % SKYLINE;
  return dir.z / max(length(dir.xy), 1e-4) < min(skyline[i], skyline[(i + 1u) % SKYLINE]) - 0.012;
}

@compute @workgroup_size(8, 8) fn trace(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(clouds));
  let uv = (vec2f(vec2i(id.xy) * 2 + traced_corner()) + 0.5) / size;
  let dir = ray_of(uv);
  if (hidden(dir)) {
    textureStore(now_out, id.xy, vec4f(0.0, 0.0, 0.0, 1.0));
    textureStore(span_out, id.xy, vec4f(100.0, 100.0, 20.0, 0.0));
    return;
  }
  let seen = see_clouds(dir, i32(cloudy.rows.w), noise_at(id.xy).x);
  let rel = dir * seen.mean;
  let air = air_between(seen.mean, uv);
  let light = seen.light * clear_between(rel) * air.a + air.rgb * (1.0 - seen.through);
  textureStore(now_out, id.xy, vec4f(min(light, vec3f(60000.0)), seen.through));
  textureStore(span_out, id.xy, vec4f(seen.near, seen.far, seen.mean, 0.0) / 1000.0);
}

// Cell by cell, one traced pixel and the three beside it, as they share their neighbours
@compute @workgroup_size(8, 8) fn resolve(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2f(textureDimensions(clouds));
  let few = vec2i(textureDimensions(now));
  let cell = vec2i(id.xy);
  let own = textureLoad(now, cell, 0);
  let own_span = textureLoad(now_span, cell, 0);
  var least = own;
  var most = own;
  for (var k = 0; k < 9; k++) {
    if (k == 4) { continue; }
    let c = textureLoad(now, clamp(cell + vec2i(k % 3, k / 3) - 1, vec2i(0), few - 1), 0);
    least = min(least, c);
    most = max(most, c);
  }
  let corner = traced_corner();
  if (least.a == 1.0) { // No cloud near, nor any light of one
    for (var k = 0; k < 4; k++) {
      textureStore(now_out, cell * 2 + vec2i(k & 1, k >> 1), own);
      textureStore(span_out, cell * 2 + vec2i(k & 1, k >> 1), own_span);
    }
    return;
  }
  let slack = 0.1 * (most - least);
  for (var k = 0; k < 4; k++) {
    let at = vec2i(k & 1, k >> 1);
    let uv = (vec2f(cell * 2 + at) + 0.5) / size;
    // Where the traced pixels stand, a quarter of a cell off the middle of theirs
    let near = uv - (vec2f(corner) - 0.5) / size;
    let fresh = textureSampleLevel(now, samp, near, 0.0);
    var span = own_span;
    let was = uv_before(ray_of(uv) * span.z * 1000.0, vec3f(0.0)) + globals.jitter.zw * vec2f(0.5, -0.5);
    var c = fresh;
    if (cloudy.made.x == 0.0 && globals.clock.y > 0.0 && all(was > vec2f(0.0)) && all(was < vec2f(1.0))) {
      c = clamp(textureSampleLevel(clouds, samp, was, 0.0), least - slack, most + slack);
      let old = textureSampleLevel(cloud_span, samp, was, 0.0);
      // While the view turns, neighbours traced in different frames would stand out as dots along an edge
      let moves = saturate(length((was - uv - globals.jitter.zw * vec2f(0.5, -0.5)) * size) * 0.5);
      if (all(at == corner)) { c = mix(c, own, mix(0.3, 0.2, moves)); } else { c = mix(c, fresh, mix(0.03, 0.2, moves)); }
      span = mix(old, span, 0.15);
    }
    textureStore(now_out, cell * 2 + at, max(c, vec4f(0.0)));
    textureStore(span_out, cell * 2 + at, span);
  }
}

// What they let through of the light, as cloud_light reads it, some rows a frame
@compute @workgroup_size(8, 8) fn shadow(@builtin(global_invocation_id) id: vec3u) {
  let pixel = id.xy + vec2u(0u, u32(cloudy.rows.z));
  let at = ((vec2f(pixel) + 0.5) / vec2f(textureDimensions(now_out)) - 0.5) * CLOUD_SIDE;
  let l = globals.light.xyz;
  let up = max(l.z, 0.03);
  let low = (cloudy.slab.x - globals.weather.y) / up;
  let high = (cloudy.slab.y - globals.weather.y) / up;
  let step = (high - low) / 28.0;
  var depth = 0.0;
  var least = 1e5;
  var most = -1e5;
  for (var i = 0; i < 28; i++) {
    let p = vec3f(at, globals.weather.y) + vec3f(l.xy, up) * (low + (f32(i) + 0.5) * step);
    let d = cloud_density(p, cloud_shape(p), false);
    if (d > 0.0) { least = min(least, p.z); most = max(most, p.z); }
    depth += d * step;
  }
  // Droplets send most light nearly straight on: what is not turned aside still reaches the ground as from the sun
  let high_ice = select(0.0, cirrus(at + l.xy / up * (CIRRUS_HEIGHT - globals.weather.y)) * 0.5 / max(l.z, 0.2), cloudy.slab.w > 0.0);
  if (depth == 0.0) { least = CIRRUS_HEIGHT - 100.0; most = CIRRUS_HEIGHT; }
  textureStore(now_out, pixel, vec4f(depth + high_ice, least, most, 1.0));
}

// Optical depth toward the light through the slab, some rows a frame
@group(1) @binding(8) var depth_out: texture_storage_3d<rgba16float, write>;
@compute @workgroup_size(8, 8) fn depths(@builtin(global_invocation_id) id: vec3u) {
  let size = textureDimensions(depth_out);
  let pixel = id + vec3u(0u, u32(cloudy.rows.y), 0u);
  let x = (vec3f(pixel) + 0.5) / vec3f(size);
  let p = vec3f((x.xy - 0.5) * CLOUD_SIDE, mix(cloudy.slab.x, cloudy.slab.y, x.z));
  let end = min((cloudy.slab.y - p.z) / max(globals.light.z, 0.02), 2600.0);
  var depth = 0.0;
  var before = 0.0;
  for (var i = 1; i <= 10; i++) {
    let s = f32(i) / 10.0;
    let t = end * s * s;
    let at = p + globals.light.xyz * 0.5 * (before + t);
    depth += cloud_density(at, cloud_shape(at), false) * (t - before);
    before = t;
  }
  textureStore(depth_out, pixel, vec4f(depth, 0.0, 0.0, 0.0));
}
