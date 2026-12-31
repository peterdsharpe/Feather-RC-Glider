// The clouds' texture, a cube that tiles, made once: r, billows (1 in the middle of a puff) on a wavy ground; g and b, finer billows; a, waves alone.

@group(1) @binding(0) var cube: texture_storage_3d<rgba8unorm, write>;

fn hash3(p: vec3i) -> vec3f {
  var v = vec3u(p + 4096) * 1664525u + 1013904223u; // pcg3d (Jarzynski and Olano 2020)
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> vec3u(16u);
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return vec3f(v >> vec3u(8u)) / 16777216.0;
}
fn wrap(p: vec3i, n: i32) -> vec3i { return ((p % n) + n) % n; }
// 1 at the cells' points, falling to 0 between them
fn puffs(x: vec3f, n: i32) -> f32 {
  let p = x * f32(n);
  let i = vec3i(floor(p));
  let f = p - floor(p);
  var least = 4.0;
  for (var k = 0; k < 27; k++) {
    let o = vec3i(k % 3, (k / 3) % 3, k / 9) - 1;
    let d = vec3f(o) + hash3(wrap(i + o, n) + n * 7) - f;
    least = min(least, dot(d, d));
  }
  return 1.0 - saturate(sqrt(least));
}
fn waves(x: vec3f, n: i32) -> f32 {
  let p = x * f32(n);
  let i = vec3i(floor(p));
  let f = p - floor(p);
  let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var sum = 0.0;
  for (var k = 0; k < 8; k++) {
    let o = vec3i(k & 1, (k >> 1u) & 1, (k >> 2u) & 1);
    let g = hash3(wrap(i + o, n) + n * 13) * 2.0 - 1.0;
    let b = mix(1.0 - w, w, vec3f(o));
    sum += b.x * b.y * b.z * dot(g, f - vec3f(o));
  }
  return sum;
}
@compute @workgroup_size(4, 4, 4) fn make(@builtin(global_invocation_id) id: vec3u) {
  let x = (vec3f(id) + 0.5) / vec3f(textureDimensions(cube));
  let w = 0.5 + 0.9 * (waves(x, 4) + 0.5 * waves(x, 8) + 0.25 * waves(x, 16) + 0.12 * waves(x, 32));
  let r = 0.65 * puffs(x, 5) + 0.25 * puffs(x, 10) + 0.1 * puffs(x, 20);
  textureStore(cube, id, vec4f(saturate(mix(r, w, 0.3)), 0.7 * puffs(x, 10) + 0.3 * puffs(x, 20), 0.65 * puffs(x, 22) + 0.35 * puffs(x, 40), saturate(w)));
}
