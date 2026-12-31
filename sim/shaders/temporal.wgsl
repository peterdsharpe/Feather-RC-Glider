// Temporal antialiasing: this frame, jittered by less than a pixel, on what the last ones made, at the canvas's size.
// Colors are averaged squashed by the exposure (a bright pixel would else outvote its neighbours) and compared in luma and chroma.

@group(1) @binding(0) var now: texture_2d<f32>;
@group(1) @binding(1) var before: texture_2d<f32>;
// Its alpha: how many frames are in it (up to 28), and 32 for each frame that its place is still held (up to 7)
@group(1) @binding(2) var motion: texture_2d<f32>;
@group(1) @binding(3) var depth: texture_depth_2d;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

fn squash(c: vec3f) -> vec3f {
  let e = c * globals.lens.w;
  let s = e / (1.0 + max(e.r, max(e.g, e.b)));
  return vec3f(dot(s, vec3f(0.25, 0.5, 0.25)), 0.5 * (s.r - s.b), dot(s, vec3f(-0.25, 0.5, -0.25)));
}
fn unsquash(c: vec3f) -> vec3f {
  let t = c.x - c.z;
  let s = max(vec3f(t + c.y, c.x + c.z, t - c.y), vec3f(0.0));
  return s / max(1.0 - max(s.r, max(s.g, s.b)), 1e-4) / globals.lens.w;
}
// Catmull-Rom's 16 texels by five filtered looks (Jimenez, "Filmic SMAA", 2016)
fn history(uv: vec2f) -> vec3f {
  let size = globals.out_size.xy;
  let p = uv * size;
  let c = floor(p - 0.5) + 0.5;
  let f = p - c;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let at12 = (c + w2 / w12) / size;
  let at0 = (c - 1.0) / size;
  let at3 = (c + 2.0) / size;
  let look = array(vec3f(at12.x, at0.y, w12.x * w0.y), vec3f(at0.x, at12.y, w0.x * w12.y), vec3f(at12, w12.x * w12.y), vec3f(at3.x, at12.y, w3.x * w12.y), vec3f(at12.x, at3.y, w12.x * w3.y));
  var sum = vec3f(0.0);
  var weight = 0.0;
  for (var k = 0; k < 5; k++) {
    let t = textureSampleLevel(before, samp, look[k].xy, 0.0);
    sum += squash(t.rgb) * look[k].z;
    weight += look[k].z;
  }
  return sum / weight;
}

// A line or a dot narrower than the pixels: in every square of four round the middle one there is a pixel unlike it (AMD's FSR 2 calls it a
// lock). As the jitter goes round, such a thing is missed in some frames; its place is held for a round.
fn thin(l: array<f32, 9>) -> bool {
  var a = l;
  let mid = a[4];
  var most = 0.0;
  for (var i = 0; i < 9; i++) { most = max(most, abs(a[i] - mid)); }
  if (most < 0.015) { return false; }
  var like: array<bool, 9>;
  for (var i = 0; i < 9; i++) { like[i] = abs(a[i] - mid) < 0.4 * most; }
  return !((like[0] && like[1] && like[3]) || (like[1] && like[2] && like[5]) || (like[3] && like[6] && like[7]) || (like[5] && like[7] && like[8]));
}

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let size = vec2i(globals.size.xy);
  let q = (v.uv + globals.jitter.xy * vec2f(0.5, -0.5)) * globals.size.xy; // Where this place lies in the jittered picture
  let pixel = clamp(vec2i(floor(q)), vec2i(0), size - 1);
  let finer = globals.out_size.xy * globals.size.zw; // Canvas pixels to one of the picture
  var nearest = -1.0;
  var at = pixel;
  var c = vec3f(0.0);
  var weight = 1e-5;
  var mean = vec3f(0.0);
  var square = vec3f(0.0);
  var low = vec3f(1e9);
  var high = vec3f(-1e9);
  var lumas: array<f32, 9>;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) {
    let p = clamp(pixel + vec2i(x, y), vec2i(0), size - 1);
    let d = textureLoad(depth, p, 0);
    if (d > nearest) { nearest = d; at = p; }
    let s = squash(textureLoad(now, p, 0).rgb);
    lumas[y * 3 + x + 4] = s.x;
    let o = (vec2f(p) + 0.5 - q) * finer;
    let w = exp(-2.29 * dot(o, o)); // Near to Blackman and Harris's window, 3.3 pixels wide
    c += s * w;
    weight += w;
    mean += s / 9.0;
    square += s * s / 9.0;
    low = min(low, s);
    high = max(high, s);
  } }
  c = clamp(c / weight, low, high);
  let fresh = saturate(weight);
  var shift = textureLoad(motion, at, 0).xy;
  if (nearest == 0.0 && all(shift == vec2f(0.0))) { shift = v.uv - uv_before(ray_of(v.uv) * 1e5, vec3f(0.0)); }
  let uv = v.uv - shift;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || globals.clock.y < 1.0) { return vec4f(unsquash(c), fresh); }
  if (globals.picture.y > 0.5) { // All stands still: the plain mean
    let t = textureLoad(before, vec2i(v.position.xy), 0);
    let n = t.a + fresh;
    return vec4f(unsquash(mix(squash(t.rgb), c, fresh / n)), n);
  }
  let old = history(uv);
  let kept = textureLoad(before, vec2i(uv * globals.out_size.xy), 0).a;
  // In the world, or on the screen, as an airplane is that the camera follows
  let still = length(shift - (v.uv - uv_before(rel_of(v.uv, max(nearest, 1e-7)), vec3f(0.0)))) * globals.out_size.y < 0.1 || length(shift * globals.out_size.xy) < 0.3;
  var hold = max(floor(kept / 32.0) - 1.0, 0.0);
  if (still && thin(lumas)) { hold = 7.0; }
  if (!still) { hold = 0.0; }
  // The old color is held to what is seen round here now: closely where things move, loosely where all rests and a thin line may be missed
  let speed = length(shift * globals.out_size.xy);
  let spread = mix(2.2, 1.0, saturate(speed * 2.0)) * sqrt(max(square - mean * mean, vec3f(0.0))) + 1e-4;
  let off = abs(old - mean) / spread;
  let much = max(off.x, max(off.y, off.z));
  let held = mix(mean + (old - mean) / max(much, 1.0), old, f32(hold > 0.0));
  let frames = (kept % 32.0) / select(max(much, 1.0), 1.0, hold > 0.0);
  let n = min(frames + fresh, mix(20.0, 12.0, saturate(speed * 0.1)));
  return vec4f(unsquash(mix(held, c, fresh / n)), n + hold * 32.0);
}
