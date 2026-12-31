// Temporal antialiasing: this frame, jittered by less than a pixel, on what the last ones made, at the canvas's size.
// Colors are averaged squashed (a bright pixel would else outvote its neighbours) and compared in luma and chroma.

@group(1) @binding(0) var now: texture_2d<f32>;
@group(1) @binding(1) var before: texture_2d<f32>;
// Its alpha: how many frames are in it (up to 28), and 32 for each frame that its place is still held (up to 7)
@group(1) @binding(2) var motion: texture_2d<f32>;
@group(1) @binding(3) var depth: texture_depth_2d;

override SIMPLE: bool = false; // At the low level: neighbours by a cross of five, nothing held

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

fn squash(c: vec3f) -> vec3f {
  let s = c / (1.0 + max(c.r, max(c.g, c.b)));
  return vec3f(dot(s, vec3f(0.25, 0.5, 0.25)), 0.5 * (s.r - s.b), dot(s, vec3f(-0.25, 0.5, -0.25)));
}
fn unsquash(c: vec3f) -> vec3f {
  let t = c.x - c.z;
  let s = max(vec3f(t + c.y, c.x + c.z, t - c.y), vec3f(0.0));
  return s / max(1.0 - max(s.r, max(s.g, s.b)), 1e-4);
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
    sum += squash(t.rgb * globals.focus.y) * look[k].z;
    weight += look[k].z;
  }
  return sum / weight;
}

fn seen(p: vec2i) -> vec3f { return squash(textureLoad(now, p, 0).rgb); }
fn bell(o: f32, step: f32) -> vec3f { let t = o + vec3f(-1.0, 0.0, 1.0) * step; return exp(-2.29 * t * t); }

// A line or a dot narrower than the pixels: in every square of four round the middle one there is a pixel unlike it (AMD's FSR 2 calls it a
// lock). As the jitter goes round, such a thing is missed in some frames; its place is held for a round.
fn thin(mid: f32, cross_: vec4f, corners: vec4f) -> bool { // Left, up, right, down; and the corner after each, going round
  let a = abs(cross_ - mid);
  let b = abs(corners - mid);
  let most = max(max(max(a.x, a.y), max(a.z, a.w)), max(max(b.x, b.y), max(b.z, b.w)));
  let near = a < vec4f(0.4 * most);
  return most > 0.015 && !any(near & near.yzwx & (b < vec4f(0.4 * most)));
}

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let size = vec2i(globals.size.xy);
  let q = (v.uv + globals.jitter.xy * vec2f(0.5, -0.5)) * globals.size.xy; // Where this place lies in the jittered picture
  let pixel = clamp(vec2i(floor(q)), vec2i(0), size - 1);
  let finer = globals.out_size.xy * globals.size.zw; // Canvas pixels to one of the picture
  // The nearest thing round here says how all of it moves, so that its edge moves with it
  var nearest = textureLoad(depth, pixel, 0);
  var at = pixel;
  for (var k = 0; k < 4; k++) {
    let p = clamp(pixel + vec2i(k & 1, k >> 1) * 2 - 1, vec2i(0), size - 1);
    let d = textureLoad(depth, p, 0);
    if (d > nearest) { nearest = d; at = p; }
  }
  let a = max(pixel - 1, vec2i(0));
  let b = min(pixel + 1, size - 1);
  let u = seen(vec2i(pixel.x, a.y));
  let l = seen(vec2i(a.x, pixel.y));
  let m = seen(pixel);
  let r = seen(vec2i(b.x, pixel.y));
  let d = seen(vec2i(pixel.x, b.y));
  // The corners, or what the cross says of them
  var lu = 0.5 * (l + u);
  var ru = 0.5 * (r + u);
  var ld = 0.5 * (l + d);
  var rd = 0.5 * (r + d);
  if (!SIMPLE) {
    lu = seen(a);
    ru = seen(vec2i(b.x, a.y));
    ld = seen(vec2i(a.x, b.y));
    rd = seen(b);
  }
  let mean = (lu + u + ru + l + m + r + ld + d + rd) / 9.0;
  let square = (lu * lu + u * u + ru * ru + l * l + m * m + r * r + ld * ld + d * d + rd * rd) / 9.0;
  let low = min(min(min(lu, u), min(ru, l)), min(min(min(m, r), min(ld, d)), rd));
  let high = max(max(max(lu, u), max(ru, l)), max(max(max(m, r), max(ld, d)), rd));
  // The color here by a bell near to Blackman and Harris's window, 3.3 canvas pixels wide
  let o = (vec2f(pixel) + 0.5 - q) * finer;
  let x = bell(o.x, finer.x);
  let y = bell(o.y, finer.y);
  let weight = (x.x + x.y + x.z) * (y.x + y.y + y.z) + 1e-5;
  var c = (lu * x.x + u * x.y + ru * x.z) * y.x + (l * x.x + m * x.y + r * x.z) * y.y + (ld * x.x + d * x.y + rd * x.z) * y.z;
  c = clamp(c / weight, low, high);
  let fresh = saturate(weight);
  var shift = textureLoad(motion, at, 0).xy;
  if (nearest == 0.0 && all(shift == vec2f(0.0))) { shift = v.uv - uv_before(ray_of(v.uv) * 1e5, vec3f(0.0)); }
  let uv = v.uv - shift;
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || globals.clock.y < 1.0) { return vec4f(unsquash(c), fresh); }
  if (globals.picture.y > 0.5) { // All stands still: the plain mean
    let t = textureLoad(before, vec2i(v.position.xy), 0);
    let n = t.a + fresh;
    return vec4f(unsquash(mix(squash(t.rgb * globals.focus.y), c, fresh / n)), n);
  }
  var old = history(uv);
  let kept = textureLoad(before, vec2i(uv * globals.out_size.xy), 0).a;
  let still = length(shift - (v.uv - uv_before(rel_of(v.uv, max(nearest, 1e-7)), vec3f(0.0)))) * globals.out_size.y < 0.1;
  var hold = max(floor(kept / 32.0) - 1.0, 0.0);
  let was_held = still && hold > 0.0; // What is held from now on may still have the color of something that has passed: once it is as all else
  if (!SIMPLE && still && thin(m.x, vec4f(l.x, u.x, r.x, d.x), vec4f(lu.x, ru.x, rd.x, ld.x))) { hold = 7.0; }
  if (!still) { hold = 0.0; }
  if (!SIMPLE && hold > 0.0) { // What nothing else holds must not grow by the sharp filter's overshoot, frame by frame
    let a = vec2i(floor(uv * globals.out_size.xy - 0.5));
    var least = vec3f(1e9);
    var most = vec3f(-1e9);
    for (var k = 0; k < 4; k++) {
      let s = squash(textureLoad(before, clamp(a + vec2i(k & 1, k >> 1), vec2i(0), vec2i(globals.out_size.xy) - 1), 0).rgb * globals.focus.y);
      least = min(least, s);
      most = max(most, s);
    }
    old = clamp(old, least, most);
  }
  // The old color is held to what is seen round here now: closely where things move, loosely where all rests and a thin line may be missed
  let speed = length(shift * globals.out_size.xy);
  let spread = mix(2.2, 1.0, saturate(speed * 2.0)) * sqrt(max(square - mean * mean, vec3f(0.0))) + 1e-4;
  let off = abs(old - mean) / spread;
  let much = max(off.x, max(off.y, off.z));
  // No brighter than all that is or was here: where white meets black the spread reaches past 1, and a star or a bright rim would flare up
  let held = clamp(mix(mean + (old - mean) / max(much, 1.0), old, f32(hold > 0.0)), min(low, old), max(high, old));
  let frames = (kept % 32.0) / select(max(much, 1.0), 1.0, was_held);
  let n = min(frames + fresh, mix(20.0, 9.0, saturate(speed * 0.2)));
  return vec4f(unsquash(mix(held, c, fresh / n)), n + hold * 32.0);
}
