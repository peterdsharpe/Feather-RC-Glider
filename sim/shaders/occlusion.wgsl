// What stands round a point, by the picture's depth: how much of the sky it hides, from which side, and the light it throws back (from the last
// frame's picture). Along a few lines over the screen, 32 equal shares of the half circle above the surface are ticked off as things fill them:
// Therrien, Levesque and Gilet, "Screen Space Indirect Lighting with Visibility Bitmask" (2023), here with shares that weigh by the cosine.

@group(1) @binding(0) var depths: texture_2d<f32>;       // Along the view [m], half the picture's size or a quarter, with mips
@group(1) @binding(1) var g_normal: texture_2d<f32>;
@group(1) @binding(2) var picture_before: texture_2d<f32>; // A quarter of the canvas's size, (shaders/glare.wgsl)

struct Around {
  @location(0) light: vec4f, // Irradiance from what is near [klx]; the share of the sky that is open
  @location(1) open: vec4f,  // Where the opening is (octahedral), the distance along the view [m], 1
};

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

fn place(uv: vec2f, z: f32) -> vec3f { // View axes
  let t = globals.lens.x;
  let q = uv * 2.0 - 1.0 - globals.jitter.xy * vec2f(1.0, -1.0);
  return vec3f(q.x * t * globals.lens.y * z, -q.y * t * z, -z);
}
// The shares between two sines
fn shares(a: f32, b: f32, dither: f32) -> u32 {
  let start = u32(clamp(floor((min(a, b) * 0.5 + 0.5) * 32.0 + dither), 0.0, 32.0));
  let end = u32(clamp(floor((max(a, b) * 0.5 + 0.5) * 32.0 + dither), 0.0, 32.0));
  if (end <= start) { return 0u; }
  return (0xffffffffu >> (32u - (end - start))) << start;
}

@fragment fn fs(v: Full) -> Around {
  let pixel = vec2i(v.position.xy);
  let z = textureLoad(depths, pixel, 0).x;
  if (z > 9e5) { return Around(vec4f(0.0, 0.0, 0.0, 1.0), vec4f(0.5, 1.0, 1e6, 1.0)); }
  let full = min(pixel * i32(globals.focus.w) + (pixel.yx & vec2i(1)), vec2i(globals.size.xy) - 1); // As shaders/depths.wgsl
  let uv = (vec2f(full) + 0.5) * globals.size.zw;
  let normal = oct_decode(textureLoad(g_normal, full, 0).xy);
  let n = (globals.view * vec4f(normal, 0.0)).xyz;
  let p = place(uv, z) + n * z * 0.0015;
  let to_eye = normalize(-p);
  let noise = noise_at(vec2u(pixel));

  // As far as an arm near by, and as a house far off [m]; what is behind an edge is taken to be a fraction of that thick
  let reach = clamp(z * 0.16, 0.5, 60.0);
  let thick = reach * 0.12;
  let across = min(reach / z / (2.0 * globals.lens.x), 0.35);      // The same as a share of the picture's height
  let level = i32(globals.picture.x);
  let slices = select(1, 2, level == 3);
  let steps = select(4, 7, level == 3);
  let half_height = globals.size.y / globals.focus.w; // Of this
  // What is near moves over the screen as this place does
  let shift = uv - uv_before((vec4f(place(uv, z), 0.0) * globals.view).xyz, vec3f(0.0));
  var open = 0.0;
  var hidden = vec3f(0.0);
  var light = vec3f(0.0);
  var weight = 0.0;
  for (var s = 0; s < slices; s++) {
    let angle = PI * (f32(s) + noise.x) / f32(slices);
    let line = vec2f(cos(angle), sin(angle)); // y up
    let flat = vec3f(line, 0.0);
    let axis = normalize(cross(flat, to_eye));
    let tangent = cross(to_eye, axis);        // In the slice, square to the view, toward +line
    let projected = n - axis * dot(n, axis);
    let long = length(projected);
    let lean = atan2(dot(projected, tangent), dot(projected, to_eye)); // Of the normal in the slice
    let sin_lean = sin(lean); let cos_lean = cos(lean);
    var filled = 0u;
    for (var side = 0; side < 2; side++) {
      let sign = f32(side) * 2.0 - 1.0;
      for (var k = 0; k < steps; k++) {
        let t = (f32(k) + noise.y) / f32(steps);
        let far = t * t * across + 1.3 / half_height;
        let at = uv + sign * line * vec2f(1.0 / globals.lens.y, -1.0) * far;
        if (any(at < vec2f(0.0)) || any(at > vec2f(1.0))) { break; }
        let mip = clamp(i32(log2(far * half_height * 0.12)), 0, 4);
        let zs = textureLoad(depths, vec2i(at * vec2f(textureDimensions(depths, mip))), mip).x;
        let q = place(at, zs) - p;
        let front = q / max(length(q), 1e-5);
        let back = normalize(q - normalize(place(at, zs)) * -thick);
        // Sines of both ends' angles from the normal; an angle in the slice is from the eye's direction
        let fa = vec2f(dot(front, tangent), dot(front, to_eye));
        let ba = vec2f(dot(back, tangent), dot(back, to_eye));
        let fs = fa / max(length(fa), 1e-5);
        let bs = ba / max(length(ba), 1e-5);
        // In front of the surface, or else at its edge
        let sf = select(sign, fs.x * cos_lean - fs.y * sin_lean, fs.y * cos_lean + fs.x * sin_lean > 0.0);
        let sb = select(sign, bs.x * cos_lean - bs.y * sin_lean, bs.y * cos_lean + bs.x * sin_lean > 0.0);
        let fade = saturate(2.0 - 2.0 * length(q) / reach);
        if (fade <= noise.z * 0.999) { continue; }
        let new_ones = shares(sf, sb, noise.w) & ~filled;
        if (new_ones == 0u) { continue; }
        filled |= new_ones;
        let part = f32(countOneBits(new_ones)) / 32.0 * long;
        let world = (vec4f(front, 0.0) * globals.view).xyz;
        hidden += world * part;
        let was = at - shift;
        if (globals.clock.y > 0.0 && all(was > vec2f(0.0)) && all(was < vec2f(1.0))) {
          light += min(textureSampleLevel(picture_before, samp, was, 0.0).rgb, vec3f(1.5)) * part;
        }
      }
    }
    open += (1.0 - f32(countOneBits(filled)) / 32.0) * long;
    weight += long;
  }
  weight = max(weight, 1e-3);
  let bent = normalize(normal * 0.667 - hidden / weight + normal * 1e-3);
  return Around(vec4f(light / weight * PI * globals.focus.y, open / weight), vec4f(oct_encode(bent), z, 1.0));
}
