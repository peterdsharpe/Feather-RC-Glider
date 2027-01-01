// Lines of a width in pixels, as bright as the picture's white whatever the light: they are drawn on the world, and not in it.

struct Line { ends: array<vec4f, 2>, colors: array<vec4f, 2>, moved: vec4f }; // moved.w: its `Form` (render/src/scene.rs)
@group(1) @binding(0) var<storage, read> lines: array<Line>;

struct V {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
  @location(1) @interpolate(linear) across: vec2f, // Pixels from the middle, and half the width
  @location(2) rel: vec3f,
  @location(3) @interpolate(flat) moved: vec3f,
  @location(4) @interpolate(flat) form: vec2f, // And a mark's radius [px]
};

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  let l = lines[k];
  let end = u32(i == 1u || i == 2u || i == 4u);
  let side = select(-1.0, 1.0, i == 2u || i == 4u || i == 5u);
  var clip = array<vec4f, 2>(globals.view_proj * vec4f(l.ends[0].xyz, 1.0), globals.view_proj * vec4f(l.ends[1].xyz, 1.0));
  let near = globals.lens.z;
  if (l.moved.w > 1.5) { // A mark: a square about its first end, for the disk in it
    let half = 0.5 * l.ends[0].w * globals.focus.z + 1.0;
    let at = half * vec2f(side, select(-1.0, 1.0, end == 1u));
    let c = clip[0];
    return V(select(vec4f(c.xy + at * 2.0 * globals.size.zw * c.w, c.w * 0.999, c.w), vec4f(0.0, 0.0, 0.0, -1.0), c.w < near), l.colors[0], at, l.ends[0].xyz, l.moved.xyz, vec2f(l.moved.w, half - 1.0));
  }
  var rel = l.ends;
  // What is behind the eye ends at the near plane; a line wholly behind it goes
  if (clip[0].w < near && clip[1].w < near) { return V(vec4f(0.0, 0.0, 0.0, -1.0), vec4f(0.0), vec2f(0.0), vec3f(0.0), vec3f(0.0), vec2f(0.0)); }
  if (clip[0].w < near) { let k = (clip[1].w - near) / (clip[1].w - clip[0].w); clip[0] = mix(clip[1], clip[0], k); rel[0] = mix(rel[1], rel[0], k); }
  if (clip[1].w < near) { let k = (clip[0].w - near) / (clip[0].w - clip[1].w); clip[1] = mix(clip[0], clip[1], k); rel[1] = mix(rel[0], rel[1], k); }
  let a = clip[0].xy / clip[0].w * globals.size.xy;
  let b = clip[1].xy / clip[1].w * globals.size.xy;
  let along = b - a;
  let across = select(vec2f(0.0, 1.0), normalize(vec2f(-along.y, along.x)), dot(along, along) > 1e-6);
  let drawn = l.ends[end].w * globals.focus.z; // Its width is of the canvas's pixels
  let half = 0.5 * drawn + 1.0; // And a pixel for the soft edge
  let p = clip[end];
  let depth = select(p.z, p.w * 0.999, l.moved.w > 0.5); // Over all else: as if at the near plane
  return V(vec4f(p.xy + across * side * half * 2.0 * globals.size.zw * p.w, depth, p.w), l.colors[end], vec2f(side * half, 0.5 * drawn), rel[end].xyz, l.moved.xyz, vec2f(l.moved.w, 0.0));
}

struct Out { @location(0) color: vec4f, @location(1) motion: vec2f };
@fragment fn fs(v: V) -> Out {
  var cover = clamp(v.across.y + 0.5 - abs(v.across.x), 0.0, 1.0) * v.color.a;
  // Darker at its edges, to be seen on snow and mist as on a forest
  var color = v.color.rgb * mix(0.22, 1.0, clamp(0.6 * v.across.y + 0.5 - abs(v.across.x), 0.0, 1.0));
  if (v.form.x > 1.5) {
    let off = length(v.across);
    cover = clamp(v.form.y + 0.5 - off, 0.0, 1.0) * v.color.a;
    let quarter = clamp(0.5 + sign(v.across.x * v.across.y) * min(abs(v.across.x), abs(v.across.y)), 0.0, 1.0);
    let spot = clamp(0.4 * v.form.y + 0.5 - off, 0.0, 1.0);
    let rim = clamp(off - 0.8 * v.form.y + 0.5, 0.0, 1.0);
    color = mix(vec3f(1.2), vec3f(0.01), max(select(spot, quarter, v.form.x < 2.5), rim)) * v.color.rgb;
  }
  if (cover < 0.02) { discard; }
  let p = globals.view_proj_plain * vec4f(v.rel, 1.0);
  let now = vec2f(0.5 + 0.5 * p.x / p.w, 0.5 - 0.5 * p.y / p.w);
  return Out(vec4f(color * 0.8 * cover, cover), now - uv_before(v.rel, v.moved)); // Without its motion the averaging over time would lose it
}
