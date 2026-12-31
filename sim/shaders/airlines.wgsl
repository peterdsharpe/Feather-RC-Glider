// Lines of a width in pixels, as bright as the picture's white whatever the light: they are drawn on the world, and not in it.

struct Line { ends: array<vec4f, 2>, colors: array<vec4f, 2> };
@group(1) @binding(0) var<storage, read> lines: array<Line>;

struct V {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
  @location(1) @interpolate(linear) across: vec2f, // Pixels from the middle, and half the width
};

@vertex fn vs(@builtin(vertex_index) i: u32, @builtin(instance_index) k: u32) -> V {
  let l = lines[k];
  let end = u32(i == 1u || i == 2u || i == 4u);
  let side = select(-1.0, 1.0, i == 2u || i == 4u || i == 5u);
  var clip = array<vec4f, 2>(globals.view_proj * vec4f(l.ends[0].xyz, 1.0), globals.view_proj * vec4f(l.ends[1].xyz, 1.0));
  let near = globals.lens.z;
  // What is behind the eye ends at the near plane; a line wholly behind it goes
  if (clip[0].w < near && clip[1].w < near) { return V(vec4f(0.0, 0.0, 0.0, -1.0), vec4f(0.0), vec2f(0.0)); }
  if (clip[0].w < near) { clip[0] = mix(clip[1], clip[0], (clip[1].w - near) / (clip[1].w - clip[0].w)); }
  if (clip[1].w < near) { clip[1] = mix(clip[0], clip[1], (clip[0].w - near) / (clip[0].w - clip[1].w)); }
  let a = clip[0].xy / clip[0].w * globals.size.xy;
  let b = clip[1].xy / clip[1].w * globals.size.xy;
  let along = b - a;
  let across = select(vec2f(0.0, 1.0), normalize(vec2f(-along.y, along.x)), dot(along, along) > 1e-6);
  let drawn = l.ends[end].w * globals.size.y / globals.out_size.y; // Its width is of the canvas's pixels
  let half = 0.5 * drawn + 1.0; // And a pixel for the soft edge
  let p = clip[end];
  return V(vec4f(p.xy + across * side * half * 2.0 * globals.size.zw * p.w, p.zw), l.colors[end], vec2f(side * half, 0.5 * drawn));
}

@fragment fn fs(v: V) -> @location(0) vec4f {
  let cover = clamp(v.across.y + 0.5 - abs(v.across.x), 0.0, 1.0) * v.color.a;
  return vec4f(v.color.rgb * 0.8 / globals.lens.w * cover, cover);
}
