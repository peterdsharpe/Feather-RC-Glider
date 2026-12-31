// A spray of needles or leaves drawn into its picture: albedo with cover, and normal (x across, y from the stem, z out) with the light that comes through.
struct Out { @builtin(position) position: vec4f, @location(0) normal: vec3f, @location(1) color: vec4f };
@vertex fn vs(@location(0) p: vec3f, @location(1) n: vec3f, @location(2) color: vec4f) -> Out {
  return Out(vec4f(p.x, -p.y, 0.5 + 0.3 * clamp(p.z, -1.0, 1.0), 1.0), n, color);
}
struct Two { @location(0) albedo: vec4f, @location(1) normal: vec4f };
@fragment fn fs(v: Out) -> Two { return Two(vec4f(v.color.rgb, 1.0), vec4f(normalize(v.normal) * 0.5 + 0.5, v.color.a)); }
