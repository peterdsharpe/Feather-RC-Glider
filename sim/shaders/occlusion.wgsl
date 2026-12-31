// Ambient occlusion from the depth. (A stand-in: none.)
@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }
@fragment fn fs(v: Full) -> @location(0) vec4f { return vec4f(1.0); }
