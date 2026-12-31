@group(2) @binding(0) var<storage, read> shapes: array<vec4f>;
@vertex fn vs(s: Stone, @builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return to_cascade(laying(s, shapes[2u * i + s.shape], vec3f(0.0, 0.0, 1.0)).rel); }
