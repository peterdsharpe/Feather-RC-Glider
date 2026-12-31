@group(2) @binding(0) var<uniform> part: Part;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f { return to_cascade((part.matrix * vec4f(corner(i)[0], 1.0)).xyz); }
