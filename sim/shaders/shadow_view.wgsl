// Of a shadow pass: where a rel position falls in its cascade.
struct Cascade { matrix: mat4x4f, index: vec4f };
@group(1) @binding(0) var<uniform> cascade: Cascade;
fn to_cascade(rel: vec3f) -> vec4f { return cascade.matrix * vec4f(rel, 1.0); }
