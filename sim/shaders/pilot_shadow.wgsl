@group(2) @binding(0) var<uniform> pilot: Pilot;
@vertex fn vs(v: Vertex) -> @builtin(position) vec4f { return to_cascade((pilot.now.body * vec4f(held(v, pilot.now), 1.0)).xyz); }
