@group(2) @binding(0) var<uniform> place: Place;
@vertex fn vs(v: Vertex) -> @builtin(position) vec4f { return to_cascade((place.now * vec4f(local(v, place.air, 0.0), 1.0)).xyz); }
