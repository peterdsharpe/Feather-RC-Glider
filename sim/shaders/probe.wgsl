// A picture that means nothing, made of what the simulator's passes are made of: looks into a large texture, here and there, and sums.
// How long it takes says how strong the graphics card is.
@group(0) @binding(0) var last: texture_2d<f32>;
@group(0) @binding(1) var smooth_: sampler;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(f32(i & 1u) * 4.0 - 1.0, f32(i >> 1u) * 4.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) at: vec4f) -> @location(0) vec4f {
    var sum = vec4f(at.xy / 1024.0, 0.5, 1.0);
    for (var i = 0; i < 24; i++) {
        let place = fract(at.xy / 1024.0 + sin(sum.xy * 7.0 + f32(i)) * 0.06);
        sum = fract(sum * 0.7 + textureSampleLevel(last, smooth_, place, 0.0) * 0.4 + sqrt(abs(sum.yzxw)) * 0.1);
    }
    return sum;
}
