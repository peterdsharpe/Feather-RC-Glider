// From luminance to the screen: exposure and the film's curve.

@group(1) @binding(0) var hdr: texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> Full { return full_triangle(i); }

// AgX (Troy Sobotka), as fitted by Benjamin Wrensch
fn agx(color: vec3f) -> vec3f {
  let m = mat3x3f(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  let x = saturate3((log2(max(m * color, vec3f(1e-10))) + 12.47393) / (4.026069 + 12.47393));
  let x2 = x * x; let x4 = x2 * x2;
  let y = 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
  let back = mat3x3f(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  return pow(saturate3(back * y), vec3f(2.2));
}

@fragment fn fs(v: Full) -> @location(0) vec4f {
  let c = textureSampleLevel(hdr, samp, v.uv, 0.0).rgb * globals.lens.w;
  let noise = (textureLoad(blue_noise, vec2u(v.position.xy) % 64u, 0).rgb - 0.5) / 255.0;
  return vec4f(pow(agx(c), vec3f(1.0 / 2.2)) + noise, 1.0);
}
