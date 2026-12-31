// How the airplane moves on the screen, for the temporal pass, where its far picture will cover something or a neighbour of it: one motion for
// the whole of it, as it is but some pixels wide.
@fragment fn fs(@builtin(position) at: vec4f) -> GBuffer {
  let n = i32(window.place.w);
  let corner = vec2i(floor(at.xy - window.place.xy)) * n;
  var cover = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { for (var k = 0; k < n; k++) {
    cover += textureLoad(picture, corner + vec2i(x, y) * n + vec2i(k, (k * 7 + 3) % n), 0).a;
  } } }
  if (cover == 0.0) { discard; }
  return gbuffer(surface(vec3f(0.0), vec3f(0, 0, 1), 1.0), window.middle.xyz, window.middle.xyz - window.before.xyz);
}
