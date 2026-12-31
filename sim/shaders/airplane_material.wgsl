// What the airplane's parts are made of (`MATERIALS` of sim/tables/model.py), down to what a builder sees at 20 cm: colors from photographs
// of the materials, roughness judged.

@group(1) @binding(0) var<uniform> moving: Moving;
@group(1) @binding(1) var<storage, read> parts: array<Part>;
@group(1) @binding(2) var wood: texture_2d<f32>; // sim/tables/model.py: tone, pores, flecks; 256 mm along the grain by 64 across

@vertex fn vs(v: In) -> Out {
  let part = parts[v.part & 0xffffu];
  let along = part.grain;
  let now = placed(0u, v, along);
  let was = placed(1u, v, along);
  let clip = select(moving.clip * vec4f(now.rel, 1.0), vec4f(0.0, 0.0, 0.0, -1.0), part.thin * moving.spar[1].w > 0.5);
  return Out(clip, now.rel, now.rel - was.rel, now.normal, now.along, v.place, v.uv, v.part & 0xffffu);
}

// How much of a pattern of this period still shows at so many of its units to a pixel: none under two pixels
fn shows(footprint: f32, period: f32) -> f32 { return 1.0 - smoothstep(0.25, 0.6, footprint / period); }
fn random(x: f32) -> f32 { return fract(sin(x * 12.9898) * 43758.547); }

fn material(v: Out, front: bool) -> Surface {
  let part = parts[v.part];
  var n = normalize(v.normal) * select(-1.0, 1.0, front);
  var s = surface(vec3f(0.02), n, 0.42);
  let shift = vec2f(part.chance * 7.0, random(part.chance));
  let grain = textureSample(wood, samp_repeat, v.uv / vec2f(0.256, 0.064) + shift).rgb;
  let fibers = textureSample(wood, samp_repeat, v.uv / vec2f(1.0, 0.012) + shift).r - 0.5; // The same streaks, finer: a pultruded rod's
  let print = length(fwidth(v.place)) * 1000.0; // [mm] to a pixel
  switch u32(part.material) {
    case 0u: { // Balsa: pale, silky, no two sheets alike
      let tone = (grain.r - 0.5) * 1.0 + (part.chance - 0.5) * 0.26;
      s.albedo = vec3f(0.68, 0.505, 0.325) * exp(tone * vec3f(0.55, 0.85, 1.2));
      s.albedo *= mix(vec3f(1.0), vec3f(0.50, 0.40, 0.31), grain.g * 0.75) * mix(vec3f(1.0), vec3f(0.72, 0.60, 0.48), grain.b * 0.55);
      s.roughness = 0.68;
      if (part.thick < 1.0) { // A sheet of 0.4 mm lets a fifth of the light through, one of 0.8 mm a tenth (judged: a lamp behind the sheet)
        s.kind = KIND_LEAF;
        s.coat = 1.0;
        // The thinnest is the D-box's, whose other side has taken as much of the light before
        s.through = select(0.08, 0.016, part.thick < 0.5) / part.thick;
      }
    }
    case 1u: { // Pultruded carbon: straight fibers in dull epoxy, which gleam in a line across them
      let side = normalize(cross(n, v.along));
      s.normal = normalize(n + side * fibers * 1.6);
      s.albedo = vec3f(0.014, 0.0145, 0.0155) * (1.0 + 2.0 * fibers);
      s.roughness = 0.36;
    }
    case 2u: { // The boom: a wrapped, lacquered carbon tube, the tape's faint spiral left in its surface
      let side = normalize(cross(n, v.along));
      let ridge = sin((v.place.x + v.uv.y * 0.35) * 2.0 * PI / 0.0045) * shows(print, 4.5);
      s.normal = normalize(n + side * fibers * 0.9 + v.along * ridge * 0.035);
      s.albedo = vec3f(0.012, 0.0125, 0.0135) * (1.0 + 1.5 * fibers);
      s.roughness = 0.22;
      s.kind = KIND_COATED;
      s.coat = 0.6;
    }
    case 4u: { // The tail's skin: one thin ply of glass cloth in epoxy, the foam's white through it
      let weave = v.place.xz / 0.0006;
      let cloth = sin(weave.x * 2.0 * PI) * sin(weave.y * 2.0 * PI) * shows(print, 0.6);
      s.albedo = vec3f(0.79, 0.785, 0.735) * (1.0 + 0.03 * cloth);
      s.normal = normalize(n + 0.04 * cloth);
      s.roughness = 0.34;
      s.kind = KIND_LEAF;
      s.coat = 1.0;
      s.through = 0.28; // 2 mm of white foam (judged)
    }
    case 5u: { // The foam's bare edges
      s.albedo = vec3f(0.80, 0.755, 0.64);
      s.roughness = 0.95;
      s.kind = KIND_LEAF;
      s.coat = 1.0;
      s.through = 0.28;
    }
    case 6u, 7u: { // Printed: orange PLA, foamed and matt or solid and shiny, in layers of 0.2 mm, the pod's printed standing on its nose
      let foamed = u32(part.material) == 6u;
      let layer = select(v.place.z, v.place.x, foamed) / 0.0002;
      let up = select(vec3f(0, 0, 1), vec3f(1, 0, 0), foamed);
      let wave = sin(layer * 2.0 * PI) * shows(print, 0.2);
      let axis = (moving.shapes[0].bones[0] * vec4f(up, 0.0)).xyz;
      // No two layers are quite as wide: what is left of them from farther away, in groups of 2, 5 and 14
      let bands = (random(floor(layer / 2.0)) - 0.5) * shows(print, 0.4) + (random(floor(layer / 5.0)) - 0.5) * shows(print, 1.0) + 0.7 * (random(floor(layer / 14.0)) - 0.5) * shows(print, 2.8);
      let q = v.place / 0.0003;
      let bubbles = (hash2(floor(q.xy) + 17.0 * floor(q.z)) - 0.5) * shows(print, 0.3) * select(0.0, 1.0, foamed);
      s.albedo = select(vec3f(0.48, 0.066, 0.012), vec3f(0.66, 0.15, 0.034), foamed) * (1.0 + 0.09 * bands - 0.12 * abs(wave) + 0.22 * bubbles);
      s.normal = normalize(n + axis * (wave * select(0.22, 0.40, foamed) + 0.10 * bands) + 0.10 * bubbles);
      s.roughness = select(0.42, 0.80, foamed);
    }
    case 9u: { s.albedo = vec3f(0.58, 0.57, 0.55); s.metal = 1.0; s.roughness = 0.24; }  // Steel wire and bolts
    case 10u: { s.albedo = vec3f(0.62, 0.63, 0.64); s.metal = 1.0; s.roughness = 0.38; } // The motor
    case 11u: { s.albedo = vec3f(0.012, 0.075, 0.035); s.roughness = 0.35; }             // The board
    case 12u: { s.albedo = vec3f(0.10, 0.19, 0.36); s.roughness = 0.4; }                 // The cell's wrap
    case 13u: { s.albedo = vec3f(0.42, 0.27, 0.12); s.roughness = 0.85; }                // Rubber
    case 14u: { s.albedo = vec3f(0.80, 0.60, 0.28); s.metal = 1.0; s.roughness = 0.35; } // Brass
    case 15u: { s.albedo = vec3f(0.42, 0.03, 0.022); s.roughness = 0.45; }               // A wire's red silicone
    case 16u: { // The hinge's clear tape, over the glass
      s.albedo = vec3f(0.74, 0.735, 0.70);
      s.roughness = 0.14;
    }
    default: { // Black nylon and glass-filled plastic: screws, spinner, blades
      s.albedo = vec3f(0.022, 0.022, 0.024);
      s.roughness = 0.38;
    }
  }
  return s;
}
