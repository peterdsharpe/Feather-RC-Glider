// The 3D view of a design: every part of `make_explorer.pack_mesh`'s data as its own mesh, drawn by three.js (vendor/three.min.js).
//   new FeatherViewer(element, mesh, { dark, groupNames, partName })   the view with its controls, in `element`
//   FeatherViewer.stills(mesh, shots)                                  pictures of it, for make_renders.py
// Lengths in millimeters, in the airplane's frame: x aft, y right, z up. It draws only when something has changed.
'use strict';
window.FeatherViewer = (function () {
  const T = window.THREE;
  const FOV = 26, TAN = Math.tan((FOV / 2) * Math.PI / 180), DEG = Math.PI / 180;
  const CREASE = Math.cos(32 * DEG); // Faces that meet at more than this have an edge between them
  const SHARP = 2; // Pixels drawn to each of the page's, at rest; fewer while it moves, where the machine is slow
  const MOST = 16e6; // Pixels in all, unless the screen itself has more: on a big screen, twice each way is a gigabyte with its smoothing (judged)
  const NEAREST = 3; // [mm] from the camera to what it turns about, at the least
  const REACH = 40; // [px] from the pointer to the part that it takes, if it is on none
  const THIN = 0.3, FAINT = 0.12; // Opacities of the others: a click goes through them below THIN; beside what a link from the page shows alone
  const CHOSEN = '#1467c4', UNDER = '#4aa3e8'; // The selected part, and the one under the pointer: blues, as the printed parts are orange
  const HALF_TURN = 200; // [deg] that a drag as long as the view's shorter side turns: alike on a phone and a wide screen

  // color, roughness, metalness, clearcoat, grain (its contrast), edge (its color; else the part's own, darker)
  const LOOKS = {
    balsa: { color: '#ccb48c', rough: 0.82, grain: 0.34 },
    bamboo: { color: '#c79a55', rough: 0.55, grain: 0.3 },
    carbon: { color: '#25282c', rough: 0.36, clear: 0.35, grain: 0.35, edge: '#0c0d0f', edgeDark: '#8b95a1' },
    film: { color: '#a9c8e8', rough: 0.3, alpha: 0.14, edge: '#5f7f9f', edgeDark: '#9fc0df' },
    glass: { color: '#cdd1cb', rough: 0.34, clear: 0.4, edge: '#8d9189' },
    foam: { color: '#e4d8bf', rough: 0.95 },
    'foamed print': { color: '#d9703a', rough: 0.72 },
    print: { color: '#b8481c', rough: 0.5 },
    plastic: { color: '#2b2e33', rough: 0.42, clear: 0.2, edge: '#0c0d0f', edgeDark: '#8b95a1' },
    aluminium: { color: '#c3c8ce', rough: 0.34, metal: 0.9, edge: '#5f656c' },
    brass: { color: '#c9a04c', rough: 0.35, metal: 0.9, edge: '#7a5d1f' },
    steel: { color: '#a7adb4', rough: 0.28, metal: 1, edge: '#4a4f55' },
    board: { color: '#1f6b4d', rough: 0.45, clear: 0.3 },
    cell: { color: '#6d8fb8', rough: 0.4, metal: 0.35 },
    line: { color: '#e9d94a', rough: 0.6 },
    rubber: { color: '#a8814f', rough: 0.85 },
    'soft foam': { color: '#4b4f57', rough: 1, edgeDark: '#8b95a1' },
    wire: { color: '#c23a34', rough: 0.5 },
  };
  const LOOK_NAMES = { film: 'film', glass: 'glass cloth', plastic: 'plastic', board: 'electronics' };

  // Where each view looks from (azimuth and elevation of the camera about what it looks at [deg]), and at which parts
  const VIEWS = {
    iso: { name: 'Iso', az: -132, el: 27 },
    top: { name: 'Top', az: 0, el: 90 },
    front: { name: 'Front', az: 180, el: 0 },
    side: { name: 'Side', az: -90, el: 0 },
    pod: { name: 'Pod', az: -128, el: 20, place: 'pod' },
    root: { name: 'Wing root', az: -138, el: 38, place: 'wing', near: 75 },
    tail: { name: 'Tail', az: -52, el: 24, place: 'tail' },
    horns: { name: 'Horns', az: 20, el: 48, only: /vtail_horn|pushrod_wire_rear/, still: true }, // (For make_renders.py: no button)
  };

  const GRAIN = /* glsl */`
    uniform vec3 uAlong; uniform float uGrain; varying vec3 vPart;
    float hash3(vec3 p) { p = fract(p * vec3(.1031, .1030, .0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
    float noise3(vec3 p) {
      vec3 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f);
      return mix(mix(mix(hash3(i), hash3(i + vec3(1,0,0)), f.x), mix(hash3(i + vec3(0,1,0)), hash3(i + vec3(1,1,0)), f.x), f.y),
                 mix(mix(hash3(i + vec3(0,0,1)), hash3(i + vec3(1,0,1)), f.x), mix(hash3(i + vec3(0,1,1)), hash3(i + vec3(1,1,1)), f.x), f.y), f.z);
    }
    // Streaks along the grain, long against their width, each scale gone before it is finer than the pixels
    float streaks(vec3 p, float size) {
      float along = dot(p, uAlong);
      vec3 q = ((p - along * uAlong) + uAlong * along * .025) / size + 200.;
      return (noise3(q) - .5) * (1. - smoothstep(.35, 1., max(length(dFdx(q)), length(dFdy(q)))));
    }`;

  ///// Geometry: from the packed bytes to triangles with normals, and the lines of the edges

  function unpack(mesh) {
    const text = atob(mesh.bytes), bytes = new Uint8Array(text.length);
    for (let k = 0; k < text.length; k++) bytes[k] = text.charCodeAt(k);
    return mesh.parts.map(p => {
      const steps = new Uint16Array(bytes.buffer, p.at[0], 3 * p.n[0]), points = new Float32Array(steps.length);
      for (let k = 0; k < steps.length; k++) points[k] = 1e3 * (p.low[k % 3] + p.step * steps[k]);
      return { points, index: new (p.n[0] < 65536 ? Uint16Array : Uint32Array)(bytes.buffer, p.at[1], p.n[1]) };
    });
  }

  // Corners' normals: of the faces round the point that meet the corner's own at less than the crease angle, by their angles there
  function shape({ points, index }) {
    const nf = index.length / 3, nv = points.length / 3;
    const face = new Float32Array(3 * nf), angle = new Float32Array(3 * nf);
    const P = k => [points[3 * k], points[3 * k + 1], points[3 * k + 2]];
    for (let f = 0; f < nf; f++) {
      const q = [P(index[3 * f]), P(index[3 * f + 1]), P(index[3 * f + 2])];
      const e = [0, 1, 2].map(k => { const a = q[k], b = q[(k + 1) % 3], v = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], l = Math.hypot(...v) || 1; return v.map(x => x / l); });
      const n = [e[0][1] * e[1][2] - e[0][2] * e[1][1], e[0][2] * e[1][0] - e[0][0] * e[1][2], e[0][0] * e[1][1] - e[0][1] * e[1][0]], l = Math.hypot(...n) || 1;
      for (let k = 0; k < 3; k++) {
        face[3 * f + k] = n[k] / l;
        const u = e[k], v = e[(k + 2) % 3];
        angle[3 * f + k] = Math.acos(Math.max(-1, Math.min(1, -(u[0] * v[0] + u[1] * v[1] + u[2] * v[2]))));
      }
    }
    const start = new Uint32Array(nv + 1), corners = new Uint32Array(index.length);
    for (const v of index) start[v + 1]++;
    for (let v = 0; v < nv; v++) start[v + 1] += start[v];
    const fill = start.slice();
    for (let c = 0; c < index.length; c++) corners[fill[index[c]]++] = c;
    const dot = (f, g) => face[3 * f] * face[3 * g] + face[3 * f + 1] * face[3 * g + 1] + face[3 * f + 2] * face[3 * g + 2];
    const position = new Float32Array(3 * index.length), normal = new Float32Array(3 * index.length), lines = [];
    for (let c = 0; c < index.length; c++) {
      const v = index[c], f = (c / 3) | 0, next = index[c % 3 === 2 ? c - 2 : c + 1];
      let x = 0, y = 0, z = 0, twin = -1;
      for (let k = start[v]; k < start[v + 1]; k++) {
        const o = corners[k], g = (o / 3) | 0;
        if (g !== f && (index[3 * g] === next || index[3 * g + 1] === next || index[3 * g + 2] === next)) twin = twin < 0 || dot(f, g) > dot(f, twin) ? g : twin;
        if (dot(f, g) < CREASE) continue;
        x += angle[o] * face[3 * g]; y += angle[o] * face[3 * g + 1]; z += angle[o] * face[3 * g + 2];
      }
      const l = Math.hypot(x, y, z) || 1;
      normal.set([x / l, y / l, z / l], 3 * c);
      position.set(P(v), 3 * c);
      if (twin < 0 || (dot(f, twin) < CREASE && f < twin)) lines.push(...P(v), ...P(next));
    }
    const g = new T.BufferGeometry();
    g.setAttribute('position', new T.BufferAttribute(position, 3));
    g.setAttribute('normal', new T.BufferAttribute(normal, 3));
    g.computeBoundingBox(); g.computeBoundingSphere();
    let edges = null;
    if (lines.length) { edges = new T.LineSegmentsGeometry(); edges.setPositions(lines); }
    return { solid: g, edges };
  }

  ///// The scene

  class Stage {
    constructor(mesh, { dark = false, canvas } = {}) {
      this.dark = dark;
      const renderer = this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true, stencil: true, powerPreference: 'high-performance' });
      renderer.toneMapping = T.NeutralToneMapping;
      renderer.toneMappingExposure = dark ? 0.95 : 1;
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = T.PCFShadowMap;
      renderer.localClippingEnabled = true;
      renderer.setClearColor(0, 0);
      this.scene = new T.Scene();
      const pmrem = new T.PMREMGenerator(renderer), room = new T.RoomEnvironment();
      this.environment = pmrem.fromScene(room, 0.04);
      this.scene.environment = this.environment.texture;
      this.scene.environmentRotation.set(Math.PI / 2, 0, 0); // Its ceiling up, along z
      this.scene.environmentIntensity = dark ? 0.55 : 0.6;
      room.dispose(); pmrem.dispose();
      const key = this.key = new T.DirectionalLight('#fff6ea', 1.9);
      key.castShadow = true;
      key.shadow.mapSize.set(2048, 2048);
      key.shadow.radius = 2.5;
      key.shadow.intensity = 0.72;
      const fill = this.fill = new T.DirectionalLight('#e6eeff', 0.3);
      this.scene.add(key, key.target, fill, fill.target, new T.AmbientLight('#eef2ff', dark ? 0.2 : 0.22));
      this.perspective = new T.PerspectiveCamera(FOV, 1, 1, 1e4);
      this.orthographic = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
      this.ortho = false;
      this.plane = new T.Plane(new T.Vector3(-1, 0, 0), 0);
      this.caps = [];
      this.section = null; // { axis: 0 to 2, at [mm], flip }
      this.explode = 0;
      this.whole = null; // What is drawn whole, a Set of items, and how opaque all the others are (0 to 1); null: all whole
      this.others = 1;
      this.hidden = new Set(); // Groups, and single parts
      this.places = new Set(mesh.parts.map(p => p.place).filter(Boolean));
      this.states = [...new Set(mesh.parts.map(p => p.state).filter(Boolean))];
      this.state = this.states[0];
      this.size = [1, 1];
      this.items = [];
      const shapes = unpack(mesh).map(shape);
      mesh.parts.forEach((part, k) => {
        this.add(part, shapes[k], false);
        if (part.mirror) this.add(part, shapes[k], true);
      });
      this.ground = this.makeGround();
      // The edges of one part, seen through what is before it
      this.hint = new T.LineSegments2(new T.LineSegmentsGeometry(), new T.LineMaterial({ color: CHOSEN, linewidth: 1.3, transparent: true, opacity: 0.8, depthTest: false, depthWrite: false }));
      this.hint.renderOrder = 5;
      this.hint.visible = false;
      this.settle();
    }

    add(part, { solid, edges }, mirrored) {
      const look = LOOKS[part.look], film = !!look.alpha;
      const along = new T.Vector3(...(part.grain || [0, 1, 0])), base = new T.Color(look.color);
      const material = new T.MeshPhysicalMaterial({
        color: base, roughness: look.rough, metalness: look.metal || 0, clearcoat: look.clear || 0, clearcoatRoughness: 0.25,
        transparent: film, depthWrite: !film, side: film ? T.DoubleSide : T.FrontSide, polygonOffset: true, polygonOffsetFactor: film ? -0.7 : 0.7, polygonOffsetUnits: film ? -4 : 1, // Behind their edges; a film before what it is stuck to
      });
      const uniforms = { uAlong: { value: along }, uGrain: { value: part.grain ? look.grain || 0 : 0 } };
      material.onBeforeCompile = shader => {
        Object.assign(shader.uniforms, uniforms);
        shader.vertexShader = shader.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vPart;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvPart = position;');
        shader.fragmentShader = shader.fragmentShader.replace('#include <common>', `#include <common>\n${GRAIN}`)
          .replace('#include <color_fragment>', '#include <color_fragment>\nif (uGrain > 0.) diffuseColor.rgb *= 1. + uGrain * (streaks(vPart, .5) + .8 * streaks(vPart, 2.2) + .6 * streaks(vPart, 9.));')
          .replace('#include <opaque_fragment>', film
            // More of it seen at a glance along it, and where it shines
            ? `float edgeOn = pow(1. - abs(dot(normal, normalize(vViewPosition))), 3.);
               diffuseColor.a = min(mix(${look.alpha}, .55, edgeOn) + dot(totalSpecular, vec3(.1)), .55);\n#include <opaque_fragment>`
            : '#include <opaque_fragment>');
      };
      material.customProgramCacheKey = () => (film ? 'film' : 'solid');
      const object = new T.Mesh(solid, material), group = new T.Group();
      object.castShadow = !film;
      object.receiveShadow = !film;
      object.renderOrder = film ? 2 : 0;
      group.add(object);
      let lines = null;
      const tone = new T.Color(this.dark ? look.edgeDark || '#000' : look.edge || '#000');
      if (!(this.dark ? look.edgeDark : look.edge)) tone.copy(base).multiplyScalar(0.28);
      if (edges) {
        lines = new T.LineSegments2(edges, new T.LineMaterial({ color: tone, linewidth: 1, transparent: true, opacity: 0.7, depthWrite: false, side: T.DoubleSide })); // (Both sides: a mirrored part's lines are turned over)
        lines.renderOrder = film ? 3 : 1;
        group.add(lines);
      }
      if (mirrored) group.scale.y = -1;
      this.scene.add(group);
      const item = { part, mirrored, group, object, lines, film, tone, cut: new T.MeshBasicMaterial({ color: base.clone().multiplyScalar(look.edgeDark ? 1.6 : 0.62), side: T.DoubleSide, stencilWrite: true, stencilFunc: T.NotEqualStencilFunc, stencilZPass: T.ReplaceStencilOp, stencilZFail: T.ReplaceStencilOp }), move: new T.Vector3(...(part.explode || [0, 0, 0])).multiplyScalar(1e3), box: solid.boundingBox.clone(), sphere: new T.Sphere() };
      if (mirrored) { item.move.y *= -1; [item.box.min.y, item.box.max.y] = [-item.box.max.y, -item.box.min.y]; }
      object.userData.item = item;
      this.items.push(item);
    }

    // After a change of what shows, or where: the parts' places, the ground's shadow
    settle() {
      const box = new T.Box3();
      for (const it of this.items) {
        it.group.visible = !this.hidden.has(it.part.group) && !this.hidden.has(it) && (!it.part.state || it.part.state === this.state);
        it.group.position.copy(it.move).multiplyScalar(this.explode);
        it.now = it.box.clone().translate(it.group.position);
        it.now.getBoundingSphere(it.sphere);
        if (it.group.visible) box.union(it.now);
      }
      if (box.isEmpty()) box.set(new T.Vector3(-1, -1, -1), new T.Vector3(1, 1, 1));
      this.box = box;
      this.radius = box.getSize(new T.Vector3()).length() / 2;
      this.shadowDue = true;
      this.cap();
    }

    setSection(section) {
      this.section = section;
      const planes = section ? [this.plane] : null;
      if (section) {
        const n = [0, 0, 0];
        n[section.axis] = section.flip ? 1 : -1;
        this.plane.normal.set(...n);
        this.plane.constant = section.flip ? -section.at : section.at;
      }
      for (const it of this.items) {
        if (!!it.object.material.clippingPlanes === !!section) continue;
        Object.assign(it.object.material, { clippingPlanes: planes, clipShadows: true, needsUpdate: true });
        if (it.lines) Object.assign(it.lines.material, { clippingPlanes: planes, needsUpdate: true });
      }
      Object.assign(this.hint.material, { clippingPlanes: planes, needsUpdate: true });
      this.cap();
    }

    // The faces of the solids that the section plane cuts. Each solid's far sides count up and its near sides down, what is cut off
    // left out: where the sum is not zero the line of sight enters the solid through the plane, and a sheet in the plane shows there
    cap() {
      for (const mesh of this.caps) mesh.removeFromParent();
      this.caps = [];
      if (!this.section) return;
      const { axis, at } = this.section, turn = [[0, Math.PI / 2, 0], [Math.PI / 2, 0, 0], [0, 0, 0]][axis];
      const sides = this.sides = this.sides || [[T.BackSide, T.IncrementWrapStencilOp], [T.FrontSide, T.DecrementWrapStencilOp]].map(([side, op]) => new T.MeshBasicMaterial({
        side, colorWrite: false, depthWrite: false, depthTest: false, stencilWrite: true, stencilFunc: T.AlwaysStencilFunc, stencilZPass: op, clippingPlanes: [this.plane] }));
      this.sheet = this.sheet || new T.PlaneGeometry(1, 1);
      let order = 1;
      for (const it of this.items) {
        if (it.film || !it.group.visible || it.now.min.getComponent(axis) >= at || it.now.max.getComponent(axis) <= at) continue;
        const counted = sides.map(material => new T.Mesh(it.object.geometry, material)), face = new T.Mesh(this.sheet, it.cut), size = it.now.getSize(new T.Vector3());
        it.group.add(...counted);
        face.rotation.set(...turn);
        face.scale.set(...[[size.z, size.y], [size.x, size.z], [size.x, size.y]][axis].map(q => q + 2), 1);
        it.now.getCenter(face.position).setComponent(axis, at);
        this.scene.add(face);
        face.userData.item = it;
        for (const mesh of [...counted, face]) { mesh.renderOrder = order; order += 1e-3; this.caps.push(mesh); }
      }
    }

    // The soft shadow on the ground under the airplane: its parts seen from below, blurred
    makeGround() {
      const size = 1024, target = () => new T.WebGLRenderTarget(size, size, { type: T.HalfFloatType });
      const quad = (fragment, uniforms) => new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ uniforms, depthTest: false, depthWrite: false, vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }', fragmentShader: `varying vec2 vUv; ${fragment}` }));
      const blur = quad('uniform sampler2D map; uniform vec2 step; void main() { float s = 0., w = 0.; for (int k = -9; k <= 9; k++) { float q = exp(-float(k * k) / 32.); s += q * texture2D(map, vUv + float(k) * step).a; w += q; } gl_FragColor = vec4(0., 0., 0., s / w); }', { map: { value: null }, step: { value: new T.Vector2() } });
      const depth = new T.ShaderMaterial({ side: T.DoubleSide, uniforms: { reach: { value: 1 } }, vertexShader: 'varying float h; void main() { vec4 p = modelViewMatrix * vec4(position, 1.); h = -p.z; gl_Position = projectionMatrix * p; }', fragmentShader: 'varying float h; uniform float reach; void main() { gl_FragColor = vec4(0., 0., 0., .15 + .85 * exp(-h / reach)); }' });
      const floor = new T.Mesh(new T.PlaneGeometry(1, 1), new T.MeshBasicMaterial({ color: '#000', transparent: true, opacity: this.dark ? 0.6 : 0.36, depthWrite: false, toneMapped: false }));
      floor.renderOrder = -1;
      this.scene.add(floor);
      return { a: target(), b: target(), blur, depth, floor, camera: new T.OrthographicCamera(-1, 1, 1, -1, 0, 1), scene: new T.Scene().add(blur) };
    }

    drawGround() {
      const { a, b, blur, depth, floor, camera, scene } = this.ground, r = this.renderer;
      const size = this.box.getSize(new T.Vector3()), center = this.box.getCenter(new T.Vector3());
      const half = 0.62 * Math.max(size.x, size.y) + 40, z = this.box.min.z - Math.max(12, 0.022 * this.radius);
      floor.position.set(center.x, center.y, z);
      floor.scale.set(2 * half, 2 * half, 1);
      // Seen from the ground up: the camera's up is the airplane's left, so the picture goes on the floor turned over
      Object.assign(camera, { left: -half, right: half, top: half, bottom: -half, near: 0, far: size.z + 200 });
      camera.position.set(center.x, center.y, z);
      camera.quaternion.setFromAxisAngle(new T.Vector3(1, 0, 0), Math.PI);
      camera.updateProjectionMatrix();
      depth.uniforms.reach.value = Math.max(90, 0.35 * size.z);
      const kept = this.items.filter(it => it.film || it.lines).map(it => [it, it.object.visible]);
      for (const it of this.items) { if (it.lines) it.lines.visible = false; if (it.film) it.object.visible = false; }
      const hinted = this.hint.visible;
      floor.visible = this.hint.visible = false;
      for (const mesh of this.caps) mesh.visible = false;
      this.scene.overrideMaterial = depth;
      const shadows = r.shadowMap.enabled;
      r.shadowMap.enabled = false;
      r.setRenderTarget(a); r.clear(); r.render(this.scene, camera);
      this.scene.overrideMaterial = null;
      for (const spread of [1, 2.2]) {
        blur.material.uniforms.map.value = a.texture; blur.material.uniforms.step.value.set(spread / a.width, 0);
        r.setRenderTarget(b); r.clear(); r.render(scene, camera);
        blur.material.uniforms.map.value = b.texture; blur.material.uniforms.step.value.set(0, spread / a.width);
        r.setRenderTarget(a); r.clear(); r.render(scene, camera);
      }
      r.setRenderTarget(null);
      r.shadowMap.enabled = shadows;
      for (const [it, was] of kept) { if (it.lines) it.lines.visible = true; it.object.visible = was; }
      floor.visible = true;
      this.hint.visible = hinted;
      for (const mesh of this.caps) mesh.visible = true;
      floor.material.map = a.texture;
      a.texture.repeat.set(1, -1); a.texture.offset.set(0, 1);
      floor.material.needsUpdate = true;
      this.shadowDue = false;
    }

    resize(w, h, ratio) {
      this.size = [w, h];
      this.renderer.setPixelRatio(ratio);
      this.renderer.setSize(w, h, false);
    }

    // The camera's axes for its azimuth and elevation [deg]: { back (toward the camera), right, up }
    static axes(az, el) {
      const [c, s, C, S] = [Math.cos(az * DEG), Math.sin(az * DEG), Math.cos(el * DEG), Math.sin(el * DEG)];
      return { back: new T.Vector3(C * c, C * s, S), right: new T.Vector3(-s, c, 0), up: new T.Vector3(-S * c, -S * s, C) };
    }

    // The camera's place that shows all of `boxes` from (az, el): { at, distance, az, el }
    fit(boxes, az, el, margin = 1.1) {
      const { back, right, up } = Stage.axes(az, el), aspect = this.size[0] / this.size[1], corners = [];
      for (const b of boxes) for (const x of [b.min.x, b.max.x]) for (const y of [b.min.y, b.max.y]) for (const z of [b.min.z, b.max.z]) corners.push(new T.Vector3(x, y, z));
      const q = corners.map(p => [p.dot(right), p.dot(up), p.dot(back)]), mid = k => (Math.min(...q.map(p => p[k])) + Math.max(...q.map(p => p[k]))) / 2;
      let [u, v] = [mid(0), mid(1)];
      const w = mid(2);
      let distance = 1;
      for (let k = 0; k < 4; k++) { // The view's middle moves to the middle of what perspective shows
        distance = Math.max(...q.map(p => Math.max(Math.abs(p[0] - u) / aspect, Math.abs(p[1] - v)) * margin / TAN + (this.ortho ? 0 : p[2] - w)), NEAREST);
        if (this.ortho) break;
        const seen = q.map(p => [(p[0] - u) / (distance - p[2] + w), (p[1] - v) / (distance - p[2] + w)]);
        const off = i => (Math.min(...seen.map(p => p[i])) + Math.max(...seen.map(p => p[i]))) / 2 * distance;
        u += off(0); v += off(1);
      }
      return { at: right.clone().multiplyScalar(u).addScaledVector(up, v).addScaledVector(back, w), distance, az, el };
    }

    view(name) {
      const { az, el, place, near, only } = VIEWS[name];
      let boxes = this.items.filter(it => it.group.visible && (!place || it.part.place === place) && (!only || only.test(it.part.name))).map(it => it.now);
      if (near) {
        const root = new T.Box3(new T.Vector3(-1e4, -near, -1e4), new T.Vector3(1e4, near, 1e4));
        boxes = boxes.filter(b => b.intersectsBox(root)).map(b => b.clone().intersect(root)); // (The dihedral lifts a clipped box's outer end: a loose fit)
        for (const b of boxes) b.max.z = Math.min(b.max.z, b.min.z + 30);
      }
      return this.fit(boxes.length ? boxes : [this.box], az, el, near ? 1.02 : 1.1);
    }

    // The camera at `place`, its near and far planes about what there is to see
    aim({ at, distance, az, el }) {
      this.place = { at, distance, az, el };
      const { back, right, up } = Stage.axes(az, el), camera = this.camera = this.ortho ? this.orthographic : this.perspective;
      camera.position.copy(at).addScaledVector(back, distance);
      camera.quaternion.setFromRotationMatrix(new T.Matrix4().makeBasis(right, up, back));
      const aspect = this.size[0] / this.size[1], floor = this.ground.floor;
      let near = Infinity, far = -Infinity;
      const count = (center, radius) => { const d = distance - center.clone().sub(at).dot(back); near = Math.min(near, d - radius); far = Math.max(far, d + radius); };
      for (const it of this.items) if (it.group.visible) count(it.sphere.center, it.sphere.radius);
      count(floor.position, floor.scale.x * 0.71);
      if (this.ortho) {
        const h = distance * TAN;
        Object.assign(camera, { left: -h * aspect, right: h * aspect, top: h, bottom: -h, near: near - 1, far: far + 1 });
      } else Object.assign(camera, { aspect, near: Math.max(near * 0.98, Math.min(0.02 * distance, 0.5)), far: Math.max(far * 1.02, distance) });
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld();
      // The key light over the viewer's left shoulder, its shadow's grid as fine as what is in view allows
      const sun = Stage.axes(az - 38, 52).back, half = Math.min(1.25 * distance * TAN * Math.max(1, aspect), this.radius), s = this.key.shadow;
      const center = half < this.radius ? at : this.box.getCenter(new T.Vector3()), reach = this.radius + at.distanceTo(this.box.getCenter(new T.Vector3()));
      this.key.target.position.copy(center);
      this.key.position.copy(center).addScaledVector(sun, reach + 10);
      Object.assign(s.camera, { left: -half, right: half, top: half, bottom: -half, near: 1, far: 2 * reach + 20 });
      s.camera.updateProjectionMatrix();
      s.normalBias = 2.2 * half / 2048;
      s.bias = -1e-5;
      this.fill.target.position.copy(at);
      this.fill.position.copy(at).addScaledVector(back, 100).addScaledVector(right, 60);
      // The edges of what is small on the screen fade, or the whole airplane would be all lines
      for (const it of this.items) {
        if (!it.lines) continue;
        const d = this.ortho ? distance : Math.max(distance - it.sphere.center.clone().sub(at).dot(back) - it.sphere.radius, 0.3 * distance);
        const px = it.sphere.radius / (d * TAN) * this.size[1] / 2, mm = this.size[1] / 2 / (d * TAN); // Pixels: the part's radius; a millimeter
        const o = it.lit ? 1 : Math.min(1, Math.max(0, (px - 5) / 30)) * Math.min(0.72, 0.16 + 0.12 * mm) * Math.min(1, Math.max(0, ((it.part.thin || 99) * mm - 1.5) / 3));
        it.lines.visible = o > 0.02 && !(this.quick && !it.lit);
        it.lines.material.opacity = o;
      }
    }

    // Where `point` shows in the camera's place `g`: x and y, from -1 to 1, and how far before the camera (orthographic: the view's distance, its scale)
    seen(point, g) {
      const { back, right, up } = Stage.axes(g.az, g.el), off = point.clone().sub(g.at), distance = g.distance - (this.ortho ? 0 : off.dot(back)), h = distance * TAN;
      return { x: off.dot(right) / (h * this.size[0] / this.size[1]), y: off.dot(up) / h, distance };
    }

    // The other way round: the camera's place from (az, el) that shows `point` there
    hold(point, { x, y, distance }, az, el) {
      const { right, up } = Stage.axes(az, el), h = distance * TAN;
      return { at: point.clone().addScaledVector(right, -x * h * this.size[0] / this.size[1]).addScaledVector(up, -y * h), distance, az, el };
    }

    // All that the pointer is over at (x, y): [{ item, point }], from the front to the back, the films last
    through(x, y) {
      const ray = this.ray = this.ray || new T.Raycaster(), cut = this.section && this.plane;
      ray.setFromCamera(new T.Vector2(x, y), this.camera);
      if (this.ortho) ray.ray.origin.addScaledVector(ray.ray.direction, this.camera.near); // From the front of what shows
      const found = [];
      for (const it of this.items) {
        if (!it.group.visible || !ray.ray.intersectsBox(it.now) || (this.others < 0.01 && !this.isWhole(it))) continue;
        const { material } = it.object, { side } = material;
        if (cut) material.side = T.DoubleSide;
        const hit = ray.intersectObject(it.object, false).find(h => !cut || cut.distanceToPoint(h.point) >= 0);
        material.side = side;
        if (!hit) continue;
        // The first of a cut part is its far side: one looks at the face of the cut
        const into = cut && !it.film && hit.face.normal.clone().transformDirection(it.object.matrixWorld).dot(ray.ray.direction) > 0;
        const point = into && ray.ray.intersectPlane(cut, new T.Vector3()) || hit.point;
        found.push({ item: it, point, far: point.distanceTo(ray.ray.origin) + (it.film ? 1e6 : 0) });
      }
      return found.sort((p, q) => p.far - q.far);
    }

    isWhole(item) { return !this.whole || this.others >= THIN || this.whole.has(item); }

    // What one sees at (x, y): the first part, or what shows through those that are faint; a film only if nothing is behind it
    pick(x, y) {
      const all = this.through(x, y);
      return all.find(h => this.isWhole(h.item)) || all[0] || null;
    }

    // The point of `items` nearest to (x, y) on the screen, no farther than `reach` [px]. It is on an edge of a triangle, as every outline is
    nearest(x, y, items, reach = Infinity) {
      const [w, h] = this.size, px = x * w / 2, py = y * h / 2, view = new T.Matrix4().multiplyMatrices(this.camera.projectionMatrix, this.camera.matrixWorldInverse), m = new T.Matrix4();
      const a = new T.Vector3(), b = new T.Vector3(), q = new Float64Array(9);
      let best = reach, point = null;
      for (const it of items) {
        if (!it.group.visible) continue;
        const c = this.seen(it.sphere.center, this.place), r = it.sphere.radius;
        if (c.distance > r && Math.hypot(c.x * w / 2 - px, c.y * h / 2 - py) - 1.5 * r / ((c.distance - r) * TAN) * h / 2 > best) continue;
        const { array } = it.object.geometry.attributes.position, e = m.multiplyMatrices(view, it.object.matrixWorld).elements;
        for (let k = 0; k < array.length; k += 9) {
          for (let i = 0; i < 9; i += 3) {
            const X = array[k + i], Y = array[k + i + 1], Z = array[k + i + 2], W = e[3] * X + e[7] * Y + e[11] * Z + e[15];
            q[i] = (e[0] * X + e[4] * Y + e[8] * Z + e[12]) / W * w / 2 - px; q[i + 1] = (e[1] * X + e[5] * Y + e[9] * Z + e[13]) / W * h / 2 - py; q[i + 2] = W;
          }
          for (let i = 0; i < 9; i += 3) {
            const j = (i + 3) % 9, wa = q[i + 2], wb = q[j + 2];
            if (wa <= 0 || wb <= 0) continue;
            const dx = q[j] - q[i], dy = q[j + 1] - q[i + 1], t = Math.min(1, Math.max(0, -(q[i] * dx + q[i + 1] * dy) / (dx * dx + dy * dy || 1)));
            const X = q[i] + t * dx, Y = q[i + 1] + t * dy, d = Math.hypot(X, Y);
            if (d >= best || Math.abs(X + px) > w / 2 || Math.abs(Y + py) > h / 2) continue;
            a.fromArray(array, k + i).lerp(b.fromArray(array, k + j), t * wa / (wb + t * (wa - wb))).applyMatrix4(it.object.matrixWorld);
            if (this.section && this.plane.distanceToPoint(a) < 0) continue;
            best = d; point = a.clone();
          }
        }
      }
      return point;
    }

    light(item, color) {
      item.lit = !!color;
      item.object.material.emissive.set(color || '#000');
      item.object.material.emissiveIntensity = color ? (item.film ? 0.4 : 0.08) : 0;
      if (item.lines) { item.lines.material.color.set(color || item.tone); item.lines.material.linewidth = color ? 1.8 : 1; }
    }

    // `item`'s edges through all that is before it; of null, none
    reveal(item) {
      const { hint } = this;
      hint.removeFromParent();
      hint.visible = !!(item && item.lines);
      if (hint.visible) { hint.geometry = item.lines.geometry; item.group.add(hint); }
    }

    // With some parts whole and the others faint: two pictures, of all parts as they are and of the whole ones alone, laid over each other.
    // So of the others only what is in front shows, however many lie behind it, and nothing has to be sorted
    draw(place) {
      if (this.shadowDue) this.drawGround();
      this.aim(place);
      const { renderer, scene, camera, whole, others } = this;
      if (!whole || others >= 1) { renderer.render(scene, camera); return; }
      const off = [...this.items.filter(it => it.group.visible && !whole.has(it)).map(it => it.group), ...this.caps.filter(q => q.userData.item && !whole.has(q.userData.item)), this.ground.floor];
      if (others < 0.01) { this.without(off); return; }
      const mix = this.mix = this.mix || this.makeMix(), { width, height } = renderer.domElement, copy = k => renderer.copyFramebufferToTexture(mix.pictures[k].texture);
      for (const q of mix.pictures) { q.setSize(width, height); renderer.initRenderTarget(q); }
      renderer.render(scene, camera); copy(0);
      this.without(off); copy(1);
      mix.sheet.material.uniforms.others.value = others;
      renderer.render(mix.scene, this.orthographic);
    }

    without(off) {
      for (const q of off) q.visible = false;
      this.renderer.render(this.scene, this.camera);
      for (const q of off) q.visible = true;
    }

    makeMix() {
      const pictures = [0, 1].map(() => new T.WebGLRenderTarget(1, 1, { depthBuffer: false }));
      const sheet = new T.Mesh(new T.PlaneGeometry(2, 2), new T.ShaderMaterial({ uniforms: { all: { value: pictures[0].texture }, whole: { value: pictures[1].texture }, others: { value: 1 } }, depthTest: false, depthWrite: false,
        vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = vec4(position.xy, 0., 1.); }',
        fragmentShader: 'varying vec2 vUv; uniform sampler2D all, whole; uniform float others; void main() { gl_FragColor = mix(texture2D(whole, vUv), texture2D(all, vUv), others); }' }));
      sheet.frustumCulled = false;
      return { pictures, sheet, scene: new T.Scene().add(sheet) };
    }

    dispose() {
      this.setSection(null);
      this.scene.traverse(q => { if (q.geometry) q.geometry.dispose(); if (q.material) q.material.dispose(); });
      if (this.mix) { this.mix.pictures.forEach(q => q.dispose()); this.mix.sheet.geometry.dispose(); this.mix.sheet.material.dispose(); }
      this.hint.geometry.dispose(); this.hint.material.dispose();
      this.ground.a.dispose(); this.ground.b.dispose(); this.environment.dispose();
      this.renderer.dispose();
      this.renderer.forceContextLoss();
    }
  }

  ///// The view with its controls

  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  const AXES = [['x', 'fore and aft'], ['y', 'across the span'], ['z', 'up and down']];

  class FeatherViewer {
    constructor(el, mesh, { dark = false, groupNames = {}, partName = n => n, more = () => '' } = {}) {
      this.el = el;
      this.more = more; // (A part of the mesh to what else to say of it, as HTML)
      this.partName = partName;
      const groups = [...new Set(mesh.parts.map(p => p.group))];
      const states = [...new Set(mesh.parts.map(p => p.state).filter(Boolean))], places = new Set(mesh.parts.map(p => p.place));
      const views = Object.entries(VIEWS).filter(([, v]) => !v.still && (!v.place || places.has(v.place)));
      el.classList.add('viewer');
      el.innerHTML = `
        <div class="bar top"><span class="seg" role="group" aria-label="Views">${views.map(([k, v], n) => `<button type="button" data-view="${k}" title="Key ${n + 1}">${v.name}</button>`).join('')}</span>
          <span class="seg" role="group" aria-label="Projection"><button type="button" data-ortho="0" aria-pressed="true" title="Key O">Perspective</button><button type="button" data-ortho="1" aria-pressed="false" title="Key O">Orthographic</button></span>
          <button type="button" data-do="reset" title="Key R">Reset</button><button type="button" data-do="png">Save PNG</button>
          <span class="keep"><button type="button" data-do="fold" aria-expanded="true">Hide controls</button><button type="button" data-do="full" title="Key M">Full screen</button></span></div>
        <div class="stage" tabindex="0" role="application" aria-label="3D model of the airplane"><canvas></canvas>
          <div class="told"><div class="about" hidden><div data-what></div><div class="acts"><label title="How solid the other parts are">Others <input type="range" min="0" max="1" step="0.01" value="1" data-do="others" aria-label="The other parts, from gone to solid"></label><button type="button" data-do="hide" title="Key H">Hide</button></div></div>
            <div class="about over" hidden></div></div><i class="pivot" aria-hidden="true"></i>
          <svg class="triad" viewBox="-44 -44 88 88" aria-hidden="true"></svg><div class="scale" aria-hidden="true"><span></span></div></div>
        <div class="panel"><div class="bar"><label>Explode <input type="range" min="0" max="1" step="0.01" value="0" data-do="explode"></label>
          <label>Section <select data-do="axis"><option value="">none</option>${AXES.map(([a, what], k) => `<option value="${k}">${a}, ${what}</option>`).join('')}</select></label>
          <span data-section hidden><input type="range" min="0" max="1" step="0.0005" value="0.5" data-do="at" aria-label="Where the section is"> <output></output> <button type="button" data-do="flip">Other side</button></span>
          ${states.length > 1 ? `<span>Propeller <span class="seg">${states.map((s, k) => `<button type="button" data-state="${esc(s)}" aria-pressed="${!k}">${esc(s)}</button>`).join('')}</span></span>` : ''}</div>
        <div class="bar groups">${groups.map(g => `<label><input type="checkbox" data-group="${esc(g)}" checked> ${esc(groupNames[g] || g)}</label>`).join('')}<button type="button" data-do="show" hidden>Show the hidden part</button></div>
        <p class="meta">Drag to turn, right-drag or Shift-drag to move, scroll to zoom; on a phone, one finger turns, two move and zoom. Click a part for its card and to fade the others, again for the part behind it; double-click to fill the view with it. Keys: 1–${views.length} views, O projection, E explode, F fill the view, H hide, + and − zoom, arrows turn, R reset, M full screen, Esc back.</p></div>`;
      const $ = q => el.querySelector(q);
      this.stageEl = $('.stage'); this.canvas = $('canvas'); this.about = $('.about'); this.over = $('.over'); this.dot = $('.pivot'); this.triad = $('.triad'); this.scale = $('.scale');
      this.stage = new Stage(mesh, { dark, canvas: this.canvas });
      this.fitted = 'iso';
      this.others = 1; // How opaque all is but the selected part, or what is shown alone
      this.watch = new ResizeObserver(() => this.resized());
      this.watch.observe(this.stageEl);
      this.resized();
      this.bind($);
      el.viewer = this; // For the page to dispose of, and for tests
    }

    resized() {
      const w = this.stageEl.clientWidth, h = this.stageEl.clientHeight;
      if (!w || !h || (this.stage.size[0] === w && this.stage.size[1] === h)) return;
      this.ratio = this.sharp = Math.min(SHARP, Math.max(devicePixelRatio, Math.sqrt(MOST / (w * h))));
      this.stage.resize(w, h, this.ratio);
      if (this.fitted) this.go(this.stage.view(this.fitted), true);
      this.change();
    }

    // Over the whole page with all its controls, and over the whole screen where the browser can (an iPhone's cannot); or back, to the
    // page's place from before, seen as it was left
    full(on) {
      const { el, before } = this, button = el.querySelector('[data-do=full]');
      if (on === !!before) return;
      if (!on && document.fullscreenElement === el) { document.exitFullscreen(); return; } // And then here again, by its event
      this.before = on ? { farther: 1, x: scrollX, y: scrollY } : null;
      el.classList.toggle('full', on);
      button.textContent = on ? 'Close' : 'Full screen';
      button.title = on ? 'Key M or Esc' : 'Key M';
      const [w, h] = this.stage.size;
      this.resized();
      if (on) {
        const [W, H] = this.stage.size;
        this.before.farther = Math.max(1, (w / h) / (W / H)); // As much of the span as before
        if (!this.fitted) this.go({ ...this.goal, distance: this.goal.distance * this.before.farther }, true);
        this.stageEl.focus({ preventScroll: true });
        if (el.requestFullscreen) el.requestFullscreen().then(() => this.before || document.exitFullscreen(), () => { /* Not allowed here: over the page, then */ });
        return;
      }
      if (!this.fitted) this.go({ ...this.goal, distance: this.goal.distance / before.farther }, true);
      scrollTo(before.x, before.y);
      dispatchEvent(new Event('resize')); // For what the page put off meanwhile (explorer/app.js)
    }

    // To a place of the camera, smoothly or at once. `place.about`: the point that turns go about, else what it looks at
    go(place, now = false, slow = true) {
      this.goal = { ...place, at: place.at.clone() };
      if (now || !this.here) this.here = { ...this.goal, at: this.goal.at.clone() };
      const turn = this.goal.az - this.here.az;
      this.goal.az = this.here.az + turn - 360 * Math.round(turn / 360); // The short way round
      this.pace = slow ? 0.13 : 0.055; // [s]
      this.change();
    }

    change() {
      if (!this.frame) this.frame = requestAnimationFrame(t => this.tick(t));
    }

    tick(t) {
      this.frame = 0;
      const { here, goal, stage } = this;
      if (!here || !this.stageEl.clientWidth) return;
      const dt = Math.min((t - (this.last || t)) / 1e3, 0.05) || 1 / 60, k = 1 - Math.exp(-dt / this.pace);
      if (this.exploding != null) {
        const e = this.stage.explode + (this.exploding - this.stage.explode) * k, there = Math.abs(e - this.exploding) < 1e-3;
        this.stage.explode = there ? this.exploding : e;
        if (there) this.exploding = null;
        this.stage.settle();
        if (this.fitted) { const v = this.stage.view(this.fitted); this.goal.at.copy(v.at); this.goal.distance = v.distance; this.goal.about = null; }
      }
      const off = Math.max(here.at.distanceTo(goal.at) / goal.distance, Math.abs(here.distance / goal.distance - 1), Math.abs(here.az - goal.az) / 50, Math.abs(here.el - goal.el) / 50);
      const moving = off > 3e-4;
      if (moving) { // All by one share of the way, so that what a zoom holds under the pointer stays there
        const about = goal.about || goal.at, side = g => { const { right, up, back } = Stage.axes(g.az, g.el), off = g.at.clone().sub(about); return new T.Vector3(off.dot(right), off.dot(up), off.dot(back)); };
        const off = side(here).lerp(side(goal), k); // In the camera's axes: so what it turns about stays where it shows, too
        for (const q of ['distance', 'az', 'el']) here[q] += (goal[q] - here[q]) * k;
        const { right, up, back } = Stage.axes(here.az, here.el);
        here.at.copy(about).addScaledVector(right, off.x).addScaledVector(up, off.y).addScaledVector(back, off.z);
      } else Object.assign(here, { ...goal, at: goal.at.clone() });
      const still = !moving && this.exploding == null && !(this.dragged > 0);
      if (!still && this.last && t - this.last > 1) this.slow = 0.7 * (this.slow || 16) + 0.3 * (t - this.last); // [ms] a frame
      if (still ? this.ratio !== this.sharp : this.slow > 42 && !stage.quick) {
        stage.quick = !still && this.ratio === 1; // Then without the edges
        this.ratio = still ? this.sharp : Math.max(1, this.ratio / 1.5);
        this.slow = 16;
        stage.resize(...stage.size, this.ratio);
      }
      this.last = still ? 0 : t;
      this.stage.draw(here);
      this.overlay();
      this.drawn = (this.drawn || 0) + 1;
      if (this.dragged) this.dragged--;
      if (!still) this.change();
    }

    overlay() {
      const { az, el, distance } = this.here, { right, up, back } = Stage.axes(az, el);
      const arms = [['x', 'aft', '#d8483e'], ['y', 'right', '#3f9b4a'], ['z', 'up', '#3b7ddd']].map(([a, , color], k) => ({ a, color, x: 30 * right.getComponent(k), y: -30 * up.getComponent(k), z: back.getComponent(k) })).sort((p, q) => p.z - q.z);
      this.triad.innerHTML = arms.map(q => `<line x2="${q.x.toFixed(1)}" y2="${q.y.toFixed(1)}" stroke="${q.color}" stroke-width="2.4" stroke-linecap="round"/><text x="${(1.27 * q.x).toFixed(1)}" y="${(1.27 * q.y).toFixed(1)}" fill="${q.color}">${q.a}</text>`).join('');
      const px = this.stage.size[1] / 2 / (distance * TAN), most = 130 / px, ten = 10 ** Math.floor(Math.log10(most)), mm = [5, 2, 1].map(k => k * ten).find(v => v <= most);
      this.scale.style.width = `${(mm * px).toFixed(1)}px`;
      this.scale.firstElementChild.textContent = mm >= 1000 ? `${mm / 1000} m` : `${+mm.toPrecision(1)} mm`;
      if (!this.turned) return;
      const at = this.stage.seen(this.turned, this.here);
      this.dot.style.translate = `${((1 + at.x) / 2 * this.stage.size[0]).toFixed(1)}px ${((1 - at.y) / 2 * this.stage.size[1]).toFixed(1)}px`;
    }

    ///// What the reader does

    bind($) {
      const { el, stageEl, stage } = this;
      const on = (target, types, f, o) => types.split(' ').forEach(type => target.addEventListener(type, f, o));
      const pressed = (name, value) => el.querySelectorAll(`[data-${name}]`).forEach(b => b.setAttribute('aria-pressed', b.dataset[name] === String(value)));
      const say = this.actions = {
        view: name => { this.fitted = name; this.go(stage.view(name)); },
        ortho: v => { stage.ortho = v; pressed('ortho', v ? 1 : 0); this.fitted ? this.go(stage.view(this.fitted), true) : this.change(); },
        explode: v => { $('[data-do=explode]').value = v; this.exploding = v; this.pace = 0.13; this.change(); },
        state: v => { stage.state = v; pressed('state', v); this.settle(); },
        section: () => {
          const axis = $('[data-do=axis]').value, slider = $('[data-do=at]');
          $('[data-section]').hidden = axis === '';
          if (axis === '') stage.setSection(null);
          else {
            const a = +axis, lo = stage.box.min.getComponent(a), hi = stage.box.max.getComponent(a);
            let at = lo + slider.value * (hi - lo);
            if (a === 1 && Math.abs(at) < 0.3) at = this.flip ? 0.3 : -0.3; // Not in the plane that the wing's halves meet in, but through the root ribs
            stage.setSection({ axis: a, at, flip: this.flip });
            $('output').textContent = `${AXES[a][0]} = ${at.toFixed(Math.abs(hi - lo) < 200 ? 1 : 0).replace('-', '−')} mm`;
          }
          this.change();
        },
        hide: () => { if (!this.selected) return; stage.hidden.add(this.selected); this.settle(); stageEl.focus({ preventScroll: true }); },
        show: () => { if (this.alone) { this.select(null); return; } for (const q of [...stage.hidden]) if (q.part) stage.hidden.delete(q); this.settle(); },
        back: () => { // One step at a time
          if (this.selected && this.others < 1) this.fade(1); else if (this.selected || this.alone) this.select(null);
          else if ([...stage.hidden].some(q => q.part)) say.show(); else return false;
          return true;
        },
        focus: item => {
          if (!item) return;
          const { az, el: e } = this.goal, box = item.now.clone(), s = stage.section;
          if (s && s.at > box.min.getComponent(s.axis) && s.at < box.max.getComponent(s.axis)) box[s.flip ? 'min' : 'max'].setComponent(s.axis, s.at); // What the section leaves of it
          this.fitted = null;
          const v = stage.fit([box], az, e, 1.25);
          v.distance = Math.max(v.distance, 25); this.go(v);
        },
        reset: () => { this.select(null); say.show(); stage.hidden.clear(); el.querySelectorAll('[data-group]').forEach(b => (b.checked = true)); $('[data-do=axis]').value = ''; say.section(); say.explode(0); if (stage.states.length) say.state(stage.states[0]); this.settle(); say.view('iso'); },
        png: () => this.save(),
        full: () => this.full(!this.before),
        fold: () => { const folded = el.classList.toggle('folded'), b = $('[data-do=fold]'); b.textContent = folded ? 'Show controls' : 'Hide controls'; b.setAttribute('aria-expanded', !folded); },
        flip: () => { this.flip = !this.flip; say.section(); },
      };
      on(el, 'click', e => {
        const b = e.target.closest('button');
        if (!b) return;
        const q = b.dataset;
        if (q.view) say.view(q.view); else if (q.ortho) say.ortho(q.ortho === '1'); else if (q.state) say.state(q.state); else if (say[q.do]) say[q.do]();
      });
      on($('[data-do=explode]'), 'input', e => { stage.explode = this.exploding = +e.target.value; this.change(); });
      on($('[data-do=axis]'), 'change', e => { // The half toward the viewer goes
        const a = +e.target.value, lo = stage.box.min.getComponent(a), hi = stage.box.max.getComponent(a);
        const seen = this.goal.at.getComponent(a), at = a === 1 && Math.abs(seen) < this.goal.distance * TAN ? 0 : seen; // Through what is looked at, or the airplane's middle if near
        $('[data-do=at]').value = Math.min(0.98, Math.max(0.02, (at - lo) / (hi - lo)));
        this.flip = e.target.value !== '' && Stage.axes(this.goal.az, this.goal.el).back.getComponent(+e.target.value) < 0;
        say.section();
      });
      on($('[data-do=at]'), 'input', say.section);
      el.querySelectorAll('[data-group]').forEach(b => on(b, 'change', () => { stage.hidden[b.checked ? 'delete' : 'add'](b.dataset.group); this.settle(); }));
      on($('[data-do=others]'), 'input', e => this.fade(e.target.value ** 2)); // Squared: the faint ones are what one chooses among

      const where = e => { const r = stageEl.getBoundingClientRect(); return [2 * (e.clientX - r.left) / r.width - 1, 1 - 2 * (e.clientY - r.top) / r.height]; };
      const down = new Map();
      // `grip`: what a drag holds: { how, point }; it takes hold once it has gone `slack` [px] from `from`, a click until then
      let click = false, grip = null, from = null, slack = 0, last = null;
      const middle = () => { const q = [...down.values()], n = q.length, x = q.reduce((s, p) => s + p[0], 0) / n, y = q.reduce((s, p) => s + p[1], 0) / n; return { x, y, d: n > 1 ? Math.hypot(q[0][0] - q[1][0], q[0][1] - q[1][1]) : 1 }; };
      const mine = e => e.target.closest('a, .acts, .about.mine');
      on(stageEl, 'pointerdown', e => {
        if (mine(e)) return;
        stageEl.focus({ preventScroll: true });
        try { stageEl.setPointerCapture(e.pointerId); } catch { /* A pointer already gone */ }
        down.set(e.pointerId, [e.clientX, e.clientY]);
        click = down.size === 1; grip = null; from = middle(); slack = e.pointerType === 'touch' && click ? 8 : 4;
        this.hover(null);
      });
      on(stageEl, 'pointermove', e => {
        if (!down.has(e.pointerId)) {
          if (e.pointerType !== 'mouse' || down.size) return;
          this.near = mine(e) ? null : where(e);
          if (!this.looking) this.looking = requestAnimationFrame(() => { this.looking = 0; if (!this.gone && stage.camera) this.hover(this.near && stage.pick(...this.near)); });
          return;
        }
        down.set(e.pointerId, [e.clientX, e.clientY]);
        const now = middle(), how = down.size > 1 ? 'pinch' : e.shiftKey || e.buttons & 6 ? 'pan' : 'turn';
        if (!grip && Math.hypot(now.x - from.x, now.y - from.y) + Math.abs(now.d - from.d) < slack) return;
        if (!grip || grip.how !== how) { // What is under the pointer now, even in the middle of a motion: that stops
          this.go({ ...this.here, about: this.goal.about || this.goal.at }, true);
          const r = stageEl.getBoundingClientRect(), p = grip ? now : from;
          grip = { how, point: this.find(2 * (p.x - r.left) / r.width - 1, 1 - 2 * (p.y - r.top) / r.height).point };
          from = p; click = false;
          if (how === 'turn') this.mark(grip.point);
        }
        const [w, h] = stage.size, x = 2 * (now.x - from.x) / w, y = -2 * (now.y - from.y) / h, rate = HALF_TURN / Math.min(w, h);
        if (how === 'turn') this.move(grip.point, { az: -rate * (now.x - from.x), el: rate * (now.y - from.y) });
        else this.move(grip.point, { x, y, factor: how === 'pinch' ? from.d / Math.max(now.d, 1) : 1 });
        from = now;
      });
      on(stageEl, 'pointerup pointercancel', e => {
        if (!down.delete(e.pointerId)) return;
        if (e.type === 'pointerup' && click && e.button === 0) {
          const touch = e.pointerType === 'touch', time = performance.now(), again = last && last.goal === this.goal && Math.hypot(e.clientX - last.x, e.clientY - last.y) < (touch ? 20 : 4);
          const twice = again && time - last.time < 350;
          const before = twice ? last.before || this.selected : this.choose(...where(e), again);
          last = twice ? null : { x: e.clientX, y: e.clientY, time, goal: this.goal, before };
          if (twice && before) { this.select(before); say.focus(before); }
        }
        click = false; grip = null; this.mark(null);
        if (down.size) { from = middle(); slack = 16; } // The finger that leaves last does not turn it
      });
      on(stageEl, 'pointerleave', () => { this.near = null; this.hover(null); });
      on(stageEl, 'mousedown', e => mine(e) || e.preventDefault()); // Clicks here select no text of the page
      on(stageEl, 'contextmenu', e => e.preventDefault());
      on(stageEl, 'wheel', e => {
        e.preventDefault();
        const step = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
        this.zoom(Math.exp(Math.max(-240, Math.min(240, step)) * (e.ctrlKey ? 0.01 : 0.0016)), ...where(e));
      }, { passive: false });
      on(stageEl, 'keydown', e => {
        if (e.ctrlKey || e.metaKey || e.altKey || (e.target.type === 'range' && /^(Arrow|Page|Home|End)/.test(e.key))) return;
        const views = [...el.querySelectorAll('[data-view]')], k = e.key.toLowerCase(), arrow = { arrowleft: [1, 0], arrowright: [-1, 0], arrowup: [0, 1], arrowdown: [0, -1] }[k];
        if (views[+k - 1]) say.view(views[+k - 1].dataset.view);
        else if (arrow) e.shiftKey ? this.pan(40 * arrow[0], 40 * arrow[1]) : this.turn(-10 * arrow[0], 10 * arrow[1]);
        else if (k === '+' || k === '=') this.zoom(0.8, 0, 0);
        else if (k === '-' || k === '_') this.zoom(1.25, 0, 0);
        else if (k === 'o') say.ortho(!stage.ortho);
        else if (k === 'e') say.explode(stage.explode > 0.5 ? 0 : 1);
        else if (k === 'f') say.focus(this.selected);
        else if (k === 'h') say.hide();
        else if (k === 'r') say.reset();
        else if (k === 'm') say.full();
        else if (k !== 'escape' || !say.back()) return;
        e.preventDefault();
      });
      const { signal } = this.ended = new AbortController();
      on(document, 'fullscreenchange', () => { if (!document.fullscreenElement) this.full(false); }, { signal });
      on(document, 'keydown', e => { if (e.key === 'Escape' && this.before) { e.preventDefault(); e.stopPropagation(); this.full(false); } }, { signal, capture: true }); // From any control
    }

    // Turned by az and el [deg], the point moved by (x, y) of the screen and brought to `factor` times its distance: all of it about
    // `point`, which else stays where it shows, in both projections
    move(point, { az = 0, el = 0, x = 0, y = 0, factor = 1, about = point }, now = true) {
      const { goal: g, stage } = this, at = stage.seen(point, g), most = 6 * stage.radius;
      const distance = Math.min(Math.max(at.distance * factor, Math.min(NEAREST, at.distance)), Math.max(most, at.distance));
      this.fitted = null;
      if (now) this.dragged = 8; // Frames: between two events of a drag it is not at rest, and not yet drawn sharp
      this.go({ ...stage.hold(point, { x: at.x + x, y: at.y + y, distance }, g.az + az, Math.max(-90, Math.min(90, g.el + el))), about }, now, false);
    }

    // What a motion that begins at (x, y) is about: { point, sure: it is at the pointer, or near it }. Else the selected part, then what it was about
    // before, if that is in view, then what the view looks at
    find(x, y) {
      const { stage, here } = this, about = this.goal.about || this.goal.at;
      stage.aim(here);
      const shows = p => { const q = stage.seen(p, here); return q.distance > 0 && Math.abs(q.x) < 1 && Math.abs(q.y) < 1 ? p : null; };
      const seen = stage.items.filter(it => stage.isWhole(it)), hit = stage.pick(x, y);
      const sure = hit && stage.isWhole(hit.item) ? hit.point : stage.nearest(x, y, seen, REACH);
      if (sure) return { point: sure, sure };
      const chosen = this.selected ? [this.selected] : this.alone || [], box = chosen.reduce((b, it) => b.union(it.now), new T.Box3());
      const own = chosen.length ? shows(box.getCenter(new T.Vector3())) || stage.nearest(x, y, chosen) : null, center = () => stage.pick(0, 0);
      return { point: own || (hit && hit.point) || shows(about) || (center() || {}).point || stage.nearest(0, 0, seen) || here.at.clone() };
    }

    // By the keys: about the selected part, or what the last motion was about
    turn(az, el) {
      const { point } = this.find(9, 9);
      this.mark(point); this.mark(null);
      this.move(point, { az, el }, false);
    }

    pan(dx, dy) { // [px]
      const [w, h] = this.stage.size;
      this.move(this.find(9, 9).point, { x: 2 * dx / w, y: -2 * dy / h }, false);
    }

    // By `factor` of the distance, holding what is under (x, y) where it is on the screen; then turns go about what was zoomed to
    zoom(factor, x, y) {
      const { stage, goal, held } = this, time = performance.now();
      if (!stage.camera) return;
      // One scroll holds one point, or the rounding loses a part's edge from under the pointer
      const found = held && held.x === x && held.y === y && time - held.time < 400 && held.goal === goal ? held.found : this.find(x, y);
      const { distance } = stage.seen(found.point, goal), { right, up, back } = Stage.axes(goal.az, goal.el), h = distance * TAN;
      const at = goal.at.clone().addScaledVector(back, stage.ortho ? found.point.clone().sub(goal.at).dot(back) : goal.distance - distance).addScaledVector(right, x * h * stage.size[0] / stage.size[1]).addScaledVector(up, y * h);
      this.move(at, { factor, about: found.sure || goal.about || goal.at }, false);
      this.held = { x, y, time, found, goal: this.goal };
    }

    // The dot at what the view turns about; of null, it goes
    mark(point) {
      clearTimeout(this.fading);
      if (point) { this.turned = point; this.dot.classList.add('on'); } else this.fading = setTimeout(() => this.dot.classList.remove('on'), 350);
    }

    hover(hit) {
      const item = hit && hit.item;
      if (item === this.hovered) return;
      if (this.hovered && this.hovered !== this.selected) this.stage.light(this.hovered, null);
      this.hovered = item;
      if (item && item !== this.selected) this.stage.light(item, UNDER);
      this.tell();
      this.change();
    }

    // By a click: what one sees there; if it is selected already, or `again` at the same place, the next part behind, and after the last one
    // the first. Returns what was selected, if it went on from there
    choose(x, y, again) {
      const { stage, selected } = this, seen = stage.pick(x, y), all = seen ? stage.through(x, y) : [], k = all.findIndex(h => h.item === selected);
      const deeper = k >= 0 && (again || seen.item === selected);
      this.select(deeper ? all[(k + 1) % all.length].item : seen && seen.item);
      return deeper ? selected : null;
    }

    select(item) {
      if (this.selected) this.stage.light(this.selected, null);
      this.selected = item;
      this.alone = null;
      if (item) this.stage.light(item, CHOSEN);
      this.stage.reveal(item);
      this.fade(item ? this.others : 1);
      this.tell();
    }

    // How opaque all is but what is selected or shown alone: from part to part it stays so, until nothing is
    fade(others) {
      const { stage } = this, whole = this.selected ? [this.selected] : this.alone;
      this.others = others;
      Object.assign(stage, { whole: whole && new Set(whole), others: whole ? others : 1 });
      this.el.querySelector('[data-do=others]').value = Math.sqrt(others);
      this.restore();
      this.change();
    }

    // After a change of what shows
    settle() {
      this.stage.settle();
      if (this.selected && !this.selected.group.visible) this.select(null);
      this.restore();
      this.change();
    }

    // The button that brings back what is hidden or faint
    restore() {
      const n = [...this.stage.hidden].filter(q => q.part).length, b = this.el.querySelector('[data-do=show]');
      b.hidden = !n && !this.alone;
      b.textContent = this.alone ? 'Show all parts alike' : n > 1 ? `Show the ${n} hidden parts` : 'Show the hidden part';
    }

    // Only the parts of the mesh that `is` says yes to, from near, the rest faint; of null, all again
    single(is) {
      const { stage } = this, items = is && stage.items.filter(it => it.group.visible && is(it.part));
      if (!items && !this.alone) return;
      this.select(null);
      if (!items) return;
      this.alone = items;
      this.fade(FAINT);
      this.fitted = null;
      const place = stage.fit(items.map(it => it.now), VIEWS.iso.az, VIEWS.iso.el, 1.3);
      this.go({ ...place, distance: Math.max(place.distance, 50 / TAN) }, true); // (Of a small one, 50 mm round it too)
    }

    // The selected part's card, with what acts on it; else what the part under the pointer is. Beside the card, of that only its name
    tell() {
      const { selected, hovered, about, over } = this, item = selected || hovered;
      const name = it => esc(this.partName(it.part.name)) + (it.part.mirror ? (it.mirrored ? ', left' : ', right') : '');
      about.hidden = !item;
      about.classList.toggle('mine', !!selected);
      over.hidden = !(selected && hovered && hovered !== selected);
      if (!over.hidden) over.innerHTML = name(hovered);
      if (!item || item === this.told && !!selected === this.toldWhole) return;
      [this.told, this.toldWhole] = [item, !!selected];
      const p = item.part;
      const grams = !(p.mass >= 5e-4) ? '' : p.mass < 0.1 ? `${(1e3 * p.mass).toFixed(0)} mg` : `${p.mass.toFixed(2)} g`; // (What another part's weight has in it has none)
      const stock = (p.stock || '').replace(' (settings: notes)', ''), size = p.size && !stock.includes(p.size) ? /^L /.test(p.size) ? `${p.size.slice(2)} mm long` : `${p.size} mm` : '';
      const units = q => esc(q.replace(/m\^2/g, 'm²').replace(/m\^3/g, 'm³').replace(/(\d) x (?=M?\d)/g, '$1 × ')), wide = matchMedia('(min-width: 601px)').matches;
      const facts = [units([stock, size].filter(Boolean).join('; ')), p.row ? `Row ${p.row} of the bill of materials, ${p.count} in all` : ''].filter(Boolean).map(q => `<span>${q}</span>`).join('<br>');
      const what = [/^(bought|motor)$/.test(p.material) ? '' : esc((p.material || '').replace(/_/g, ' ')), grams].filter(Boolean).join(', ');
      about.querySelector('[data-what]').innerHTML = `<b>${name(item)}</b>${what ? `<br>${what}` : ''}<details${wide ? ' open' : ''}><summary>More</summary>${facts}${selected ? this.more(p) : ''}</details>`;
    }

    // The view as it is, on the page's background, as sharp as at rest
    picture(scale = this.sharp) {
      const { stage } = this, [w, h] = stage.size, ratio = this.ratio, out = document.createElement('canvas');
      stage.resize(w, h, scale);
      stage.draw(this.here);
      [out.width, out.height] = [stage.renderer.domElement.width, stage.renderer.domElement.height];
      const c = out.getContext('2d');
      c.fillStyle = getComputedStyle(document.body).backgroundColor;
      c.fillRect(0, 0, out.width, out.height);
      c.drawImage(stage.renderer.domElement, 0, 0);
      stage.resize(w, h, ratio);
      stage.draw(this.here);
      return out;
    }

    save() {
      this.picture().toBlob(blob => {
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = 'feather.png';
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
      });
    }

    dispose() {
      this.gone = true;
      this.ended.abort();
      this.watch.disconnect();
      cancelAnimationFrame(this.frame);
      this.stage.dispose();
    }

    // One small picture after another of a few parts, the rest faint: `picture(is, width, height)` gives a PNG's data URL
    static painter(mesh, dark = false) {
      const stage = new Stage(mesh, { dark, canvas: document.createElement('canvas') });
      return {
        picture(is, width, height) {
          const items = stage.items.filter(it => it.group.visible && is(it.part)), box = new T.Box3();
          for (const it of items) box.union(it.now);
          // From a third of the airplane's length or more, or a small part floats in nothing
          const center = box.getCenter(new T.Vector3()), half = Math.max(box.getSize(new T.Vector3()).length() / 2, 60) / Math.sqrt(3);
          const near = new T.Box3().setFromCenterAndSize(center, new T.Vector3(2 * half, 2 * half, 2 * half));
          Object.assign(stage, { whole: new Set(items), others: FAINT });
          for (const it of stage.items) stage.light(it, items.includes(it) ? CHOSEN : null);
          stage.resize(width, height, 2);
          stage.draw(stage.fit([box.getSize(new T.Vector3()).length() > 200 ? box : near], VIEWS.iso.az, VIEWS.iso.el, 1.15));
          return stage.renderer.domElement.toDataURL('image/png');
        },
        dispose: () => stage.dispose(),
      };
    }

    // {name: a PNG's data URL} of `shots`: { name: { view, width, height, explode, ortho, state, hide: [groups], background } }, transparent
    // without a background
    static stills(mesh, shots, dark = false) {
      const stage = new Stage(mesh, { dark, canvas: document.createElement('canvas') }), out = {};
      for (const [name, q] of Object.entries(shots)) {
        const { width = 1600, height = 1000 } = q;
        Object.assign(stage, { explode: q.explode || 0, ortho: !!q.ortho, state: q.state || stage.states[0], hidden: new Set(q.hide || []) });
        stage.resize(width, height, 2);
        stage.settle();
        stage.draw(stage.view(q.view));
        const c = document.createElement('canvas'), g = c.getContext('2d');
        [c.width, c.height] = [width, height];
        g.imageSmoothingQuality = 'high';
        if (q.background) { g.fillStyle = q.background; g.fillRect(0, 0, width, height); }
        g.drawImage(stage.renderer.domElement, 0, 0, width, height);
        out[name] = c.toDataURL('image/png');
      }
      stage.dispose();
      return out;
    }
  }
  return FeatherViewer;
})();
