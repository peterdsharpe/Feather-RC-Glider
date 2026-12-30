// What explorer/viewer.js uses of three.js. After a change here, or for a newer three.js, in an empty folder:
//   npm install three@0.188.0 esbuild@0.28.2
//   NODE_PATH=node_modules npx esbuild <repo>/explorer/vendor/three-entry.js --bundle --minify --format=iife --global-name=THREE \
//     --target=es2022 --legal-comments=none --banner:js="/* three.js r188, MIT License: see explorer/vendor/three-LICENSE.txt */" \
//     --outfile=<repo>/explorer/vendor/three.min.js
export {
  AlwaysStencilFunc, AmbientLight, BufferAttribute, BufferGeometry, Color, DecrementWrapStencilOp, DirectionalLight, DoubleSide, FrontSide, BackSide, Group, HalfFloatType, IncrementWrapStencilOp, Matrix4, Mesh, MeshBasicMaterial, MeshPhysicalMaterial, NeutralToneMapping,
  NotEqualStencilFunc, OrthographicCamera, PCFShadowMap, PerspectiveCamera, Plane, PlaneGeometry, PMREMGenerator, Raycaster, ReplaceStencilOp, Scene, ShaderMaterial, Sphere, Box3, Vector2, Vector3,
  WebGLRenderer, WebGLRenderTarget,
} from 'three';
export { LineSegments2 } from 'three/examples/jsm/lines/LineSegments2.js';
export { LineSegmentsGeometry } from 'three/examples/jsm/lines/LineSegmentsGeometry.js';
export { LineMaterial } from 'three/examples/jsm/lines/LineMaterial.js';
export { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
