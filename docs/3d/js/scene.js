// Renderer, camera, orbit controls and the lights of the terrain scene.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { HORIZON, SUN_DIR } from './config.js';
import { $ } from './util.js';

export const renderer = new THREE.WebGLRenderer({ canvas: $('scene'), antialias: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.15;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.autoClear = false;

export const camera = new THREE.PerspectiveCamera(50, 1, 0.5, 20000);
export const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.75;     // the camera may look up at the sky (it never goes under the ground)
controls.minDistance = 12;
controls.maxDistance = 7000;

export const scene = new THREE.Scene();      // terrain and everything on it
scene.fog = new THREE.FogExp2(HORIZON, 0.00022);
export const sun = new THREE.DirectionalLight('#ffd6b8', 2.6);
sun.position.copy(SUN_DIR).multiplyScalar(900);
sun.castShadow = true;   // in a 280-unit box that follows the rover (rover.js)
sun.shadow.mapSize.set(2048, 2048);
Object.assign(sun.shadow.camera, { left: -140, right: 140, top: 140, bottom: -140, near: 10, far: 1800 });
sun.shadow.bias = -0.0004;
sun.shadow.normalBias = 0.6;
scene.add(sun, sun.target, new THREE.HemisphereLight('#d79a78', '#2b130b', 0.9));

function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();
