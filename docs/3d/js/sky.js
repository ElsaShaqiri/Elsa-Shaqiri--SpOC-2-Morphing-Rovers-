// The Martian dusk sky: a gradient dome with the Sun's blue halo, stars and the Milky Way.
// It is a scene of its own, centred on the camera and drawn first, so it always stays behind the terrain.
import * as THREE from 'three';
import { HALO, HORIZON, SUN_DIR, ZENITH } from './config.js';
import { camera } from './scene.js';
import { dotTexture } from './sprites.js';
import { clamp, mulberry32, randomDir, smoothstep } from './util.js';

export const sky = new THREE.Scene();
export const skyGroup = new THREE.Group();
sky.add(skyGroup);

skyGroup.add(new THREE.Mesh(new THREE.SphereGeometry(1000, 48, 24), new THREE.ShaderMaterial({
  uniforms: { sunDir: { value: SUN_DIR }, zenith: { value: ZENITH }, horizon: { value: HORIZON }, halo: { value: HALO } },
  vertexShader: 'varying vec3 vDir; void main() { vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: `
    uniform vec3 sunDir, zenith, horizon, halo;
    varying vec3 vDir;
    void main() {
      vec3 d = normalize(vDir);
      vec3 col = mix(horizon, zenith, pow(clamp(d.y, 0.0, 1.0), 0.45));
      float s = max(dot(d, sunDir), 0.0);
      col += halo * (pow(s, 10.0) * 0.8 + pow(s, 90.0) * 1.6);
      col += vec3(1.0, 0.97, 0.92) * smoothstep(0.99975, 0.9999, s) * 6.0;
      if (d.y < 0.0) col = mix(horizon, horizon * 0.35, clamp(-d.y * 6.0, 0.0, 1.0));
      gl_FragColor = vec4(col, 1.0);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  side: THREE.BackSide, depthWrite: false,
})));

{ // stars, with a Milky Way band, fading towards the bright horizon and the Sun
  const rnd = mulberry32(7), pos = [], col = [];
  const pole = new THREE.Vector3(0.35, 0.55, 0.76).normalize();
  const tints = [[1, 1, 1], [0.78, 0.86, 1], [1, 0.88, 0.72]];
  for (let i = 0; i < 9000; i++) {
    const v = randomDir(rnd);
    const band = i >= 3500;
    if (band) v.addScaledVector(pole, -v.dot(pole) * (0.82 + 0.15 * rnd())).normalize();
    let b = band ? 0.08 + 0.3 * rnd() : 0.12 + 0.88 * rnd() ** 3;
    b *= smoothstep(-0.02, 0.3, v.y) * clamp((1 - v.dot(SUN_DIR)) / 0.7, 0, 1);
    const tint = tints[Math.floor(rnd() * 3)];
    pos.push(v.x * 900, v.y * 900, v.z * 900);
    col.push(tint[0] * b, tint[1] * b, tint[2] * b);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  skyGroup.add(new THREE.Points(g, new THREE.PointsMaterial({
    size: 3.2, sizeAttenuation: false, vertexColors: true, map: dotTexture('#ffffff', 'rgba(255,255,255,0.5)'),
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
  })));
}

export function updateSky() {   // the sky is infinitely far away: it moves with the camera
  skyGroup.position.copy(camera.position);
}
