// Dust kicked up by the wheels, in proportion to the speed: 300 particles, recycled.
import * as THREE from 'three';
import { rover } from './rover.js';
import { scene } from './scene.js';
import { dotTexture } from './sprites.js';

const DUST = 300, DUST_LIFE = 1.8;   // particles, seconds
const dustPos = new Float32Array(DUST * 3), dustCol = new Float32Array(DUST * 4), dustVel = new Float32Array(DUST * 3);
const dustAge = new Float32Array(DUST).fill(DUST_LIFE);
const dustGeo = new THREE.BufferGeometry();
dustGeo.setAttribute('position', new THREE.BufferAttribute(dustPos, 3));
dustGeo.setAttribute('color', new THREE.BufferAttribute(dustCol, 4));
const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({
  size: 7, map: dotTexture('rgba(255,255,255,1)', 'rgba(255,255,255,0.45)'), vertexColors: true,
  transparent: true, depthWrite: false,
}));
dust.frustumCulled = false;
scene.add(dust);
const DUST_COLOR = new THREE.Color('#c98a62');
const WHEEL_SPOTS = [-5.6, 0, 5.6].flatMap((x) => [-5.2, 5.2].map((z) => new THREE.Vector3(x, 0.4, z)));
const spot = new THREE.Vector3();
let dustNext = 0, dustDue = 0;

export function updateDust(dt, speed) {
  rover.updateMatrixWorld();
  dustDue += Math.min(speed * 1.6, 160) * dt;
  while (dustDue >= 1) {   // new particles at random wheels
    dustDue -= 1;
    const i = dustNext; dustNext = (dustNext + 1) % DUST;
    rover.localToWorld(spot.copy(WHEEL_SPOTS[Math.floor(Math.random() * WHEEL_SPOTS.length)]));
    dustPos.set([spot.x, spot.y, spot.z], 3 * i);
    dustVel.set([(Math.random() - 0.5) * 6, 3 + Math.random() * 5, (Math.random() - 0.5) * 6], 3 * i);
    dustAge[i] = 0;
  }
  for (let i = 0; i < DUST; i++) {   // rise, slow down and fade
    if (dustAge[i] >= DUST_LIFE) { dustCol[4 * i + 3] = 0; continue; }
    dustAge[i] += dt;
    for (let a = 0; a < 3; a++) { dustPos[3 * i + a] += dustVel[3 * i + a] * dt; dustVel[3 * i + a] *= 1 - 1.2 * dt; }
    const life = dustAge[i] / DUST_LIFE;
    dustCol.set([DUST_COLOR.r, DUST_COLOR.g, DUST_COLOR.b, 0.5 * (1 - life) * Math.min(1, life * 8)], 4 * i);
  }
  dustGeo.attributes.position.needsUpdate = true;
  dustGeo.attributes.color.needsUpdate = true;
}
