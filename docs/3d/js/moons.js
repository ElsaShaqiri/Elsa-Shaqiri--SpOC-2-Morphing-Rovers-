// Phobos and Deimos crossing the sky, and the Earth as an evening star above the sunset.
import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { SUN_DIR } from './config.js';
import { sky, skyGroup } from './sky.js';
import { dotTexture, makeLabel } from './sprites.js';
import { mulberry32, randomDir } from './util.js';

const skySun = new THREE.DirectionalLight('#ffe2cc', 2.4);   // lights the moons from the Sun's side
skySun.position.copy(SUN_DIR);
sky.add(skySun, new THREE.AmbientLight('#402018', 0.25));

function moonGeometry(seed, craters, scale) {   // a lumpy, cratered potato
  let g = new THREE.IcosahedronGeometry(1, 5);
  g.deleteAttribute('normal'); g.deleteAttribute('uv');
  g = mergeVertices(g);
  const rnd = mulberry32(seed), p = g.attributes.position, v = new THREE.Vector3();
  const pits = Array.from({ length: craters }, () => [randomDir(rnd), 0.12 + 0.35 * rnd(), 0.03 + 0.07 * rnd()]);
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    let r = 1 + 0.07 * Math.sin(3.1 * v.x + 1.3) * Math.sin(2.3 * v.y + 0.4) + 0.04 * Math.sin(5.7 * v.z);
    for (const [c, rho, depth] of pits) {
      const d = v.distanceTo(c);
      if (d < rho) r -= depth * (1 - (d / rho) ** 2);
      else if (d < rho * 1.3) r += depth * 0.35 * (1 - (d - rho) / (0.3 * rho));
    }
    v.multiplyScalar(r).multiply(scale);
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return g;
}

const moonMat = new THREE.MeshStandardMaterial({ color: '#7d6a5c', roughness: 1, metalness: 0 });
const moons = [
  // name, mesh, size, peak elevation, period of the drawing (s), direction (+1: rises in the west), phase
  { name: 'Phobos', mesh: new THREE.Mesh(moonGeometry(3, 14, new THREE.Vector3(1.35, 1.05, 0.9)), moonMat), size: 5.5, elev: 0.75, period: 160, dir: 1, phase: 1.1 },
  { name: 'Deimos', mesh: new THREE.Mesh(moonGeometry(9, 8, new THREE.Vector3(1.2, 1.0, 0.95)), moonMat), size: 2.2, elev: 0.95, period: 900, dir: -1, phase: 2.0 },
];
for (const m of moons) {
  m.mesh.scale.setScalar(m.size);
  m.label = makeLabel(m.name, '#e8d6c8', 0.026);
  skyGroup.add(m.mesh, m.label);
}
const earth = new THREE.Sprite(new THREE.SpriteMaterial({ map: dotTexture('#ffffff', '#7fb2ff'), sizeAttenuation: false, depthWrite: false, blending: THREE.AdditiveBlending }));
const earthDir = new THREE.Vector3(-0.86, 0.42, 0.02).normalize();   // above the sunset
earth.position.copy(earthDir).multiplyScalar(800);
earth.scale.setScalar(0.022);
const earthLabel = makeLabel('Earth', '#a9cbff', 0.026);
earthLabel.position.copy(earth.position);
skyGroup.add(earth, earthLabel);

export function updateMoons(seconds) {
  for (const m of moons) {   // an arc across the southern sky (+z is south)
    const th = (seconds / m.period * Math.PI * 2 + m.phase) % (Math.PI * 2);
    const d = new THREE.Vector3(-m.dir * Math.cos(th), Math.sin(th) * Math.sin(m.elev), Math.sin(th) * Math.cos(m.elev));
    m.mesh.position.copy(d).multiplyScalar(600);
    m.mesh.rotation.y = th * 0.5;
    m.label.position.copy(m.mesh.position);
    m.mesh.visible = m.label.visible = d.y > -0.02;
  }
}
