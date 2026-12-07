// The lander beside the landing site, and the sample: a glowing crystal with a ring and a beam of light.
import * as THREE from 'three';
import { data } from './data.js';
import { scene } from './scene.js';
import { makeLabel } from './sprites.js';
import { heightAt, toWorld } from './terrain.js';

const markers = new THREE.Group();
scene.add(markers);

export function towardsGoal(sc) {   // unit vector from the landing site to the sample (map coordinates)
  const dx = sc.goal[0] - sc.start[0], dy = sc.goal[1] - sc.start[1], L = Math.hypot(dx, dy) || 1;
  return [dx / L, dy / L];
}

function buildLander() {
  const lander = new THREE.Group();
  const gold = new THREE.MeshStandardMaterial({ color: '#d4a24a', roughness: 0.35, metalness: 0.9 });
  const white = new THREE.MeshStandardMaterial({ color: '#d9d4cc', roughness: 0.6 });
  const body = new THREE.Mesh(new THREE.CylinderGeometry(7, 9, 5, 6), gold); body.position.y = 9;
  const top = new THREE.Mesh(new THREE.CylinderGeometry(5, 7, 2, 6), white); top.position.y = 12.5;
  lander.add(body, top);
  for (let k = 0; k < 4; k++) {     // legs from the rim of the body down to the feet
    const a = k * Math.PI / 2 + Math.PI / 4;
    const hip = new THREE.Vector3(Math.cos(a) * 7.5, 7.5, Math.sin(a) * 7.5);
    const toe = new THREE.Vector3(Math.cos(a) * 12, 0.4, Math.sin(a) * 12);
    const along = toe.clone().sub(hip);
    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.45, along.length(), 6), white);
    leg.position.copy(hip).addScaledVector(along, 0.5);
    leg.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), along.normalize());
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(1.6, 1.8, 0.6, 10), white);
    foot.position.copy(toe);
    lander.add(leg, foot);
  }
  const ramp = new THREE.Mesh(new THREE.BoxGeometry(14, 0.5, 5), white);
  ramp.position.set(12, 3.5, 0); ramp.rotation.z = -0.45;
  lander.add(ramp);
  lander.traverse((o) => { o.castShadow = true; });
  lander.scale.setScalar(0.75);
  return lander;
}

export function buildMarkers(sc) {
  markers.clear();
  const lander = buildLander();
  const [ux, uy] = towardsGoal(sc);               // the lander stands beside the landing site
  const lx = sc.start[0] - ux * 12 + uy * 34, ly = sc.start[1] - uy * 12 - ux * 34;
  toWorld(lx, ly, 0, lander.position);
  lander.position.y = Math.max(...[[8, 8], [8, -8], [-8, 8], [-8, -8]].map(([a, b]) => heightAt(lx + a, ly + b)));   // stand on the highest foot
  lander.rotation.y = Math.atan2(uy, ux);
  const startLabel = makeLabel('Landing site', '#ffcfae');
  toWorld(lx, ly, 16, startLabel.position);

  const crystal = new THREE.Mesh(new THREE.OctahedronGeometry(3.2),
    new THREE.MeshStandardMaterial({ color: '#b8fff0', emissive: '#29d3a4', emissiveIntensity: 1.6, roughness: 0.2 }));
  toWorld(sc.goal[0], sc.goal[1], 7, crystal.position);
  crystal.name = 'crystal';
  const ring = new THREE.Mesh(new THREE.RingGeometry(data.sampleRadius - 0.6, data.sampleRadius + 0.6, 48).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: '#29d3a4', transparent: true, opacity: 0.9, depthWrite: false, side: THREE.DoubleSide }));
  toWorld(sc.goal[0], sc.goal[1], 1.2, ring.position);   // the rover has reached the sample inside this ring
  const beamUp = new THREE.Mesh(new THREE.CylinderGeometry(1.4, 1.4, 700, 12, 1, true),
    new THREE.MeshBasicMaterial({ color: '#29d3a4', transparent: true, opacity: 0.22, depthWrite: false, blending: THREE.AdditiveBlending }));
  toWorld(sc.goal[0], sc.goal[1], 350, beamUp.position);
  const goalLabel = makeLabel('Sample', '#9ff5d8');
  toWorld(sc.goal[0], sc.goal[1], 24, goalLabel.position);
  markers.add(lander, startLabel, crystal, ring, beamUp, goalLabel);
}

export function spinCrystal(seconds) {
  const crystal = markers.getObjectByName('crystal');
  if (crystal) crystal.rotation.y = seconds * 0.8;
}
