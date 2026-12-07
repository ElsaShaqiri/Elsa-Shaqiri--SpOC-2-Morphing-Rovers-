// The rover: a six-wheeled model that drives the recorded route, tilted to the ground under it.
import * as THREE from 'three';
import { FORM_COLORS, ROVER_SCALE, SUN_DIR } from './config.js';
import { scene, sun } from './scene.js';
import { heightAt, toWorld } from './terrain.js';

function buildRover() {
  const g = new THREE.Group();
  const white = new THREE.MeshStandardMaterial({ color: '#e9e4da', roughness: 0.55, metalness: 0.25 });
  const dark = new THREE.MeshStandardMaterial({ color: '#2b2b30', roughness: 0.8, metalness: 0.3 });
  const deck = new THREE.MeshStandardMaterial({ color: '#1c2f5e', roughness: 0.3, metalness: 0.6, emissive: '#0a1430', emissiveIntensity: 0.5 });
  const gold = new THREE.MeshStandardMaterial({ color: '#d4a24a', roughness: 0.35, metalness: 0.9 });
  const glow = new THREE.MeshStandardMaterial({ color: '#ffffff', emissive: FORM_COLORS[0], emissiveIntensity: 1.8, roughness: 0.4 });
  const add = (geo, mat, x, y, z) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = true; g.add(m); return m; };
  add(new THREE.BoxGeometry(12, 3.6, 7.5), white, 0, 6.2, 0);          // body
  add(new THREE.BoxGeometry(12.4, 0.5, 8.2), gold, 0, 4.3, 0);           // gold foil underneath
  add(new THREE.BoxGeometry(15, 0.4, 10.5), deck, -0.6, 8.3, 0);         // solar panels
  add(new THREE.CylinderGeometry(0.35, 0.45, 7, 10), white, 4.6, 11.8, -2.6);   // mast
  add(new THREE.BoxGeometry(1.8, 1.4, 3.4), white, 4.9, 15.8, -2.6);    // camera head
  for (const z of [-3.5, -1.7]) add(new THREE.CylinderGeometry(0.42, 0.42, 0.4, 12).rotateZ(Math.PI / 2), dark, 5.85, 15.9, z);
  const dish = add(new THREE.CylinderGeometry(2.0, 0.6, 0.5, 20), white, -3.6, 10.2, 2.8);
  dish.rotation.set(0.5, 0, 0.4);
  add(new THREE.CylinderGeometry(0.08, 0.08, 6, 6), dark, -5.5, 11.5, -3.2);    // whip antenna
  const wheelGeo = new THREE.CylinderGeometry(2.1, 2.1, 1.7, 20).rotateX(Math.PI / 2);
  const treadGeo = new THREE.BoxGeometry(0.5, 0.3, 1.75);
  const rimGeo = new THREE.TorusGeometry(2.1, 0.28, 8, 24);
  const wheels = [];
  for (const x of [-5.6, 0, 5.6]) {
    for (const z of [-5.2, 5.2]) {
      const w = add(wheelGeo, dark, x, 2.1, z);
      for (let k = 0; k < 10; k++) {            // treads, so the turning shows
        const t = new THREE.Mesh(treadGeo, white);
        const a = k / 10 * Math.PI * 2;
        t.position.set(Math.cos(a) * 2.15, Math.sin(a) * 2.15, 0);
        t.rotation.z = a;
        w.add(t);
      }
      add(rimGeo, glow, x, 2.1, z + Math.sign(z) * 0.9);
      wheels.push(w);
    }
    for (const z of [-5.2, 5.2]) add(new THREE.BoxGeometry(0.5, 2.2, 0.5), white, x, 3.2, z);
  }
  for (const z of [-5.2, 5.2]) add(new THREE.BoxGeometry(12, 0.6, 0.6), white, 0, 4.2, z);   // rocker-bogie beams
  const rtg = add(new THREE.CylinderGeometry(1.25, 1.25, 4.4, 14), dark, -7.4, 7.6, 0);      // nuclear power source at the back
  rtg.rotation.z = 0.95;
  for (let k = 0; k < 8; k++) {                                                              // its cooling fins
    const a = k / 8 * Math.PI * 2, fin = new THREE.Mesh(new THREE.BoxGeometry(0.9, 4.0, 0.14), dark);
    fin.position.set(Math.cos(a) * 1.55, 0, Math.sin(a) * 1.55);
    fin.rotation.y = -a;
    rtg.add(fin);
  }
  add(new THREE.BoxGeometry(0.7, 0.7, 6.4), white, 6.7, 5.3, 0);                            // robotic arm, folded in front
  add(new THREE.BoxGeometry(3.4, 0.6, 0.6), white, 7.5, 5.3, 2.9);
  add(new THREE.CylinderGeometry(1.0, 1.0, 1.3, 12), gold, 9.1, 5.3, 2.9);                   // its tool turret
  g.scale.setScalar(ROVER_SCALE);
  g.userData = { glow, wheels };
  return g;
}
export const rover = buildRover();
scene.add(rover);

export function pose(r, t) {   // where the rover is at the fractional step t of route r
  const last = r.x.length - 1, i = Math.min(Math.floor(t), last), j = Math.min(i + 1, last), f = t - i;
  let dh = r.heading[j] - r.heading[i];
  dh = ((dh % 360) + 540) % 360 - 180;
  const k = Math.min(Math.round(t), last);
  return {
    x: r.x[i] + (r.x[j] - r.x[i]) * f, y: r.y[i] + (r.y[j] - r.y[i]) * f,
    heading: r.heading[i] + dh * f, form: r.form[k], speed: r.speed[k], k,
  };
}

const MAX_TILT = 0.38;   // radians: the drawing tilts at most 22 degrees
const basis = new THREE.Matrix4(), qTarget = new THREE.Quaternion();
const vF = new THREE.Vector3(), vN = new THREE.Vector3(), vS = new THREE.Vector3(), before = new THREE.Vector3();
export function placeRover(p, dt, snap) {   // returns the distance driven since the last frame
  const th = THREE.MathUtils.degToRad(p.heading);
  before.copy(rover.position);
  toWorld(p.x, p.y, 0, rover.position);
  const e = 4;   // ground normal (world z points to map south, so d/dz = -d/dy)
  vN.set(-(heightAt(p.x + e, p.y) - heightAt(p.x - e, p.y)) / (2 * e), 1, (heightAt(p.x, p.y + e) - heightAt(p.x, p.y - e)) / (2 * e)).normalize();
  if (Math.acos(vN.y) > MAX_TILT) {
    const flatLen = Math.hypot(vN.x, vN.z);
    vN.set(vN.x / flatLen * Math.sin(MAX_TILT), Math.cos(MAX_TILT), vN.z / flatLen * Math.sin(MAX_TILT));
  }
  vF.set(Math.cos(th), 0, -Math.sin(th));
  vF.addScaledVector(vN, -vF.dot(vN)).normalize();
  vS.crossVectors(vF, vN);
  qTarget.setFromRotationMatrix(basis.makeBasis(vF, vN, vS));
  if (snap) rover.quaternion.copy(qTarget); else rover.quaternion.slerp(qTarget, 1 - Math.exp(-dt * 10));
  const moved = snap ? 0 : before.distanceTo(rover.position);
  for (const w of rover.userData.wheels) w.rotation.z -= moved / (2.1 * ROVER_SCALE);
  rover.userData.glow.emissive.copy(FORM_COLORS[p.form]);   // the wheel rims glow in the colour of the form in use
  sun.position.copy(rover.position).addScaledVector(SUN_DIR, 900);   // the shadow box follows the rover
  sun.target.position.copy(rover.position);
  return moved;
}
