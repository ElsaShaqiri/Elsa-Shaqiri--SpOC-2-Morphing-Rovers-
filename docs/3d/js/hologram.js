// A hologram above the rover: the 11 x 11 mask of the form in use as bars, morphing when the rover
// switches forms, a ring pulse at every switch, and a beacon in the form's colour that shows from far away.
import * as THREE from 'three';
import { FORM_COLORS } from './config.js';
import { data, state } from './data.js';
import { maskRange } from './forms.js';
import { rover } from './rover.js';
import { scene } from './scene.js';
import { dotTexture } from './sprites.js';
import { toWorld } from './terrain.js';

const CELL = 1.6;
const holo = new THREE.Group();
const bars = new THREE.InstancedMesh(new THREE.BoxGeometry(CELL * 0.85, 1, CELL * 0.85).translate(0, 0.5, 0),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.8, depthWrite: false }), 121);
bars.frustumCulled = false;
const plate = new THREE.Mesh(new THREE.PlaneGeometry(11 * CELL + 0.5, 11 * CELL + 0.5).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide }));
const plateEdge = new THREE.LineSegments(new THREE.EdgesGeometry(plate.geometry), new THREE.LineBasicMaterial({ transparent: true, opacity: 0.7 }));
const beam = new THREE.Mesh(new THREE.ConeGeometry(12.8, 13, 4, 1, true).rotateY(Math.PI / 4).rotateX(Math.PI).translate(0, -6.5, 0),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.08, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending }));
holo.add(bars, plate, plateEdge, beam);
scene.add(holo);
const barNow = new Float32Array(121).fill(1), barTarget = new Float32Array(121).fill(1), barShade = new Float32Array(121);

const pulse = new THREE.Mesh(new THREE.RingGeometry(0.8, 1, 48).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ transparent: true, opacity: 0, depthWrite: false, side: THREE.DoubleSide }));
pulse.userData.age = 9;
scene.add(pulse);

const beacon = new THREE.Sprite(new THREE.SpriteMaterial({ map: dotTexture('#ffffff', '#ffffff'), sizeAttenuation: false, depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending }));
beacon.scale.setScalar(0.03);
beacon.renderOrder = 15;
scene.add(beacon);

let lastForm = -1;
const m4 = new THREE.Matrix4(), noTurn = new THREE.Quaternion(), at = new THREE.Vector3(), size = new THREE.Vector3();
const c = new THREE.Color(), DIM = new THREE.Color('#1a0d08');
export function updateHologram(p, dt, seconds, snap) {
  const color = FORM_COLORS[p.form];
  beacon.material.color.copy(color);
  toWorld(p.x, p.y, 38, beacon.position);
  if (p.form !== lastForm || snap) {   // a new form (or a new site): new bar heights
    const [lo, hi] = maskRange();
    data.solutions[state.sol].forms[p.form].forEach((v, i) => {
      barShade[i] = (v - lo) / (hi - lo);
      barTarget[i] = 0.3 + 5.5 * barShade[i];
    });
    if (snap) barNow.set(barTarget);
    else if (lastForm >= 0) { pulse.userData.age = 0; pulse.material.color.copy(color); }
    lastForm = p.form;
    for (const m of [plate.material, plateEdge.material, beam.material]) m.color.copy(color);
  }
  const ease = snap ? 1 : 1 - Math.exp(-dt * 9);
  for (let i = 0; i < 121; i++) {
    barNow[i] += (barTarget[i] - barNow[i]) * ease;
    const row = Math.floor(i / 11), col = i % 11;   // row 0 = ahead of the rover
    bars.setMatrixAt(i, m4.compose(at.set((5 - row) * CELL, 0, (col - 5) * CELL), noTurn, size.set(1, barNow[i], 1)));
    bars.setColorAt(i, c.copy(DIM).lerp(color, 0.25 + 0.75 * barShade[i]));
  }
  bars.instanceMatrix.needsUpdate = true;
  bars.instanceColor.needsUpdate = true;
  holo.position.copy(rover.position).y += 34 + Math.sin(seconds * 2) * 0.6;
  holo.rotation.y = THREE.MathUtils.degToRad(p.heading);

  pulse.userData.age += dt;
  const a = pulse.userData.age;
  pulse.visible = a < 0.9;
  if (pulse.visible) {
    pulse.position.copy(rover.position).y += 1.5;
    pulse.scale.setScalar(4 + a * 45);
    pulse.material.opacity = 0.9 * (1 - a / 0.9);
  }
}
