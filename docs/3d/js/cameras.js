// Camera views: the whole route from above (top), free orbit, behind the rover (follow) and the Martian sky.
import * as THREE from 'three';
import { SUN_DIR } from './config.js';
import { data, run, state } from './data.js';
import { towardsGoal } from './markers.js';
import { pose, rover } from './rover.js';
import { setRouteWidth } from './routes.js';
import { camera, controls } from './scene.js';
import { heightAt, terrain, toMap, toWorld } from './terrain.js';
import { $ } from './util.js';

const prevRover = new THREE.Vector3(), tmp = new THREE.Vector3();

function viewFromAbove() {   // the whole route and the sample, centred in the part of the screen the panel leaves free
  const r = run(), sc = data.scenarios[state.site];
  const xs = [...r.x, sc.goal[0]], ys = [...r.y, sc.goal[1]];
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const span = Math.max(x1 - x0, (y1 - y0) * camera.aspect, 300);
  const c = toWorld((x0 + x1) / 2, (y0 + y1) / 2);
  const panel = $('panel').getBoundingClientRect();
  const shift = innerWidth > 760 ? (panel.right / 2) / innerWidth * span * 1.6 : 0;
  controls.target.set(c.x - shift, c.y, c.z);
  camera.position.set(c.x - shift, c.y + span * 1.25, c.z + span * 0.35);
  setRouteWidth(Math.max(5, span / 110));   // wider ribbons, so they stay visible from far above
}

function viewFromBehind() {   // behind the rover, looking along its heading (towards the sample before it starts)
  setRouteWidth(5);
  const p = pose(run(), state.t), at = toWorld(p.x, p.y, 8);
  const th = THREE.MathUtils.degToRad(p.heading);
  const [ux, uy] = state.t < 1 ? towardsGoal(data.scenarios[state.site]) : [Math.cos(th), Math.sin(th)];
  controls.target.copy(at);
  camera.position.set(at.x - ux * 125, at.y + 55, at.z + uy * 125);
}

function viewSky() {   // stand next to the rover and look up at the dusk sky: the Sun, Earth and the moons
  setRouteWidth(5);
  const p = pose(run(), state.t), at = toWorld(p.x, p.y, 8);
  const look = new THREE.Vector3(SUN_DIR.x, 0, SUN_DIR.z).normalize().multiplyScalar(Math.cos(0.42));
  look.y = Math.sin(0.42);
  look.applyAxisAngle(new THREE.Vector3(0, 1, 0), 0.18);
  const flat = new THREE.Vector3(look.x, 0, look.z).normalize();
  camera.position.copy(at).addScaledVector(flat, -40).addScaledVector(new THREE.Vector3(-flat.z, 0, flat.x), 30);
  const ground = heightAt(...toMap(camera.position));
  for (const lift of [7, 15, 30, 60, 120, 240, 480]) {   // a few metres off the ground, higher if a hill blocks the view
    camera.position.y = ground + lift;
    let clear = true;
    for (let d = 10; d < 2500 && clear; d += 15) {
      tmp.copy(camera.position).addScaledVector(look, d);
      clear = tmp.y > heightAt(...toMap(tmp));
    }
    if (clear) break;
  }
  controls.target.copy(camera.position).addScaledVector(look, 14);
}

export function setCam(mode) {
  state.cam = mode;
  [...$('cams').children].forEach((b) => b.classList.toggle('on', b.dataset.cam === mode));
  $('minimap').style.visibility = mode === 'top' ? 'hidden' : '';   // the top view already shows the whole route
  if (!terrain) return;
  if (mode === 'top') viewFromAbove();
  if (mode === 'follow') viewFromBehind();
  if (mode === 'sky') viewSky();
  const p = pose(run(), state.t);
  toWorld(p.x, p.y, 0, rover.position);   // so the follow camera does not jump on the next frame
  prevRover.copy(rover.position);
}

export function followRover() {   // the follow camera moves with the rover; the others stay put
  if (state.cam === 'follow') {
    tmp.subVectors(rover.position, prevRover);
    camera.position.add(tmp);
    controls.target.add(tmp);
  }
  prevRover.copy(rover.position);
}
