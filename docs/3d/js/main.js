// 3D viewer for the ESA SpOC-2 Morphing Rovers solution: the rover drives its real routes over Mars.
// The routes in data.json were recorded step by step with ESA's own simulator (scripts/export_viz.py);
// the height maps are loaded at run time from ESA's repository, so nothing of ESA's is copied here.
import * as THREE from 'three';
import { setCam } from './cameras.js';
import { data, run, state } from './data.js';
import { buildMarkers, spinCrystal } from './markers.js';
import { updateMoons } from './moons.js';
import { buildRoutes, showGhosts } from './routes.js';
import { camera, controls, renderer, scene } from './scene.js';
import { sky, updateSky } from './sky.js';
import { buildTerrain, heightAt, loadHeights, terrain, toMap } from './terrain.js';
import { $, setText, showLoading } from './util.js';

showLoading('');   // data.json is in

// ---------------------------------------------------------------- panel: solutions and landing sites
const solutionsBox = $('solutions');
data.solutions.forEach((s, k) => {
  const b = document.createElement('button');
  b.title = s.label;
  b.innerHTML = `${s.label.split(/[:(]/)[0].trim()}<small>score ${s.fitness.toFixed(4)} · ${s.reached}/30 reached</small>`;
  b.onclick = () => { state.sol = k; selectSite(state.site); };
  solutionsBox.appendChild(b);
});
data.scenarios.forEach((sc, k) => {
  const o = document.createElement('option');
  o.value = k;
  o.textContent = `Map ${sc.map + 1} · site ${sc.scenario + 1}`;
  $('scenario').appendChild(o);
});

function outcome(r) {
  const n = r.x.length - 1;
  if (r.reached) return [`sample reached, step ${n}`, 'var(--ok)'];
  return [n >= 500 ? 'time ran out (500 steps)' : `left the map at step ${n}`, 'var(--bad)'];
}

// ---------------------------------------------------------------- selecting a site or a solution
let loadToken = 0;
async function selectSite(k) {
  state.site = (k + data.scenarios.length) % data.scenarios.length;
  const sc = data.scenarios[state.site], token = ++loadToken;
  $('scenario').value = state.site;
  [...solutionsBox.children].forEach((b, i) => b.classList.toggle('on', i === state.sol));
  history.replaceState(null, '', `#site=${state.site + 1}&sol=${state.sol + 1}`);
  if (terrain?.map !== sc.map) {
    showLoading(`Loading Mars height map ${sc.map + 1} from ESA's repository…`);
    try {
      const T = await loadHeights(sc.map);
      if (token !== loadToken) return;   // another site was picked meanwhile
      buildTerrain(T);
    } catch (err) {
      showLoading(`Could not load the height map from ESA's repository.<br><small>${err.message}</small>`);
      return;
    }
    showLoading('');
  }
  buildMarkers(sc);
  buildRoutes();
  const r = run();
  const [text, color] = outcome(r);
  setText('tOutcome', text); $('tOutcome').style.color = color;
  setText('tScore', r.fitness.toFixed(4));
  setCam('top');
}
$('scenario').onchange = (e) => selectSite(parseInt(e.target.value, 10));
$('prev').onclick = () => selectSite(state.site - 1);
$('next').onclick = () => selectSite(state.site + 1);
$('ghost').onchange = (e) => {
  state.ghost = e.target.checked;
  showGhosts(state.ghost);
};

// ---------------------------------------------------------------- animation
const clock = new THREE.Clock();
function frame() {
  const seconds = clock.getElapsedTime();
  spinCrystal(seconds);
  controls.update();
  if (terrain) {   // keep the camera above the ground
    const [mx, my] = toMap(camera.position);
    camera.position.y = Math.max(camera.position.y, heightAt(mx, my) + 4);
  }
  // thinner haze when the camera is far out (top view of a long route), so the terrain stays visible
  scene.fog.density = 0.00022 * Math.min(1, 1400 / camera.position.distanceTo(controls.target));
  updateSky();
  updateMoons(seconds);
  renderer.clear();
  renderer.render(sky, camera);
  renderer.clearDepth();
  renderer.render(scene, camera);
}

renderer.setAnimationLoop(frame);
selectSite(state.site);
