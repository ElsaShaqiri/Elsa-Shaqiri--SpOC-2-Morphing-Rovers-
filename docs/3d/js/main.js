// 3D viewer for the ESA SpOC-2 Morphing Rovers solution: the rover drives its real routes over Mars.
// The routes in data.json were recorded step by step with ESA's own simulator (scripts/export_viz.py);
// the height maps are loaded at run time from ESA's repository, so nothing of ESA's is copied here.
import * as THREE from 'three';
import { followRover, setCam } from './cameras.js';
import { data, run, state } from './data.js';
import { updateDust } from './dust.js';
import './facts.js';
import { drawForms, showForm } from './forms.js';
import { updateHologram } from './hologram.js';
import { buildMarkers, spinCrystal } from './markers.js';
import { drawMinimap, drawMinimapRover } from './minimap.js';
import { updateMoons } from './moons.js';
import { buildRocks } from './rocks.js';
import { buildRoutes, showDriven, showGhosts } from './routes.js';
import { placeRover, pose } from './rover.js';
import { camera, controls, renderer, scene } from './scene.js';
import { sky, updateSky } from './sky.js';
import { buildTerrain, heightAt, loadHeights, terrain, toMap } from './terrain.js';
import { updateTelemetry } from './telemetry.js';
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
let ready = false, snap = true;   // a site is on screen; place the rover without easing on the next frame
async function selectSite(k) {
  state.site = (k + data.scenarios.length) % data.scenarios.length;
  const sc = data.scenarios[state.site], token = ++loadToken;
  $('scenario').value = state.site;
  [...solutionsBox.children].forEach((b, i) => b.classList.toggle('on', i === state.sol));
  history.replaceState(null, '', `#site=${state.site + 1}&sol=${state.sol + 1}`);
  if (terrain?.map !== sc.map) {
    ready = false;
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
  buildRocks();
  drawForms();
  drawMinimap();
  const r = run();
  $('scrub').max = r.x.length - 1;
  const [text, color] = outcome(r);
  setText('tOutcome', text); $('tOutcome').style.color = color;
  setText('tScore', r.fitness.toFixed(4));
  state.t = 0; snap = true; ready = true;
  setPlaying(true);
  setCam(state.cam === 'orbit' ? 'follow' : state.cam);   // the free view goes back to follow, the others stay
}
$('scenario').onchange = (e) => selectSite(parseInt(e.target.value, 10));
$('prev').onclick = () => selectSite(state.site - 1);
$('next').onclick = () => selectSite(state.site + 1);
$('ghost').onchange = (e) => {
  state.ghost = e.target.checked;
  showGhosts(state.ghost);
  drawMinimap();
};

// ---------------------------------------------------------------- animation
const clock = new THREE.Clock();
let tourTimer = null;
function frame() {
  const dt = Math.min(clock.getDelta(), 0.1), seconds = clock.elapsedTime;
  spinCrystal(seconds);
  if (ready) {
    const r = run(), last = r.x.length - 1;
    if (state.playing) {
      state.t = Math.min(state.t + dt * state.speed, last);
      if (state.t >= last) {
        setPlaying(false);
        if (state.tour) tourTimer = setTimeout(() => selectSite(state.site + 1), 2500);
      }
    }
    const p = pose(r, state.t);
    const moved = placeRover(p, dt, snap);
    updateDust(dt, dt > 0 ? moved / dt : 0);
    updateHologram(p, dt, seconds, snap);
    showForm(p.form);
    showDriven(state.t);
    updateTelemetry(p);
    drawMinimapRover(p);
    setText('stepLabel', `step ${p.k} / ${last}`);
    if (state.playing) $('scrub').value = state.t;
    snap = false;
    followRover();
  }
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

// ---------------------------------------------------------------- playback and camera controls
function setPlaying(on) {
  state.playing = on;
  $('play').textContent = on ? '❚❚' : '▶';
  if (on) {
    clearTimeout(tourTimer);
    if (state.t >= run().x.length - 1) { state.t = 0; snap = true; }   // at the end: play again from the start
  }
}
$('play').onclick = () => setPlaying(!state.playing);
$('restart').onclick = () => { state.t = 0; snap = true; setPlaying(true); };
$('scrub').oninput = (e) => { state.t = parseFloat(e.target.value); setPlaying(false); };
$('speed').onchange = (e) => { state.speed = parseFloat(e.target.value); };
[...$('cams').children].forEach((b) => { b.onclick = () => setCam(b.dataset.cam); });
controls.addEventListener('start', () => { if (state.cam === 'top') setCam('orbit'); });   // dragging frees the top view
$('tour').onchange = (e) => { state.tour = e.target.checked; if (state.tour && !state.playing) selectSite(state.site + 1); };
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'SELECT' || e.target.tagName === 'INPUT') return;
  if (e.code === 'Space') { setPlaying(!state.playing); e.preventDefault(); }
  if (e.code === 'ArrowRight') selectSite(state.site + 1);
  if (e.code === 'ArrowLeft') selectSite(state.site - 1);
});

renderer.setAnimationLoop(frame);
selectSite(state.site);
