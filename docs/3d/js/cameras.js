// Camera views: the whole route from above (top), free orbit, behind the rover (follow) and the Martian sky.
import { data, run, state } from './data.js';
import { setRouteWidth } from './routes.js';
import { camera, controls } from './scene.js';
import { terrain, toWorld } from './terrain.js';
import { $ } from './util.js';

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

export function setCam(mode) {
  state.cam = mode;
  if (!terrain) return;
  if (mode === 'top') viewFromAbove();
}
