// The route ribbons: where the rover will drive, where it drove (coloured by the form in use)
// and, thinner and pale blue, the route of the other solution on the same site.
import * as THREE from 'three';
import { FORM_COLORS } from './config.js';
import { data, run, state } from './data.js';
import { scene } from './scene.js';
import { toWorld } from './terrain.js';
import { $ } from './util.js';

$('trailLegend').innerHTML = 'Colour = form: '
  + FORM_COLORS.map((c, k) => `<span><i style="background:#${c.getHexString(THREE.SRGBColorSpace)}"></i>${k + 1}</span>`).join('')
  + (data.solutions.length > 1 ? '<span title="the route of the other solution"><i style="background:#c9d6ff"></i>other</span>' : '');

function ribbon(r, width, lift, colorOf, opacity) {   // a flat strip over the ground along the route r
  const SUB = 3, P = [], n = r.x.length;
  for (let i = 0; i < n - 1; i++) {
    for (let k = 0; k < SUB; k++) {
      const f = k / SUB;
      P.push([r.x[i] + (r.x[i + 1] - r.x[i]) * f, r.y[i] + (r.y[i + 1] - r.y[i]) * f, i + 1]);
    }
  }
  P.push([r.x[n - 1], r.y[n - 1], n - 1]);
  const m = P.length, pos = new Float32Array(m * 6), col = new Float32Array(m * 6), v = new THREE.Vector3();
  for (let j = 0; j < m; j++) {
    const a = P[Math.max(j - 1, 0)], b = P[Math.min(j + 1, m - 1)];
    let dx = b[0] - a[0], dy = b[1] - a[1];
    const L = Math.hypot(dx, dy) || 1; dx /= L; dy /= L;
    const c = colorOf(P[j][2]);
    for (let s = 0; s < 2; s++) {
      const side = s ? 1 : -1;
      toWorld(P[j][0] - side * dy * width / 2, P[j][1] + side * dx * width / 2, lift, v);
      pos.set([v.x, v.y, v.z], (2 * j + s) * 3);
      col.set([c.r, c.g, c.b], (2 * j + s) * 3);
    }
  }
  const index = [];
  for (let j = 0; j < m - 1; j++) index.push(2 * j, 2 * j + 2, 2 * j + 1, 2 * j + 1, 2 * j + 2, 2 * j + 3);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setIndex(index);
  const mesh = new THREE.Mesh(g, new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity, depthWrite: false, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4,
  }));
  mesh.userData.sub = SUB;
  return mesh;
}

const routes = new THREE.Group();
scene.add(routes);
let traveled = null, ghosts = [], routeWidth = 5;   // wider when seen from far above

export function buildRoutes() {
  routes.children.forEach((o) => o.geometry.dispose());
  routes.clear();
  const r = run();
  const white = new THREE.Color('#ffffff'), ghostColor = new THREE.Color('#c9d6ff');
  routes.add(ribbon(r, routeWidth, 1.6, () => white, 0.16));                         // where it will drive
  traveled = ribbon(r, routeWidth, 1.7, (i) => FORM_COLORS[r.form[i]], 0.95);       // where it drove, coloured by form
  routes.add(traveled);
  ghosts = data.solutions.map((s, k) => (k === state.sol ? null : ribbon(s.runs[state.site], routeWidth * 0.6, 1.5, () => ghostColor, 0.5))).filter(Boolean);
  ghosts.forEach((g) => { g.visible = state.ghost; routes.add(g); });
}

export function setRouteWidth(w) {
  if (Math.abs(w - routeWidth) < 0.5) return;
  routeWidth = w;
  buildRoutes();
}

export function showGhosts(on) {
  ghosts.forEach((g) => { g.visible = on; });
}

export function showDriven(t) {   // the coloured ribbon ends where the rover is
  traveled.geometry.setDrawRange(0, Math.floor(t * traveled.userData.sub) * 6);
}
