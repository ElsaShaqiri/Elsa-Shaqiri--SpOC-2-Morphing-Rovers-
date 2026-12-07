// Boulders scattered along the routes, never on them: decoration only (the simulator knows nothing of them).
import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { EDGE } from './config.js';
import { data, state } from './data.js';
import { scene } from './scene.js';
import { terrain, toWorld } from './terrain.js';
import { mulberry32 } from './util.js';

const rockGeo = (() => {   // a squashed, irregular dodecahedron
  let g = new THREE.DodecahedronGeometry(1, 1);
  g.deleteAttribute('normal'); g.deleteAttribute('uv');
  g = mergeVertices(g);
  const p = g.attributes.position, rnd = mulberry32(5), v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).multiplyScalar(0.75 + 0.45 * rnd());
    v.y *= 0.65;
    p.setXYZ(i, v.x, v.y, v.z);
  }
  g.computeVertexNormals();
  return g;
})();
const rockMat = new THREE.MeshStandardMaterial({ color: '#ffffff', roughness: 0.95, flatShading: true });
const ROCK_COLORS = ['#3b2016', '#5a3020', '#7a4630', '#4a2a1e'].map((c) => new THREE.Color(c));
const N = 2200, CLEAR = 12;   // at most N rocks, none closer than CLEAR px to a route
let rocks = null;

export function buildRocks() {
  if (rocks) { scene.remove(rocks); rocks.dispose(); }
  const pts = data.solutions.flatMap((s) => { const r = s.runs[state.site]; return r.x.map((x, i) => [x, r.y[i]]); });
  const cell = 16, grid = new Map(), key = (x, y) => `${Math.floor(x / cell)},${Math.floor(y / cell)}`;
  for (const q of pts) { const k = key(...q); if (!grid.has(k)) grid.set(k, []); grid.get(k).push(q); }
  const nearRoute = (x, y) => {
    for (let a = -1; a <= 1; a++) {
      for (let b = -1; b <= 1; b++) {
        for (const q of grid.get(`${Math.floor(x / cell) + a},${Math.floor(y / cell) + b}`) || []) {
          if (Math.hypot(q[0] - x, q[1] - y) < CLEAR) return true;
        }
      }
    }
    return false;
  };
  const rnd = mulberry32(1000 + state.site), m = new THREE.Matrix4(), q = new THREE.Quaternion();
  const e = new THREE.Euler(), sc = new THREE.Vector3(), at = new THREE.Vector3(), c = new THREE.Color();
  rocks = new THREE.InstancedMesh(rockGeo, rockMat, N);
  let n = 0;
  for (let tries = 0; n < N && tries < N * 4; tries++) {
    const base = pts[Math.floor(rnd() * pts.length)], ang = rnd() * Math.PI * 2, d = 10 + rnd() ** 1.6 * 260;
    const x = base[0] + Math.cos(ang) * d, y = base[1] + Math.sin(ang) * d;
    if (x < EDGE || y < EDGE || x > terrain.W - EDGE || y > terrain.H - EDGE || nearRoute(x, y)) continue;
    const size = 0.5 + 3.4 * rnd() ** 3;
    toWorld(x, y, -0.3 * size, at);
    q.setFromEuler(e.set((rnd() - 0.5) * 0.5, rnd() * Math.PI * 2, (rnd() - 0.5) * 0.5));
    sc.set(size * (0.8 + 0.5 * rnd()), size * (0.6 + 0.6 * rnd()), size * (0.8 + 0.5 * rnd()));
    rocks.setMatrixAt(n, m.compose(at, q, sc));
    rocks.setColorAt(n, c.copy(ROCK_COLORS[Math.floor(rnd() * ROCK_COLORS.length)]).multiplyScalar(0.8 + 0.4 * rnd()));
    n++;
  }
  rocks.count = n;
  rocks.castShadow = rocks.receiveShadow = true;
  scene.add(rocks);
}
