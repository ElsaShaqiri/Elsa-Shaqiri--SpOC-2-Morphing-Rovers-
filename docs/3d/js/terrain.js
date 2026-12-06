// The terrain: ESA's height maps, loaded at run time from ESA's repository and turned into a shaded mesh.
import * as THREE from 'three';
import { EDGE, EXAG, PALETTE, STEP } from './config.js';
import { data } from './data.js';
import { renderer, scene } from './scene.js';
import { clamp, mulberry32, smoothstep } from './util.js';

const heightCache = new Map();
export let terrain = null;     // { map, W, H, gw, gh, h (world heights), lo, hi, mesh }

export async function loadHeights(mapIndex) {
  if (heightCache.has(mapIndex)) return heightCache.get(mapIndex);
  const info = data.maps[mapIndex];
  const url = data.mapBase + info.file;
  const img = await new Promise((resolve, reject) => {
    const im = new Image();
    im.crossOrigin = 'anonymous';
    im.onload = () => resolve(im);
    im.onerror = () => reject(new Error('could not load ' + url));
    im.src = url;
  });
  const W = img.naturalWidth, H = img.naturalHeight;
  if (W !== info.width || H !== info.height) console.warn(`map ${mapIndex + 1}: image ${W}x${H}, simulator ${info.width}x${info.height}`);
  const c = document.createElement('canvas');
  c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, W, H).data;
  const gw = Math.floor((W - 1) / STEP) + 1, gh = Math.floor((H - 1) / STEP) + 1;
  const h = new Float32Array(gw * gh);
  let lo = Infinity, hi = -Infinity;
  for (let j = 0; j < gh; j++) {
    for (let i = 0; i < gw; i++) {   // red channel, averaged over 5 x 5 px (the simulator blurs it too)
      const cx = i * STEP, cy = j * STEP;
      let sum = 0, n = 0;
      for (let dy = -2; dy <= 2; dy++) {
        const y = cy + dy; if (y < 0 || y >= H) continue;
        for (let dx = -2; dx <= 2; dx++) {
          const x = cx + dx; if (x < 0 || x >= W) continue;
          sum += px[(y * W + x) * 4]; n++;
        }
      }
      const v = sum / n * EXAG;
      h[j * gw + i] = v; lo = Math.min(lo, v); hi = Math.max(hi, v);
    }
  }
  for (let j = 0; j < gh; j++) {
    for (let i = 0; i < gw; i++) {
      const edge = Math.min(i * STEP, j * STEP, W - 1 - i * STEP, H - 1 - j * STEP);
      const k = j * gw + i;
      h[k] = lo + (h[k] - lo) * smoothstep(0, EDGE, edge);
    }
  }
  const result = { map: mapIndex, W, H, gw, gh, h, lo, hi };
  heightCache.set(mapIndex, result);
  return result;
}

export function heightAt(x, y) {     // map coordinates (x right, y up) -> world height
  const T = terrain;
  const gx = clamp(x / STEP, 0, T.gw - 1.001), gy = clamp((T.H - y) / STEP, 0, T.gh - 1.001);
  const i = Math.floor(gx), j = Math.floor(gy), fx = gx - i, fy = gy - j, k = j * T.gw + i;
  const a = T.h[k], b = T.h[k + 1], c = T.h[k + T.gw], d = T.h[k + T.gw + 1];
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy;
}
export const toWorld = (x, y, lift = 0, out = new THREE.Vector3()) => out.set(x - terrain.W / 2, heightAt(x, y) + lift, terrain.H / 2 - y);
export const toMap = (v) => [v.x + terrain.W / 2, terrain.H / 2 - v.z];

function grainTexture() {   // tileable value noise with pebbles: surface grain for close-up views
  const N = 256, c = document.createElement('canvas');
  c.width = c.height = N;
  const ctx = c.getContext('2d'), img = ctx.createImageData(N, N), rnd = mulberry32(11);
  const octaves = [[8, 0.45], [16, 0.25], [32, 0.18], [64, 0.12]];
  const lattice = octaves.map(([n]) => Float32Array.from({ length: n * n }, () => rnd()));
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      let v = 0;
      octaves.forEach(([n, w], o) => {
        const fx = x / N * n, fy = y / N * n, i = Math.floor(fx), j = Math.floor(fy);
        const sx = smoothstep(0, 1, fx - i), sy = smoothstep(0, 1, fy - j), L = lattice[o];
        const at = (a, b) => L[(b % n) * n + (a % n)];
        v += w * ((at(i, j) * (1 - sx) + at(i + 1, j) * sx) * (1 - sy) + (at(i, j + 1) * (1 - sx) + at(i + 1, j + 1) * sx) * sy);
      });
      const b = clamp(0.86 + 0.5 * (v - 0.5), 0, 1) * 255;
      img.data.set([b, b, b, 255], (y * N + x) * 4);
    }
  }
  for (let k = 0; k < 450; k++) {   // pebbles
    const x = Math.floor(rnd() * N), y = Math.floor(rnd() * N), r = 1 + Math.floor(rnd() * 2), d = 0.72 + 0.18 * rnd();
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        if (dx * dx + dy * dy > r * r) continue;
        const i = (((y + dy + N) % N) * N + ((x + dx + N) % N)) * 4;
        for (let ch = 0; ch < 3; ch++) img.data[i + ch] *= d;
      }
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return tex;
}
const grain = grainTexture();
const terrainMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.95, metalness: 0, map: grain, bumpMap: grain, bumpScale: 1.2 });
const ROCK = new THREE.Color('#3a1d12');
const plain = new THREE.Mesh(new THREE.PlaneGeometry(60000, 60000).rotateX(-Math.PI / 2),   // flat ground around the map
  new THREE.MeshStandardMaterial({ color: PALETTE[1].clone().multiplyScalar(0.9), roughness: 1 }));
plain.receiveShadow = true;
scene.add(plain);

export function buildTerrain(T) {
  if (terrain?.mesh) { scene.remove(terrain.mesh); terrain.mesh.geometry.dispose(); }
  const { W, H, gw, gh, h, lo, hi } = T;
  const pos = new Float32Array(gw * gh * 3), col = new Float32Array(gw * gh * 3), uv = new Float32Array(gw * gh * 2), c = new THREE.Color();
  for (let j = 0; j < gh; j++) {
    for (let i = 0; i < gw; i++) {
      const k = j * gw + i;
      pos[3 * k] = i * STEP - W / 2; pos[3 * k + 1] = h[k]; pos[3 * k + 2] = j * STEP - H / 2;
      uv[2 * k] = i * STEP / 60; uv[2 * k + 1] = j * STEP / 60;   // one grain tile per 60 px
      const u = clamp((h[k] - lo) / (hi - lo), 0, 1) * (PALETTE.length - 1), m = Math.min(Math.floor(u), PALETTE.length - 2);
      c.copy(PALETTE[m]).lerp(PALETTE[m + 1], u - m);
      const noise = Math.sin(i * 12.9898 + j * 78.233) * 43758.5453;
      c.multiplyScalar(0.9 + 0.18 * (noise - Math.floor(noise)));
      col[3 * k] = c.r; col[3 * k + 1] = c.g; col[3 * k + 2] = c.b;
    }
  }
  const index = new Uint32Array((gw - 1) * (gh - 1) * 6);
  let n = 0;
  for (let j = 0; j < gh - 1; j++) {
    for (let i = 0; i < gw - 1; i++) {
      const a = j * gw + i, b = a + 1, cc = a + gw, d = cc + 1;
      index[n++] = a; index[n++] = cc; index[n++] = b;
      index[n++] = b; index[n++] = cc; index[n++] = d;
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  g.setIndex(new THREE.BufferAttribute(index, 1));
  g.computeVertexNormals();
  const normal = g.attributes.normal;
  for (let k = 0; k < gw * gh; k++) {   // steep slopes show darker bare rock, flat ground keeps its dust
    const rock = smoothstep(0.95, 0.7, normal.getY(k)) * 0.75;
    c.fromArray(col, 3 * k).lerp(ROCK, rock).toArray(col, 3 * k);
  }
  const mesh = new THREE.Mesh(g, terrainMat);
  mesh.receiveShadow = mesh.castShadow = true;
  scene.add(mesh);
  plain.position.y = lo - 0.5;
  terrain = { ...T, mesh };
}
