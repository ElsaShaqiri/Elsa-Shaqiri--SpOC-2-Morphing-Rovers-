// The mini-map: the whole height map in shaded relief, with both routes and the rover on it.
import * as THREE from 'three';
import { FORM_COLORS, PALETTE } from './config.js';
import { data, run, state } from './data.js';
import { heightAt, terrain } from './terrain.js';
import { $, clamp } from './util.js';

const MM_WIDTH = 190;   // CSS pixels
const toSRGB = (v) => Math.round(255 * clamp(v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055, 0, 1));
const mmPoint = (x, y, c) => [x / terrain.W * c.width, (terrain.H - y) / terrain.H * c.height];
const hex = (color) => '#' + color.getHexString(THREE.SRGBColorSpace);

export function drawMinimap() {   // once per site: the relief, the routes, the landing site and the sample
  const base = $('mmBase'), top = $('mmTop'), ratio = Math.min(devicePixelRatio, 2);
  const w = MM_WIDTH, h = Math.round(MM_WIDTH * terrain.H / terrain.W);
  for (const c of [base, top]) { c.width = w * ratio; c.height = h * ratio; c.style.width = `${w}px`; c.style.height = `${h}px`; }
  $('mmBox').style.height = `${h}px`;
  const ctx = base.getContext('2d'), img = ctx.createImageData(base.width, base.height), col = new THREE.Color();
  const { lo, hi, W, H } = terrain, d = 6;
  for (let py = 0; py < base.height; py++) {
    for (let px = 0; px < base.width; px++) {    // shaded relief, lit from the west like the 3D scene
      const x = (px + 0.5) / base.width * W, y = H - (py + 0.5) / base.height * H, z = heightAt(x, y);
      const gx = (heightAt(x + d, y) - heightAt(x - d, y)) / (2 * d), gy = (heightAt(x, y + d) - heightAt(x, y - d)) / (2 * d);
      const shade = clamp(0.9 - 2.2 * gx + 0.8 * gy, 0.3, 1.4);
      const u = clamp((z - lo) / (hi - lo), 0, 1) * (PALETTE.length - 1), m = Math.min(Math.floor(u), PALETTE.length - 2);
      col.copy(PALETTE[m]).lerp(PALETTE[m + 1], u - m).multiplyScalar(shade * 1.25);
      img.data.set([toSRGB(col.r), toSRGB(col.g), toSRGB(col.b), 255], (py * base.width + px) * 4);
    }
  }
  ctx.putImageData(img, 0, 0);
  const line = (r, style, width) => {
    ctx.beginPath();
    r.x.forEach((x, i) => ctx[i ? 'lineTo' : 'moveTo'](...mmPoint(x, r.y[i], base)));
    ctx.strokeStyle = style; ctx.lineWidth = width * ratio; ctx.stroke();
  };
  data.solutions.forEach((sol, k) => { if (k !== state.sol && state.ghost) line(sol.runs[state.site], 'rgba(201,214,255,0.9)', 1.2); });
  line(run(), 'rgba(255,255,255,0.45)', 1.6);
  const sc = data.scenarios[state.site];
  for (const [pt, colour] of [[sc.start, '#ffb98a'], [sc.goal, '#29d3a4']]) {
    ctx.beginPath(); ctx.arc(...mmPoint(pt[0], pt[1], base), 3.2 * ratio, 0, Math.PI * 2);
    ctx.fillStyle = colour; ctx.fill(); ctx.lineWidth = ratio; ctx.strokeStyle = '#120806'; ctx.stroke();
  }
  $('mmLabel').textContent = `Map ${sc.map + 1} · site ${sc.scenario + 1}`;
}

export function drawMinimapRover(p) {   // every frame: the driven part, coloured by form, and the rover with its heading
  const c = $('mmTop'), ctx = c.getContext('2d'), r = run(), ratio = c.width / MM_WIDTH;
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.lineWidth = 2.2 * ratio; ctx.lineCap = 'round';
  for (let i = 1; i <= Math.min(Math.floor(state.t), r.x.length - 1); i++) {
    ctx.beginPath(); ctx.moveTo(...mmPoint(r.x[i - 1], r.y[i - 1], c)); ctx.lineTo(...mmPoint(r.x[i], r.y[i], c));
    ctx.strokeStyle = hex(FORM_COLORS[r.form[i]]); ctx.stroke();
  }
  const [x, y] = mmPoint(p.x, p.y, c), th = THREE.MathUtils.degToRad(p.heading);
  ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + Math.cos(th) * 9 * ratio, y - Math.sin(th) * 9 * ratio);
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5 * ratio; ctx.stroke();
  ctx.beginPath(); ctx.arc(x, y, 3.6 * ratio, 0, Math.PI * 2);
  ctx.fillStyle = hex(FORM_COLORS[p.form]); ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.2 * ratio; ctx.stroke();
}
