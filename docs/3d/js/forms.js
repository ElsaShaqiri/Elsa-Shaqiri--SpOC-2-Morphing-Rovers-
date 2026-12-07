// The four forms of the solution: their 11 x 11 masks drawn in the panel, the form in use highlighted.
import * as THREE from 'three';
import { FORM_COLORS } from './config.js';
import { data, state } from './data.js';
import { $ } from './util.js';

const forms = $('forms');
for (let k = 0; k < 4; k++) {
  const fig = document.createElement('figure');
  fig.style.color = '#' + FORM_COLORS[k].getHexString(THREE.SRGBColorSpace);
  fig.innerHTML = `<canvas width="11" height="11"></canvas>Form ${k + 1}`;
  forms.appendChild(fig);
}

export function maskRange() {   // one colour scale for all four masks of the solution
  const all = data.solutions[state.sol].forms.flat();
  return [Math.min(...all), Math.max(...all)];
}

export function drawForms() {
  const [lo, hi] = maskRange();
  data.solutions[state.sol].forms.forEach((mask, k) => {
    const ctx = forms.children[k].querySelector('canvas').getContext('2d');
    const img = ctx.createImageData(11, 11), c = new THREE.Color();
    mask.forEach((v, i) => {
      c.setRGB(0.06, 0.03, 0.02).lerp(FORM_COLORS[k], (v - lo) / (hi - lo));
      const rgb = c.getStyle(THREE.SRGBColorSpace).match(/\d+/g).map(Number);
      img.data.set([rgb[0], rgb[1], rgb[2], 255], i * 4);
    });
    ctx.putImageData(img, 0, 0);
  });
}

export function showForm(k) {
  [...forms.children].forEach((f, i) => f.classList.toggle('on', i === k));
}
