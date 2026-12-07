// Textures drawn on a canvas: soft dots (stars, Earth, dust) and text labels that always face the camera.
import * as THREE from 'three';

export function dotTexture(inner, outer) {
  const c = document.createElement('canvas');
  c.width = c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0, inner); g.addColorStop(0.25, outer); g.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = g; ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function makeLabel(text, color = '#f3e6dc', height = 0.032) {
  const c = document.createElement('canvas'), ctx = c.getContext('2d');
  const font = '600 40px system-ui, -apple-system, "Segoe UI", sans-serif';
  ctx.font = font;
  c.width = Math.ceil(ctx.measureText(text).width) + 36; c.height = 64;
  ctx.font = font;
  ctx.fillStyle = 'rgba(15, 8, 6, 0.72)';
  ctx.beginPath(); ctx.roundRect(0, 4, c.width, 56, 14); ctx.fill();
  ctx.fillStyle = color; ctx.textBaseline = 'middle'; ctx.fillText(text, 18, 33);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthTest: false, depthWrite: false, sizeAttenuation: false }));
  s.scale.set(height * c.width / 64, height, 1);   // the same size on screen at any distance
  s.center.set(0.5, -0.3);
  s.renderOrder = 20;
  return s;
}
