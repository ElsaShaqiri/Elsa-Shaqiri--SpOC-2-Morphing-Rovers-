// Small helpers shared by the viewer's modules.

export const $ = (id) => document.getElementById(id);
export const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
export const smoothstep = (a, b, v) => { const t = clamp((v - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

export function mulberry32(a) {   // small seeded random generator: the same stars, grain and rocks on every visit
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function showLoading(text) { $('loadingText').innerHTML = text; $('loading').classList.toggle('hidden', !text); }
export function setText(id, text) { const el = $(id); if (el.textContent !== text) el.textContent = text; }
