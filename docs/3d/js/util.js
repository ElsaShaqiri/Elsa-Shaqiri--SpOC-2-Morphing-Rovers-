// Small helpers shared by the viewer's modules.

export const $ = (id) => document.getElementById(id);
export const clamp = (v, a, b) => Math.min(Math.max(v, a), b);


export function showLoading(text) { $('loadingText').innerHTML = text; $('loading').classList.toggle('hidden', !text); }
export function setText(id, text) { const el = $(id); if (el.textContent !== text) el.textContent = text; }
