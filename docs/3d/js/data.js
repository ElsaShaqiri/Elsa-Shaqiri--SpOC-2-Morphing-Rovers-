// What the viewer shows: data.json, written by scripts/export_viz.py from runs of ESA's own simulator,
// and the viewer's state (which solution and site, the playback position, the camera).
import { clamp, showLoading } from './util.js';

async function load() {
  try {
    const response = await fetch('data.json');
    if (!response.ok) throw new Error(`data.json: HTTP ${response.status}`);
    return await response.json();
  } catch (err) {
    showLoading('Could not read data.json. Open this page through a web server (GitHub Pages, or '
      + '<code>python -m http.server</code> in the docs folder), not as a file.<br><small>' + err.message + '</small>');
    throw err;
  }
}
export const data = await load();

function defaultSite() {   // the site where the final solution gains most over the first one
  if (data.solutions.length < 2) return 0;
  const a = data.solutions[0].runs, b = data.solutions[data.solutions.length - 1].runs;
  let best = 0, gain = -Infinity;
  a.forEach((r, k) => { const g = r.fitness - b[k].fitness; if (r.reached && b[k].reached && g > gain) { gain = g; best = k; } });
  return best;
}

export const state = {
  sol: data.solutions.length - 1,   // the solution shown (the final one first)
  site: defaultSite(),              // one of the 30 scenarios
  ghost: true,                      // also draw the other solution's route
  t: 0, playing: true, speed: 12,   // playback: the step (fractional), on or off, steps per second
  cam: 'follow',
  tour: false,                      // go on to the next site when a route ends
};
const hash = new URLSearchParams(location.hash.slice(1));   // #site=14&sol=2 (counted from 1)
if (hash.has('site')) state.site = clamp(parseInt(hash.get('site'), 10) - 1 || 0, 0, data.scenarios.length - 1);
if (hash.has('sol')) state.sol = clamp(parseInt(hash.get('sol'), 10) - 1 || 0, 0, data.solutions.length - 1);

export const run = () => data.solutions[state.sol].runs[state.site];   // the route on screen
