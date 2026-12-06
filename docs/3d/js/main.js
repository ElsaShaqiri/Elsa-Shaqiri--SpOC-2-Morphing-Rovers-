// 3D viewer for the ESA SpOC-2 Morphing Rovers solution: the rover drives its real routes over Mars.
// The routes in data.json were recorded step by step with ESA's own simulator (scripts/export_viz.py);
// the height maps are loaded at run time from ESA's repository, so nothing of ESA's is copied here.
import { data, run, state } from './data.js';
import { $, setText, showLoading } from './util.js';

showLoading('');   // data.json is in

// ---------------------------------------------------------------- panel: solutions and landing sites
const solutionsBox = $('solutions');
data.solutions.forEach((s, k) => {
  const b = document.createElement('button');
  b.title = s.label;
  b.innerHTML = `${s.label.split(/[:(]/)[0].trim()}<small>score ${s.fitness.toFixed(4)} · ${s.reached}/30 reached</small>`;
  b.onclick = () => { state.sol = k; selectSite(state.site); };
  solutionsBox.appendChild(b);
});
data.scenarios.forEach((sc, k) => {
  const o = document.createElement('option');
  o.value = k;
  o.textContent = `Map ${sc.map + 1} · site ${sc.scenario + 1}`;
  $('scenario').appendChild(o);
});

function outcome(r) {
  const n = r.x.length - 1;
  if (r.reached) return [`sample reached, step ${n}`, 'var(--ok)'];
  return [n >= 500 ? 'time ran out (500 steps)' : `left the map at step ${n}`, 'var(--bad)'];
}

// ---------------------------------------------------------------- selecting a site or a solution
function selectSite(k) {
  state.site = (k + data.scenarios.length) % data.scenarios.length;
  $('scenario').value = state.site;
  [...solutionsBox.children].forEach((b, i) => b.classList.toggle('on', i === state.sol));
  history.replaceState(null, '', `#site=${state.site + 1}&sol=${state.sol + 1}`);
  const r = run();
  const [text, color] = outcome(r);
  setText('tOutcome', text); $('tOutcome').style.color = color;
  setText('tScore', r.fitness.toFixed(4));
}
$('scenario').onchange = (e) => selectSite(parseInt(e.target.value, 10));
$('prev').onclick = () => selectSite(state.site - 1);
$('next').onclick = () => selectSite(state.site + 1);

selectSite(state.site);
