// "Mars notes": short facts about Mars and its sky, a new one every 15 seconds.
import { $, setText } from './util.js';

const FACTS = [
  'A radio command needs between about 3 and 22 minutes to reach Mars, depending on where the two planets are. That is why a rover has to steer itself, which is exactly what the network in this challenge does.',
  'A day on Mars, a <b>sol</b>, lasts 24 h 39 min, only about 40 minutes longer than a day on Earth. A Mars year lasts 687 Earth days.',
  'Gravity on Mars is 3.71 m/s², 38% of Earth\'s: a 100 kg rover weighs what a 38 kg one would on Earth.',
  'Martian sunsets are <b>blue</b>: fine dust scatters blue light forwards, close to the Sun, while the daytime sky looks butterscotch. The sky in this scene is a Martian dusk.',
  '<b>Phobos</b> orbits Mars in 7 h 39 min, faster than Mars turns, so it rises in the <b>west</b> and sets in the east, about twice every sol. Watch it cross the sky here (drawn larger than it looks).',
  'Phobos is slowly spiralling inwards, about 1.8 m per century. In some 30 to 50 million years it will break apart or crash into Mars.',
  '<b>Deimos</b>, the smaller moon (about 12 km across), needs 30.3 hours per orbit. Seen from Mars it rises in the east and creeps across the sky for days.',
  'From Mars, <b>Earth</b> is a bright blue evening or morning star, never far from the Sun, because its orbit lies inside Mars\'s. Look for it above the sunset.',
  'Olympus Mons, the tallest volcano in the Solar System, rises about 22 km above the Martian datum, roughly 2.5 times the height of Mount Everest.',
  'The air on Mars is thin: surface pressure is only about 0.6% of Earth\'s, and the air is about 95% carbon dioxide.',
  'The height maps of this challenge are derived from NASA\'s Mars Orbiter Laser Altimeter (MOLA), which timed laser pulses bouncing off the surface from orbit.',
  'ESA\'s <b>Rosalind Franklin</b> rover is built to drill 2 m into the Martian ground, looking for traces of past life where radiation cannot reach.',
];

let fact = Math.floor(Math.random() * FACTS.length), timer;
function showFact(k) {
  fact = (k + FACTS.length) % FACTS.length;
  $('fact').innerHTML = FACTS[fact];
  setText('factNum', `${fact + 1} / ${FACTS.length}`);
  clearInterval(timer);
  timer = setInterval(() => showFact(fact + 1), 15000);
}
$('factPrev').onclick = () => showFact(fact - 1);
$('factNext').onclick = () => showFact(fact + 1);
showFact(fact);
