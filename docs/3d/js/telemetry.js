// Telemetry in the panel: the form in use, the speed factor, the distance left and the compass heading.
import * as THREE from 'three';
import { FORM_COLORS } from './config.js';
import { data, state } from './data.js';
import { $, setText } from './util.js';

const COMPASS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

export function updateTelemetry(p) {
  const sc = data.scenarios[state.site];
  setText('tForm', `Form ${p.form + 1}`);
  $('tForm').style.color = '#' + FORM_COLORS[p.form].getHexString(THREE.SRGBColorSpace);
  setText('tSpeed', p.speed.toFixed(2));   // 1 when the form's mask matches the terrain under the rover
  $('tSpeedBar').style.width = `${p.speed * 100}%`;
  setText('tDist', `${Math.hypot(sc.goal[0] - p.x, sc.goal[1] - p.y).toFixed(0)} px`);
  const bearing = Math.round(((90 - p.heading) % 360 + 360) % 360) % 360;   // map up = north
  setText('tHeading', `${bearing}° ${COMPASS[Math.round(bearing / 45) % 8]}`);
}
