// Constants of the scene: sizes, colours and the position of the Sun.
import * as THREE from 'three';

export const STEP = 6;            // terrain mesh: one vertex every 6 map pixels
export const EXAG = 0.35;         // world units per grey level of the height map (relief exaggerated for visibility)
export const EDGE = 40;           // the map's outer 40 px slope down to the plain (routes stay >= 52 px inside)
export const SUN_DIR = new THREE.Vector3(-0.93, 0.25, 0.3).normalize();   // low in the west: Martian dusk
export const HORIZON = new THREE.Color('#b0714f');
export const PALETTE = ['#2a140d', '#5a2a18', '#8f4527', '#b86b3e', '#d9a274'].map((c) => new THREE.Color(c));   // low to high ground
