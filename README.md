# Morphing Rovers: a fast decomposition algorithm for ESA's SpOC-2 challenge

[![tests](https://github.com/ElsaShaqiri/Elsa-Shaqiri--SpOC-2-Morphing-Rovers-/actions/workflows/tests.yml/badge.svg)](https://github.com/ElsaShaqiri/Elsa-Shaqiri--SpOC-2-Morphing-Rovers-/actions/workflows/tests.yml)

Course project for **Dizajni dhe Analiza e Algoritmeve**.
Problem: [SpOC-2 "Morphing Rovers"](https://optimize.esa.int/challenge/spoc-2-morphing-rovers/p/morphing-rovers)
from ESA's Advanced Concepts Team (GECCO 2023 Space Optimisation Competition).

**Final result: official fitness 1.6396** (`results/solution_final.npy`; upload file
`results/submission_final.json`). ESA's example rover scores **7.98**, and the best entry on the public
leaderboard (Nov 2026) **1.856**. Lower is better; 1.0 is the theoretical optimum.

How the score came down, every number checked with ESA's unmodified `udp.fitness`:

| Stages | What they add | Fitness | Time |
|---|---|---|---|
| 1-3 (`solve.py`) | analytic steering + forms by clustering (Lloyd / k-means) | 2.063 | ~2 min, 13 simulator evaluations |
| 4 (`improve.py`) | separable CMA-ES on the forms, batched simulator ([ADR-002](docs/ADR-002-cmaes-stage.md)) | 2.031 | 30 min |
| 5-6 (`final.py offsets`, `cycle`) | a curved route per scenario, wired into the network | 1.810 | 36 min |
| 7 (`final.py legs`) | up to 6 legs per route + a morph threshold per scenario ([ADR-003](docs/ADR-003-curved-routes.md)) | **1.640** | 14 min |

Stages 1-3 alone already beat generic black-box optimisers: given 100 evaluations each, the best of them
reaches 2.54 after 7 minutes, while stages 1-3 reach 2.06 in 72 s. Stages 4-7 (dashed line) then bring the
score to **1.64** in about 80 more minutes (see [Results](#4-results)). Time is on a log scale.

![Best fitness vs. computing time](results/convergence.png)

**Contents:**
[3D viewer](#3d-viewer-the-rover-on-mars) ·
[Përmbledhje në shqip](#përmbledhje-në-shqip) ·
[1. The problem](#1-the-problem-in-one-paragraph) ·
[2. The algorithm](#2-the-algorithm) ·
[3. Why this algorithm](#3-why-this-algorithm-and-not-another) ·
[4. Results](#4-results) ·
[Complexity](#complexity) ·
[5. How to run](#5-how-to-run) ·
[6. Repository layout](#6-repository-layout) ·
[7. Notes and limitations](#7-notes-and-limitations) ·
[Credits](#credits)

## 3D viewer: the rover on Mars

**[Open the 3D viewer](https://elsashaqiri.github.io/Elsa-Shaqiri--SpOC-2-Morphing-Rovers-/3d/)**
(GitHub Pages, runs in the browser). The rover of our solution drives its real routes over ESA's Mars
height maps. Every step comes from ESA's own simulator (`scripts/export_viz.py` records them with
`udp.pretty`), and the height maps are loaded from ESA's repository, so nothing of ESA's is copied here.

| Behind the rover | The whole route from above | The Martian sky |
|---|---|---|
| ![The rover in a canyon, with the hologram of its form](docs/3d/preview-follow.jpg) | ![Top view of a route](docs/3d/preview-top.jpg) | ![Dusk sky with the Sun and the Earth](docs/3d/preview-sky.jpg) |

- Both solutions on all 30 sites: the straight routes of stages 1-3 (2.0628) and the final routes (1.6396);
  the other solution's route is drawn in pale blue.
- The route is coloured by the form in use. A hologram above the rover shows that form's 11 × 11 mask and
  morphs when the rover switches forms. The panel shows the speed factor (how well the form fits the
  terrain), the distance left, the heading, and each scenario's outcome and score.
- Cameras: Follow, Free, Top and Sky. The sky is a Martian dusk with a blue sunset, the Earth as an
  evening star, and Phobos (which rises in the west) and Deimos.
- To open it locally: `python -m http.server -d docs`, then http://localhost:8000/3d/ (it needs a web
  server; opening the file directly does not work).
- Code: `docs/3d/js/`, one small ES module per part (terrain, sky, moons, routes, rover, hologram,
  mini-map, cameras), with three.js from jsDelivr.

---

## Përmbledhje në shqip

**Problemi.** Një rover i vetëm dërgohet në 30 vende ulje në 6 harta lartësish të ngjashme me Marsin dhe
duhet të arrijë mostrën në secilin brenda 500 hapave kohorë. Roveri mund të ndryshojë mes **4 formave**
(maska 11 x 11) dhe është i shpejtë aty ku terreni nën të i ngjan maskës. Një **rrjet neural** e drejton
dhe vendos kur të ndryshojë formë. Vektori i vendimit ka **19 133 ndryshore**. Rezultati është mesatarja
e $\frac{T}{T_{\min}} \left(1 + \frac{d}{d_0}\right)$ mbi 30 skenarët: sa më i ulët aq më mirë, 1.0 është optimumi teorik.

**Algoritmi.** Në vend që të kërkojmë verbërisht në 19 133 dimensione, problemi ndahet në pjesë:

- **Faza 1: drejtimi pa kërkim, O(1).** Katër pesha të rrjetit e çojnë këndin drejt mostrës te dalja e drejtimit:
  roveri kthehet nga mostra dhe ecën drejt. Të gjitha peshat e tjera janë zero.
- **Faza 2: format me grupim (Lloyd / k-means).** Merren pjesët e terrenit përgjatë 30 rrugëve dhe grupohen në 4
  grupe; çdo formë është qendra e një grupi.
- **Faza 3: Lloyd me simulatorin në lak.** Format përmirësohen me terrenin që roveri sheh vërtet:
  **2.063 me vetëm 13 vlerësime, në 72 s**.
- **Faza 4: CMA-ES i ndashëm** mbi format, me një simulator tonin që vlerëson shumë rovera njëherësh: 2.031.
- **Fazat 5-6: rrugë të lakuara**: çdo skenar merr një kënd shmangieje, të futur në rrjet; roveri anashkalon
  terrenin e vështirë: 1.810. Ideja e këndeve për skenar vjen nga ekipi ML Actonauts.
- **Faza 7: rrugë me disa pjesë**: deri në 6 pjesë për rrugë dhe një prag ndryshimi forme për skenar:
  **1.6396**.

**Rezultati.** Fitness zyrtar **1.6396**, i kontrolluar me kodin origjinal të ESA-s (`udp.fitness`).
Roveri shembull i ESA-s merr 7.98, hyrja më e mirë në renditjen publike 1.856. Me të njëjtin buxhet prej
100 vlerësimesh, optimizuesit e përgjithshëm (kërkim i rastësishëm, (1+1)-ES) arrijnë më së miri 2.54.
Roveri arrin 28 nga 30 mostrat. Rruga e çdo skenari mund të shihet në [shikuesin 3D](https://elsashaqiri.github.io/Elsa-Shaqiri--SpOC-2-Morphing-Rovers-/3d/).

## 1. The problem in one paragraph

One rover design is sent to 30 landing sites on 6 Mars-like height maps and must reach a sample at each
within 500 time steps. The rover can morph between **4 forms**. A form is an 11 x 11 mask, and the rover is
fast where the terrain under it looks like the mask. A **neural network** (2 conv layers, 3 dense layers,
recurrence) steers the rover and decides when to morph. The decision vector has **19 133 variables**:
484 mask values, 18 642 network weights and biases, and 7 integer architecture choices. Fitness is the
mean over scenarios of $\frac{T}{T_{\min}} \left(1 + \frac{d}{d_0}\right)$. Scoring one design means simulating all 30 routes,
which takes **12–21 s** with ESA's code in one process, depending on the rover (~3.5 s on 11 processes).

## 2. The algorithm

Reading the simulator showed that the problem is not really a 19 133-dimensional black box. It splits
into three sub-problems, each with a classic algorithm (`rovers/`). Stages 1-3 solve them and reach 2.063
with 13 simulations; stages 4-7 then refine that solution to the final **1.6396**.
Each stage stated precisely, with pseudocode, proofs and costs: [docs/algorithm.md](docs/algorithm.md).

### Stage 1: steering by construction (no search, O(1)) - `controller.py`
The network's input already contains the bearing $\beta$ to the target, $s_2 = \beta / \pi$. With Hardtanh
activations (the identity on $[-1, 1]$), four weights of 1 route that value to the steering output, and an
output gain of 4 gives exact pure pursuit (face the target, drive straight):

$$
\Delta\psi = \frac{\pi}{4} \mathrm{clamp}\left(\frac{4\beta}{\pi}, -1, 1\right) = \mathrm{clamp}\left(\beta, -\frac{\pi}{4}, \frac{\pi}{4}\right)
$$

The morph output gets a constant bias of +1: "morph whenever allowed". The **simulator itself** then picks
the fastest form for the current terrain. All other 18 600+ weights are zero.

### Stage 2: forms by clustering (Lloyd / k-means) - `terrain.py`, `masks.py`
Because the rover drives straight at the target, the terrain it will cross is known in advance. We sample
the 11 x 11 terrain patch every 6 px along the 30 routes (8 262 patches), using ESA's own
`extract_local_view`. Choosing 4 forms then becomes **k-means with k = 4**, using the official velocity
function $V$ as the similarity (the objective is proportional to the total driving time):

$$
\min_{F_1, \dots, F_4} J = \frac{1}{n} \sum_{j=1}^{n} \frac{1}{\max_i V(F_i, T_j)}
$$

- seeding: **k-means++** (sample proportional to squared extra time)
- assign: each **window of 10 consecutive patches** goes to its fastest form. Windows model the 9-step
  morphing cooldown, during which the rover cannot change form
- update: each form minimises its cluster's mean `1/V` (gradient steps, accepted only if they improve)
- J never increases and J ≥ 1, so the algorithm converges. Best of 4 restarts.

### Stage 3: Lloyd with the simulator in the loop - `refine.py`
The real rover picks its form one step before using it, and the cooldown means it is not always in the
best form. So the **official simulator does the assignment step**. We log which form was actually used on
which patch, refit each form to *that* terrain, and take a damped step (step sizes 1, 1/2, 1/4, scored in
one parallel batch). A step is kept only if the official fitness improves, so the result is monotone and
never worse than stage 2.

Finally the vector is verified with ESA's unmodified `udp.fitness(x)`.

### Stage 4: separable CMA-ES - `fastsim.py`, `cmaes.py`, `improve.py`
Stages 2-3 fit the forms with a *model* of the cooldown. Stage 4 searches the 485 numbers that are left
(484 mask values + the morph threshold τ) directly against the simulator, starting from the stage-3
solution:

- **Batched simulator.** `fastsim.py` re-implements the official simulation step by step on tensors of
  shape [scenarios x chromosomes]. It gives the same per-scenario scores as ESA's code (tested) and scores
  64 chromosomes in about 3.5 s, about as long as the 11-process official evaluator needs for one.
- **sep-CMA-ES** (population 64). Only the diagonal of the covariance matrix is adapted, so memory and
  time per generation are O(n), not O(n²) / O(n³).
- **Elitist wrapper.** The input is scored first and only a strictly better candidate replaces it, so the
  result is never worse than stage 3. The final vector is again verified with `udp.fitness(x)`.

### Stage 5: curved routes - `heading.py`, `final.py`
Stages 1-4 drive straight at the sample. Stage 5 gives the rover of scenario k a constant angle φ_k
between its heading and the sample. For |φ| < 90° the distance still shrinks at speed v·cos φ, so the
rover still arrives, along an equiangular spiral of length d₀ / cos φ: a slightly longer route that can
swing around rough ground. The idea of per-scenario offsets comes from team **ML Actonauts**
([github.com/pinouche/morphing-rovers-esa](https://github.com/pinouche/morphing-rovers-esa)); the
construction and the code here are our own.

- **The network recognises the scenario.** At step 0 every rover faces east, so the input
  angle-to-sample / π is a different number in each of the 30 scenarios. A staircase of steep Hardtanh
  neurons maps it to that scenario's φ_k, and a recurrent neuron with weight 1 latches φ_k for the rest of
  the run (`rovers/heading.py`, layer by layer in its docstring).
- **Exact arithmetic.** Offsets are rounded to multiples of 2⁻¹² π, so every sum in the network is exact in
  float32: the batched simulator and ESA's evaluator agree bit for bit (tested on Linux and Windows).
- **Separable search.** Each latch acts only in its own scenario, so the 30 offsets do not interact. One
  batch of runs tries every candidate in all 30 scenarios at once and each scenario keeps its own best:
  a 1° grid over ±85°, then 17 points around each best. That is 188 candidates per scenario, 188 batched
  runs instead of 188³⁰ combinations. The current offset is always a candidate, so no scenario gets worse.

From the stage-4 solution (same forms and threshold) this gives **2.031 → 1.810** (official). 29 of the 30
scenarios improve. The offsets stay small (at most 19°), and the largest gain is map 3, scenario 4
(scenario score 2.06 → 1.36, φ = 18°). Per-scenario results: `results/solution_offsets_summary.json`.

### Stage 6: forms <-> offsets cycle - `cmaes.py`, `final.py cycle`
The forms of stage 4 were fitted to straight routes. Stage 6 alternates the two searches: sep-CMA-ES on
the forms and the threshold with the stage-5 network kept as it is (`cmaes_refine(..., keep_network=True)`),
then a new offset scan for the new forms. Each step keeps its input as a candidate, so the score never
gets worse.

Result (3 rounds x 150 generations, 36 min): **1.8104 → 1.8098**, and all of it comes from the offset
scans. CMA-ES found no better forms: in every generation the population median was 1.83-1.86, i.e. even
small changes of the forms cost about 1.5-3%. A morph decision is a threshold test, so a small change in
a form can move a morph by one step, and the forms of stage 4 already sit at a narrow local optimum for
these routes. The routes, not the forms, are where the remaining gain is.

### Stage 7: routes of several legs, a threshold per scenario - `legs.py`, `final.py legs`
One angle per route is still a rigid curve. The network also sees **d**, the distance left as a fraction of
the starting distance, so a route can change its angle on the way. In stage 7 the rover of scenario k
starts with offset L0_k and adds D_kj once d drops below B_kj (up to 5 switch points, so 6 legs). Each
scenario also gets its own morph threshold.

- **Wiring.** Every per-scenario value (L0, D_j, B_j, threshold) is one more latch that reads the
  scenario's identity from the same 30 step neurons as stage 5. A switch is a chain of three gate neurons
  (weights are bounded by 100, so one gate is not sharp enough). Two neurons then add D_j when the gate is
  on and cancel exactly when it is off, and one neuron sums the legs. All values are multiples of
  2⁻¹² (π), so the sums are exact: the batched simulator and ESA's code agree bit for bit
  (`tests/test_legs.py`). The gate chain switches 4 steps late, and the simulator models that. With 5
  switch points the controller uses all 40 neurons of the recurrent layer.
- **Search.** Same trick as stage 5: one batch of candidate rows serves all 30 scenarios, and each keeps
  its best. Coordinate sweeps (the threshold, each leg's angle, each switch point) until they stop paying,
  then a fine sweep and 6 x 192 random rows around the current parameters; 3 rounds.

From the stage-6 solution: **1.8098 → 1.6396** (official; 14 min, 7 449 candidate rows). Per-scenario legs, switch points
and thresholds: `results/solution_legs_summary.json`. Design and results: [ADR-003](docs/ADR-003-curved-routes.md).

## 3. Why this algorithm and not another

The full comparison is in **[docs/ADR-001-algorithm-choice.md](docs/ADR-001-algorithm-choice.md)**. In short:

| Approach | Why not chosen |
|---|---|
| GA / Differential Evolution / PSO on all 19 133 variables | need 10^4–10^6 evaluations at ~3.5 s each, i.e. hours to weeks; random networks barely move towards the target |
| CMA-ES | full covariance for 19 126 floats = 2.9 GB and O(n³) updates; large-scale variants still need ~10^4+ evaluations |
| Reinforcement learning / backpropagation | form choice (`argmax`), cooldown and pixel rounding are not differentiable; RL needs millions of 1–2 ms steps |
| A* / Dijkstra path planning | a reactive network with an 89 x 89 view cannot run a planner; stages 5-7 do store one route per scenario, but as a few angles searched against the simulator itself (forms and cooldown included) |
| **Decomposition + Lloyd (ours)** | uses the problem's structure: 13 simulations reach 2.06, stages 4-7 refine that to 1.64; each stage is exact, convergent or monotone |

Black-box methods spend their budget rediscovering what the simulator already provides (the bearing to
the target, and automatic choice of the best form). When one evaluation costs seconds, **the number of
evaluations decides the speed**, and decomposition cuts it by orders of magnitude.

## 4. Results

All numbers are ESA's official fitness, computed locally (lower is better). The first five rows compare
the methods at a small, equal budget: every method used the same 11-process worker pool, and pool start-up
is excluded for all of them. "Ours, stages 1-3" includes terrain sampling, clustering and refinement. The
last row is the whole pipeline: stages 4-7 search with our batched simulator, and each stage's result is
checked with the official code.

| Method | Variables searched | Official evaluations | Wall-clock | Best fitness |
|---|---|---|---|---|
| ESA example rover (reference) | - | 1 | - | 7.984 |
| Random search | 19 133 | 100 | 430 s | 9.071 |
| (1+1)-ES, full chromosome (from ESA's example) | 19 126 | 100 | 475 s | 5.399 |
| (1+1)-ES, masks only (with our controller) | 484 | 100 | 419 s | 2.538 |
| **Ours, stages 1-3: decomposition + Lloyd + simulator-in-the-loop Lloyd** | structured | **13** | **72 s** | **2.063** |
| **Ours, stages 1-7 (final): + CMA-ES on the forms, heading offsets, legs** | structured | 13 + batched-simulator search | 81 min | **1.640** |

After stages 1-3 the rover reaches **28 of the 30 samples**. The two misses are the two longest routes
(about 3 500 px), where it runs out of its 500 steps with 33% and 12% of the distance left. The final rover
also reaches 28; its two misses are marked * in the per-scenario table below.

Even a black-box search in the *same reduced space* as ours (masks only, our controller) is clearly
behind after 8x more simulations. That isolates the value of the clustering algorithm itself, not just
of the decomposition.

Ablation of the pipeline:

| Pipeline so far | Fitness |
|---|---|
| ESA example rover | 7.98 |
| Stage 1 only (analytic controller, flat forms of all ones) | 2.69 |
| + Stage 2, per-patch clustering | 2.19 |
| + Stage 2, per-window clustering (models the cooldown) | 2.075 |
| + Stage 3, simulator-in-the-loop Lloyd | **2.063** |
| + Stage 4, sep-CMA-ES on forms + threshold (30 min, 29 568 batched-simulator evaluations) | **2.031** |
| + Stage 5, a heading offset per scenario (188 candidates each, 14 s search) | **1.810** |
| + Stage 6, forms <-> offsets cycle (3 rounds x 150 CMA-ES generations, 36 min) | 1.810 (1.8098) |
| + Stage 7, up to 6 legs per route + a morph threshold per scenario (14 min) = **final** | **1.640** |

Per scenario, final (stage 4 in brackets); * = sample not reached within the 500 steps (the same two
routes as in stage 4). Every one of the 30 scenarios improves:

| Map | Sc. 1 | Sc. 2 | Sc. 3 | Sc. 4 | Sc. 5 |
|---|---|---|---|---|---|
| 1 | 1.61 (1.88) | 1.47 (1.97) | 1.34 (1.64) | 1.53 (1.74) | 1.33 (1.46) |
| 2 | 1.79 (2.09) * | 1.77 (1.96) | 1.57 (1.83) | 1.74 (2.33) | 1.85 (2.62) |
| 3 | 1.73 (2.05) | 2.12 (2.68) | 1.67 (1.77) * | 1.24 (2.06) | 2.16 (2.70) |
| 4 | 1.57 (2.24) | 2.69 (3.28) | 1.39 (1.71) | 1.56 (1.93) | 1.15 (1.46) |
| 5 | 1.81 (2.09) | 1.82 (2.39) | 1.49 (1.79) | 1.69 (2.25) | 1.80 (1.93) |
| 6 | 1.82 (2.12) | 1.37 (1.99) | 1.25 (1.42) | 1.10 (1.23) | 1.74 (2.34) |

Public leaderboard for comparison (Nov 2026, same official score): 1.856, 1.939, 1.943, 2.021, 2.035, ...

Stage 4 is slow next to stages 1-3 (30 minutes for a 1.5% gain) because stage 3 already ends close to a
local optimum. Its threshold drifted above 1 (τ = 1.16). The efficiency never exceeds 1, so that means
"always morph", the same policy as stage 1: the whole gain comes from better forms. Details are in
`results/solution_cmaes_summary.json`.

Is the gain a lucky seed? Stage 4 was repeated with three seeds and the same budget of 100 generations
(6 400 evaluations each, `--generations 100`). All three runs end between **2.0476 and 2.0498** (mean
2.0485), a gain of 0.013–0.015 over stage 3, and all three again settle on "always morph" (τ > 1).
The spread between seeds (0.002) is small next to the gain, so the improvement is reproducible. The
main run (also seed 1) reaches 2.031 because it runs 4.6x longer (462 generations): at 100 generations
seed 1 is no better than the other two.
Details: [results/cmaes_seeds.md](results/cmaes_seeds.md).

![stage 4 with three seeds](results/cmaes_convergence.png)

The 30 trajectories of the final rover (fitness 1.6396), drawn with ESA's own plotting code. Blue is the
start, the red diamond the sample, orange where the rover stopped: in the two missed scenarios (map 2
scenario 1, map 3 scenario 3) it stops short of the sample. The routes bend where a stage-7 leg changes
heading. Per-scenario legs and scores: [results/solution_legs_summary.json](results/solution_legs_summary.json).

![trajectories of the final rover](results/trajectories_final.png)

The four forms after stage 3 (fitness 2.063; per-scenario scores in [results/summary.json](results/summary.json),
trajectories in [results/trajectories.png](results/trajectories.png)):

![rover forms](results/forms.png)

The four forms after stage 4 (fitness 2.031). Stages 5-7 keep them, so these are also the forms of the
final rover. CMA-ES keeps the slopes of forms 2 and 3 but gives up the smoothness that clustering produced,
most visibly in form 1. The stage-4 trajectories are in
[results/trajectories_cmaes.png](results/trajectories_cmaes.png).

![rover forms after stage 4](results/forms_cmaes.png)

Scenario by scenario, the final rover beats stage 3 on **all 30 routes** (mean 2.063 → 1.640). The largest
gains are on map 3 scenario 4 (-0.905), map 2 scenario 5 (-0.766) and map 3 scenario 2 (-0.673); the
smallest is on map 3 scenario 3 (-0.092), one of the two routes that are still missed. The worst route
(map 4 scenario 2) drops from 3.278 to 2.695. Full table:
[results/scenario_comparison_final.md](results/scenario_comparison_final.md).

![final rover against stage 3 per scenario](results/scenario_comparison_final.png)

Stage 4 on its own is a much smaller step: better than stage 3 on 18 of the 30 routes, worse on 9 and equal
on 3 (to 4 decimals). Its largest gain is map 4 scenario 4 (-0.170) and its largest loss +0.030 (map 1
scenario 2). CMA-ES optimises the mean, so it is free to trade a little on some routes for more on others.
Chart and table: [results/scenario_comparison.png](results/scenario_comparison.png),
[results/scenario_comparison.md](results/scenario_comparison.md).

### Complexity

| Stage | Time complexity | Measured |
|---|---|---|
| 1. controller | O(1) | < 1 ms |
| 2a. terrain sampling | O(L / Δ) view extractions (L = total route length, Δ = 6 px) | 1 s |
| 2b. Lloyd clustering | O(R · I · (n·k·d + k·S·n_i·d)), with n = 8 262, k = 4, d = 121, R = 4, S = 150 | 37 s |
| 3. refinement | ≤ 1 + 3·iterations official evaluations | 13 evaluations, 45 s |
| 4. sep-CMA-ES (forms + threshold) | O(λ·n) per generation (n = 485, λ = 64) + λ batched simulations | 462 generations (29 568 simulations), 30 min |
| 5. heading offsets | one batched run per candidate angle; the 30 scenarios are searched in parallel | 188 runs, 14 s |
| 6. forms <-> offsets cycle | rounds x (stage 4 + stage 5) | 3 x 150 generations, 36 min |
| 7. legs + thresholds | one batched run per set of candidate rows; scenarios in parallel, as in stage 5 | 7 449 rows, 14 min |
| black-box baseline | O(E · C_sim), with E = 10^3–10^5 evaluations and C_sim ≈ 3.5 s | hours to days |

Does stage 2 really scale linearly in n? `benchmarks/scaling.py` times one Lloyd iteration on random subsets
of the real patches, and on resampled sets up to 512 000 patches:

![Time of one Lloyd iteration against n](results/scaling.png)

Up to about 10 000 patches the time stays near 1 s: it is set by the fixed cost of the 600 gradient steps
(4 forms x 150), not by n. Beyond that it grows as predicted: from 128 000 to 512 000 patches (x4) the time
goes from 4.2 s to 15.9 s (x3.8). So at the size of the real problem (8 262 patches) the clustering is
nowhere near its linear limit; finer sampling would cost little (`results/scaling.md`).

Does the k-means++ seeding matter? `benchmarks/seeding.py` runs Lloyd from 10 k-means++ and 10 uniformly
random starts on the real patches (`results/seeding.md`). The final cost is practically the same: mean
J = 1.9137 with k-means++ and 1.9144 with uniform starts, all 20 runs within 1.9109-1.9213. k-means++
converges in fewer iterations (11.2 against 14.1 on average) and its worst run is a little better, but it
does not find better forms; uniform starts even end marginally lower in 6 of the 10 seeds. On this
problem the objective has few distinct local minima, and Lloyd reaches them from almost any start. The
restarts (best of 4) matter more than the seeding.

### Cost of one evaluation

Measured with `benchmarks/timing.py` (best of 3 runs; [results/timing.md](results/timing.md)):

| Rover | Simulated steps (30 scenarios) | Official, 1 process | Official, 11 processes | fastsim, per chromosome (batch of 64) |
|---|---|---|---|---|
| ESA example rover | 10495 | 21.1 s (2.0 ms/step) | 3.71 s | not exact (conv weights) |
| stage 3 (solution.npy) | 8686 | 11.7 s (1.3 ms/step) | 3.63 s | 0.055 s |
| stage 4 (solution_cmaes.npy) | 8585 | 12.2 s (1.4 ms/step) | 3.43 s | 0.054 s |

Best of 3 runs. Pool start-up (not included above): 28.9 s. 12 logical CPUs, torch 2.15.0+cpu.

One evaluation has no fixed cost. Every scenario runs until the sample is reached or 500 steps have
passed, so the cost depends on the rover: ESA's example rover simulates more steps than ours (10 495
against about 8 600) and each of its steps also costs more (2.0 ms against 1.3–1.4 ms). The final rover
reaches the sample sooner on most routes and simulates only 7 146 steps, 18% fewer than stage 3, so it is
cheaper still to score. The 11-process pool is only 3–6x faster than one process, because one process
already uses 6 PyTorch threads and the pool cannot finish before its longest scenarios (500 steps) do. `fastsim` scores one of our chromosomes
about 65x faster than the pool and more than 200x faster than one process.

## 5. How to run

```bash
git clone https://github.com/ElsaShaqiri/Elsa-Shaqiri--SpOC-2-Morphing-Rovers-.git
cd Elsa-Shaqiri--SpOC-2-Morphing-Rovers-
python -m venv .venv && .venv/Scripts/activate        # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
# or, for the exact versions the results were made with: pip install -r requirements-lock.txt (same index)
pip install -e .                       # optional: makes "import rovers" work from any folder
python scripts/fetch_challenge.py      # downloads ESA's evaluation code + maps (pinned commit)
python run_all.py                      # all stages 1-7 with one command, ~85 min -> results/run_all/
# or stage by stage (each writes its own file, so you can see what every stage adds):
python solve.py                        # ~2 min -> results/solution.npy, results/summary.json
python improve.py --minutes 30         # stage 4, 30 min -> results/solution_cmaes.npy (+ _summary.json)
python improve.py --generations 100 --seed 2 --out results/cmaes_seeds/solution_seed2.npy   # optional seed check
python final.py offsets                # stage 5 -> results/solution_offsets.npy (+ _summary.json)
python final.py cycle                  # stage 6, ~35 min -> results/solution_cycle.npy (+ _summary.json)
python final.py legs                   # stage 7, ~14 min -> results/solution_legs.npy (+ _summary.json)
cp results/solution_legs.npy results/solution_final.npy   # the final solution, 1.6396
python scripts/check_solution.py results/solution_final.npy --expect 1.6396   # bounds, score, missed samples
python scripts/make_submission.py results/solution_final.npy --name final --out results/submission_final.json
python benchmarks/plot_cmaes.py        # table + chart of the seed runs in results/cmaes_seeds/
python -m unittest discover -s tests -v   # also runs on GitHub Actions (Linux + Windows) after every push
python benchmarks/compare.py --evals 100   # optional, ~25 min: black-box baselines + chart
python benchmarks/compare.py --plot-only   # redraw the chart (benchmark.json + stage summaries)
python benchmarks/plot_solution.py         # optional: forms + trajectories figures
python benchmarks/plot_solution.py results/solution_cmaes.npy   # the same for the stage-4 solution
python benchmarks/plot_solution.py results/solution_final.npy   # and for the final rover
python benchmarks/compare_solutions.py     # optional: stage 3 against stage 4, scenario by scenario
python benchmarks/compare_solutions.py results/solution.npy results/solution_final.npy   # stage 3 against final
python benchmarks/timing.py               # optional, ~5 min: cost of one evaluation per evaluator
python benchmarks/scaling.py              # optional, ~3 min: time of one Lloyd iteration against n
python benchmarks/seeding.py              # optional, ~4 min: k-means++ against uniform seeding
```

The expected number and run time of every file in `results/` are listed in
[docs/reproduce.md](docs/reproduce.md).

To check the final solution with the plain official code: `udp.fitness(np.load("results/solution_final.npy"))`
gives 1.6396 (`results/solution.npy` is the stage-3 solution, 2.063).

> **Windows tip:** PyTorch has deep file paths. If `pip` fails with "No such file or directory", create the
> virtual environment in a short folder, e.g. `python -m venv C:\venvs\rovers`.

## 6. Repository layout

```
pyproject.toml              package metadata, dependencies and lint settings
requirements.txt            minimum versions; requirements-lock.txt: the exact versions the results were made with
solve.py                    stages 1-3 + official verification (stages 4-7: improve.py, final.py)
run_all.py                  the whole pipeline, stages 1-7, with one command (files in results/run_all/)
rovers/official.py          loads ESA's unmodified code; parallel evaluator (30 scenarios over N processes)
rovers/chromosome.py        named views into the 19 133-element vector (layout read from ESA's network)
rovers/controller.py        stage 1: analytic pure-pursuit controller
rovers/terrain.py           stage 2a: terrain patches along the routes
rovers/masks.py             stage 2b: Lloyd / k-means++ with the official velocity function
rovers/refine.py            stage 3: simulator-in-the-loop Lloyd with line search
rovers/fastsim.py           batched simulator: many chromosomes x 30 scenarios in one process. Same
                            scores as the official code for our conv-free controllers; 64 chromosomes
                            in about 3.5 s, as long as one takes with the 11-process official evaluator
rovers/cmaes.py             stages 4 and 6: separable CMA-ES on the forms + morph threshold (elitist)
rovers/heading.py           stage 5 controller: a heading offset per scenario, latched in the recurrent layer
                            (idea: team ML Actonauts; construction and code: ours)
rovers/legs.py              stage 7: up to 6 legs per route + a morph threshold per scenario, wired into
                            the network (gate chains, exact sums); batched per-scenario route search
improve.py                  runs stage 4 from a saved solution and verifies the result officially
final.py                    runs stage 5 (offset scan), stage 6 (forms <-> offsets cycle) and stage 7
                            (legs) from a saved solution and verifies the result officially
scripts/make_submission.py  checks a solution (bounds, official score) and writes the optimize.esa.int JSON
scripts/check_solution.py   bounds, official score, missed samples and worst scenarios of a solution
scripts/export_viz.py       records every step of every scenario with ESA's udp.pretty -> docs/3d/data.json
benchmarks/compare.py       random search, (1+1)-ES on full vector and on masks, convergence chart
benchmarks/plot_solution.py ESA's plots for a solution
benchmarks/compare_solutions.py  two solutions, scenario by scenario, with the official simulator
benchmarks/timing.py        time per evaluation: official (1 process, pool) and fastsim
benchmarks/plot_cmaes.py    stage 4 with several seeds: table and convergence chart
tests/test_rovers.py        checks against the official code (velocity, network, bounds, clustering)
tests/test_stage2.py        stage 2: k-means++ seeding, and Lloyd's cost never increases (convergence)
tests/test_heading.py       stage 5: every scenario's offset is stored exactly and held for the whole run
tests/test_fastsim.py       the batched simulator against the official code, scenario by scenario
tests/test_cmaes.py         stages 4 and 6: parameter encoding, never worse, stage-5 network kept intact
tests/test_legs.py          stage 7: stored exactly; wired network == simulated legs == official, bit for bit
tests/test_submission.py    the submission file: ESA's format, numbers read back bit for bit, bad vectors rejected
tests/test_viz_data.py      the 3D viewer's data: complete, at most 11 px per step, scores add up
docs/README.md              index of the documents below, with a suggested reading order
docs/ADR-001-...md          the algorithm decision record
docs/ADR-002-...md          adding the CMA-ES stage
docs/ADR-003-...md          stages 5-7: curved routes and per-scenario thresholds wired into the network
docs/reproduce.md           command, expected number and run time for every file in results/
docs/algorithm.md           each stage stated precisely: construction, correctness, cost
docs/3d/                    the 3D viewer (GitHub Pages): index.html, style.css, js/ (one ES module per part),
                            data.json (written by scripts/export_viz.py) and three preview images
.github/workflows/tests.yml lints the code (ruff) and runs the unit tests on Linux and Windows on every push
results/                    solution.npy, summary.json, solution_cmaes.npy, solution_offsets.npy,
                            solution_cycle.npy and solution_legs.npy (+ summaries); solution_final.npy
                            (= solution_legs.npy) and submission_final.json; benchmark.md, figures;
                            cmaes_seeds/ holds the three 100-generation stage-4 runs
```

## 7. Notes and limitations

- **ESA's files are not included.** Their repository has no licence, so `scripts/fetch_challenge.py`
  downloads them from [github.com/esa/SpOC2](https://github.com/esa/SpOC2) at a pinned commit.
- **NumPy 2 compatibility.** ESA's 2023 code crashes under NumPy 2 + current torchvision: the rover angle
  becomes float32 and `rotate` rejects it. `rovers/official.py` restores the original float64 arithmetic
  when it imports the module. ESA's file is not edited. ESA's own server may differ from these local
  scores in the last digits.
- **A planned route per scenario, not terrain vision.** Stages 5-7 recognise each of the 30 scenarios by
  its first angle input and replay a route planned offline for it (a lookup table inside the network).
  That is allowed, because the challenge scores exactly these 30 scenarios, but such a rover would not
  generalise to a new map. A rover that reacts to the terrain it sees would need the convolutional part
  of the network, which is left at zero. Note that `fastsim.py` is only exact while the convolution
  weights are zero.

## Credits

Problem, simulator and data: ESA Advanced Concepts Team, SpOC 2023. Height maps derived from NASA MOLA MEGDR.
Per-scenario heading offsets (stage 5): idea from team ML Actonauts,
[github.com/pinouche/morphing-rovers-esa](https://github.com/pinouche/morphing-rovers-esa).
