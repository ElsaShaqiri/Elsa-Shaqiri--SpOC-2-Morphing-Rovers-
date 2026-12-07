# The algorithm, stage by stage

The README gives the overview and the results. This page states each stage precisely: what it computes,
why it is correct, and what it costs. Code references are to `rovers/`.

**Notation.** A scenario has start $p_0$ and sample $g$, with starting distance $d_0 = \lVert g - p_0 \rVert$.
A form $F$ is an $11 \times 11$ mask, a terrain patch $T$ is the $11 \times 11$ view under the rover, and
$V(F, T) \in (0, 1]$ is ESA's velocity factor: the rover moves $V \cdot v_{\max}$ per step. The fitness of a
rover is the mean over the 30 scenarios

$$
f = \frac{1}{30} \sum_{s=1}^{30} \frac{T_s}{T_{\min,s}} \left(1 + \frac{d_s}{d_{0,s}}\right),
$$

where $T_s$ is the time used, $T_{\min,s} = d_{0,s} / v_{\max}$ the shortest possible time, and $d_s$ the
distance left at the end ($d_s = 0$ when the sample is reached). Lower is better; $f = 1$ is the optimum.

## Stage 1: steering by construction (`controller.py`)

**What it computes.** All 18 649 network parameters (weights, biases and the 7 integer choices), with no
search. The four masks are left to stages 2-4.

**The network.** ESA's controller reads the state vector

$$
s = \Big[\, \underbrace{e}_{\text{efficiency}},\ \tfrac{c}{9},\ \tfrac{\beta}{\pi},\ \delta,\ \tfrac{\psi}{2\pi},\ \underbrace{o_1, o_2, o_3, o_4}_{\text{one-hot form}} \,\Big]
$$

(efficiency of the current form, cooldown, bearing $\beta$ to the sample, distance, heading $\psi$), the terrain
view $L$ and the previous latent vector $h$, and computes

$$
\begin{aligned}
x &= \mathrm{pool}_2\big(a_3(\mathrm{conv}_2(\mathrm{pool}_1(a_1(\mathrm{conv}(L)))))\big) && \text{terrain path} \\
y &= a_2(W_{\mathrm{inp}}\, s + b_{\mathrm{inp}}) && \text{state path} \\
z &= a_4(W_2\, x + W_3\, y + b_3) \\
h' &= a_5(W_4\, z + b_4 + W_{\mathrm{rec}}\, h) && \text{latent, fed back at the next step} \\
u &= W_{\mathrm{out}}\, h' + b_{\mathrm{out}} \\
\text{morph} &\iff u_0 > 0, \qquad \psi \leftarrow \psi + \tfrac{\pi}{4}\, \mathrm{clamp}(u_1, -1, 1).
\end{aligned}
$$

**The construction.** All activations $a_1, \dots, a_5$ are set to Hardtanh, which is the identity on
$[-1, 1]$ and maps 0 to 0. Every weight and bias is zero except

$$
W_{\mathrm{inp}}[0, 2] = W_3[0, 0] = W_4[0, 0] = 1, \qquad W_{\mathrm{out}}[1, 0] = 4 \quad \text{(steering)}, \qquad
b_{\mathrm{out}}[0] = 1 \quad \text{(morph whenever allowed)}.
$$

**Why it is exact.**

1. The terrain path is identically zero: $\mathrm{conv}$ and $\mathrm{conv}_2$ have zero weights and biases,
   so every activation along that path is $\mathrm{Hardtanh}(0) = 0$, and $W_2 \cdot 0 = 0$. (A sigmoid would
   give $0.5$ here, and the terrain would leak into the steering. That is why the activation choice matters.)
2. $W_{\mathrm{rec}} = 0$, so $h$ has no effect and every step is computed from the current state alone.
3. On the steering channel, $y_0 = \mathrm{Hardtanh}(s_2) = s_2$ because $|s_2| = |\beta| / \pi \le 1$, and the
   same holds for $z_0$ and $h'_0$. So $u_1 = 4 s_2 = 4\beta/\pi$.
4. The heading therefore changes by

$$
\Delta\psi = \frac{\pi}{4}\, \mathrm{clamp}\!\left(\frac{4\beta}{\pi}, -1, 1\right) = \mathrm{clamp}\!\left(\beta, -\frac{\pi}{4}, \frac{\pi}{4}\right).
$$

So the rover turns to face the sample exactly whenever $|\beta| \le 45^\circ$, and at the maximum rate
otherwise: pure pursuit, built from four weights of 1 and a gain of 4. Every rover starts facing east, so
after at most $180^\circ / 45^\circ = 4$ turning steps it faces the sample and from then on drives straight
at it: the route is (almost) the segment $p_0 \to g$.

**Morphing.** $u_0 = 1 > 0$ at every step, so the rover asks to morph whenever the 9-step cooldown allows it.
The simulator then picks the form with the highest $V$ on the current terrain. The search is only about
*which four forms exist*, and that is stage 2. (`build_controller(switch_threshold=τ)` gives the
alternative "morph only when the current form runs below $\tau$ of top speed": the efficiency $s_0 = e$ is
routed through $W_{\mathrm{inp}}[1, 0]$, $W_3[1, 1]$ and $W_4[1, 1]$ the same way, and $u_0 = 50\,(\tau - e)$.)

**Cost.** $O(1)$: a fixed number of writes into the vector, no simulation. `tests/test_rovers.py` checks that
the steering is exact pure pursuit and that the rest of the network stays at zero.

**What it buys.** The terrain the rover will cross no longer depends on the masks; it is fixed by geometry.
That separates the 19 133-variable problem into a steering part (solved here) and a 484-variable mask part.

## Stage 2: the forms by clustering (`terrain.py`, `masks.py`)

**Input.** After stage 1 the route of every scenario is (almost) the segment $p_0 \to g$. `sample_all` takes
the patch under the rover every $\Delta = 6$ px along each segment, rotated to the heading, with ESA's own
`extract_local_view`: $\lfloor d_0 / \Delta \rfloor + 1$ patches per scenario, $n = 8\,262$ in total. Equal
spacing matters: crossing a stretch of length $\Delta$ takes $\Delta / (v_{\max} V)$, so the mean of $1/V$ over
the patches is proportional to the total driving time.

**Objective.** Choose $k = 4$ forms that minimise

$$
J(F_1, \dots, F_k) = \frac{1}{n} \sum_{j=1}^{n} \frac{1}{V\big(F_{a(j)}, T_j\big)} \qquad (J = 1 \text{ means top speed on every patch}),
$$

where $a(j)$ is the form that serves patch $j$. With $a(j) = \arg\max_i V(F_i, T_j)$ this is k-means with the
time $1/V$ in place of the squared distance. The rover cannot change form for 9 steps after a morph, so the
patches are grouped into **windows** $w$ of 10 consecutive patches of the same segment, and all patches of a
window share one form:

$$
a(w) = \arg\min_{i} \sum_{j \in w} \frac{1}{V(F_i, T_j)} .
$$

**Algorithm (Lloyd with k-means++ seeding).**

```
fit_masks(T[1..n], k, windows W, restarts R):
    best = none
    repeat R times:
        F = kmeans_pp(T, k)                 # first centre uniform; each next one sampled with
                                            # probability ∝ (1 / max_i V(F_i, T_j) - 1)^2
        repeat up to 30 times:
            for each window w:              # assignment
                a(w) = argmin_i  Σ_{j∈w} 1 / V(F_i, T_j)
            for each form i:                # update
                C = patches with a(j) = i
                if C is empty: F_i = the slowest patch;  continue
                G = 150 Adam steps on mean_{T∈C} 1/V(G, T), from the mean of C, kept inside the bounds
                if cost(G, C) < cost(F_i, C):  F_i = G
            stop when J decreased by less than 1e-4
        keep F if J(F) < J(best)
    return best, forms ordered by use (form 0 = most used: the rover starts in form 0)
```

**Why it converges.** Write $J(F, a)$ for the cost with forms $F$ and assignment $a$, and $F^{(t)}, a^{(t)}$
for the values after iteration $t$.

1. *Assignment never increases $J$.* For fixed forms, each window independently takes the form with the
   smallest total time, which minimises its share of the sum; windows do not interact. So
   $J(F^{(t)}, a^{(t+1)}) \le J(F^{(t)}, a^{(t)})$.
2. *Update never increases $J$.* A form is replaced only if the new form serves its own cluster faster, so
   $J(F^{(t+1)}, a^{(t+1)}) \le J(F^{(t)}, a^{(t+1)})$. A form with an empty cluster serves no patch, so
   moving it changes nothing until it wins some window, which it does only if that lowers the cost.
3. *$J$ is bounded below:* $V \le 1$, so $J \ge 1$.

Together

$$
1 \le \dots \le J^{(t+1)} \le J^{(t)} \le \dots \le J^{(0)},
$$

and a non-increasing sequence that is bounded below converges, so the stopping rule
$J^{(t)} - J^{(t+1)} < 10^{-4}$ is reached after finitely many iterations. As with every k-means, the limit is
a local minimum, which is why the best of $R = 4$ k-means++ restarts is kept. `tests/test_stage2.py` checks
steps 1 and 2 on synthetic patches, and `tests/test_rovers.py` that clustering recovers planted clusters.

**Cost.** One $V(F, T)$ costs $O(d)$ with $d = 121$.

| Step | Cost per iteration |
|---|---|
| assignment (all forms $\times$ all patches, window sums) | $O(n k d)$ |
| update (150 gradient steps over each cluster; clusters partition the patches) | $O(150\, n d)$ |
| k-means++ seeding (once per restart) | $O(n k^2 d)$ |

So a full run costs $O(R \cdot I \cdot 150 \cdot n d)$ with $I \le 30$ iterations: linear in the number of
patches, and no simulation at all. On the 8 262 patches it takes about 35 s. That is the step that turns
"search 484 numbers with a 12-second simulator" into an ordinary clustering problem.

## Stage 3: Lloyd with the simulator in the loop (`refine.py`)

**Why stage 2 is not the end.** Stage 2 assumes that each window drives in its fastest form. The real rover
cannot: it picks the form on the patch it is *leaving* (one step before using it), and after a morph it is
locked for 9 steps, which do not line up with the fixed windows. So the terrain each form really drives on
is not the terrain it was fitted to.

**Idea.** Keep Lloyd's two steps, but let ESA's simulator do the assignment. Running the 30 scenarios with a
logging rover (`record_scenario`) gives, for every step $t$, the patch $T_t$, the form $m_t$ in use and its
velocity factor $\nu_t$. The update then refits each form to the steps it actually drove:

$$
F_i^{\ast} = \arg\min_{F} \sum_{t \,:\, m_t = i} \frac{\nu_t}{V(F, T_t)} .
$$

$\nu_t$ is the distance step $t$ covered (in units of $v_{\max}$), so $\nu_t / V(F, T_t)$ is the time form $F$
would need for the same distance: the sum is a first-order model of the total time, with the switching
decisions held fixed.

**Algorithm.**

```
refine(F, iterations I):
    f, log = simulate(F)                              # official fitness and per-step log
    repeat up to I times:
        for each form i used on at least 5 steps:    # update (assignment = the log)
            G = 200 Adam steps on Σ_{t: m_t = i} ν_t / V(G, T_t), from F_i, kept inside the bounds
            F*_i = G if it lowers that sum, else F_i
        candidates = F + η (F* − F)  for η ∈ {1, 1/2, 1/4}
        scores, logs = simulate(candidates)           # one batch on the worker pool
        best = argmin scores
        if scores[best] ≥ f: stop                     # no step size helps
        F, f, log = candidates[best], scores[best], logs[best]
    return F, f
```

**Why the line search.** Changing the forms changes the switching decisions, so the model is only accurate
near the current forms and a full step ($\eta = 1$) can overshoot. In the run in the README, $\eta = 1$ was
never the best step: the iterations accepted $\eta = \tfrac12, \tfrac12, \tfrac14$, and the fourth stopped.

**Guarantees.** With $f^{(0)}$ the official fitness of the stage-2 forms and $f^{(t)}$ the value accepted at
iteration $t$:

- *Monotone.* A candidate is accepted only if its **official** fitness is lower, so
  $f^{(0)} > f^{(1)} > \dots > f^{(t)}$.
- *Never worse than stage 2.* The result is $f^{(t)} \le f^{(0)}$.
- *Terminates.* At most $I$ iterations (10 by default). In practice it stops earlier, when no step size helps.

`tests/test_refine.py` checks the first two with a stand-in evaluator, and that the update makes each form
faster on the steps it drove while forms used fewer than 5 times are left alone.

**Cost.** The cost is counted in simulations of all 30 scenarios, because one costs 12-21 s in one process
(about 3.5 s on 11 processes), far more than the update:

$$
\text{simulations} = 1 + 3 \cdot (\text{iterations run}).
$$

The run in the README ran 4 iterations: $1 + 3 \cdot 4 = 13$ simulations, about 50 s on the worker pool. The
update costs $O(200\, N d)$ per iteration for the $N \approx 8\,700$ logged steps, under a second. With
stages 1 and 2, the whole of `solve.py` reaches 2.063 in about 2 minutes. A black-box search of the same 484
numbers needs far more simulations and is still behind (README, section 4).

## Stage 4: separable CMA-ES on the forms (`fastsim.py`, `cmaes.py`, `improve.py`)

**What is left.** Stages 2-3 fit the forms through *models* of the switching rules. Stage 4 searches the
remaining numbers directly against the simulation:

$$
\theta = \big[\, \underbrace{F_1, \dots, F_4}_{484 \text{ mask values}},\ \tau \,\big] \in \mathbb{R}^{485},
\qquad \min_{\theta}\ f\big(x(\theta)\big),
$$

where $x(\theta)$ is the stage-1 controller with these forms that morphs only below $\tau$ of top speed.

**Why a black-box search is affordable here.** ESA's code scores one rover in 12-21 s (one process), so the
29 568 evaluations of this stage would take about 4 days. `fastsim.BatchSim` re-implements the simulation on
tensors of shape [chromosomes $\times$ scenarios], exploiting what stage 1 guarantees (terrain path and
recurrence zero, so the network reduces to a few scalar operations per step). It scores 64 chromosomes in
about 3.5 s and gives the same per-scenario scores as ESA's code (`tests/test_fastsim.py`).

**Algorithm (sep-CMA-ES with an elitist wrapper).** Each generation draws $\lambda = 64$ samples from a normal
distribution with a *diagonal* covariance,

$$
\theta_k = m + \sigma\, D z_k, \qquad z_k \sim \mathcal{N}(0, I), \qquad D = \mathrm{diag}(d_1, \dots, d_{485}),
$$

scores them in one call of `BatchSim`, and moves the mean to the weighted average of the best $\mu = 32$:

$$
m \leftarrow \sum_{r=1}^{\mu} w_r\, \theta_{r:\lambda}, \qquad w_1 \ge \dots \ge w_\mu > 0,\ \ \sum_r w_r = 1,
$$

where $\theta_{r:\lambda}$ is the $r$-th best sample. The global step $\sigma$ follows the length of its
evolution path, and the scales $d_i$ follow rank-one and rank-$\mu$ updates of the diagonal only. The start
is $m = \theta_0$ (the stage-3 forms), $\sigma = 1$, $d_i = 0.3$ for the mask values and $0.1$ for $\tau$.

```
cmaes_refine(x0, minutes):
    best = argmin { f(x0), f(x(θ0)) }                 # the input is scored first
    while time is left:
        sample θ_1..θ_64, score them with BatchSim, update m, σ and D
        if min_k f(θ_k) < f(best): best = that sample   # strictly better only
    return best                                      # checked again with udp.fitness
```

**Why separable.** Full CMA-ES adapts an $n \times n$ covariance matrix: $O(n^2)$ memory and an $O(n^3)$
eigendecomposition every few generations. Keeping only the diagonal (`CMA_diagonal`) makes every generation
$O(\lambda n)$ for sampling and updating, plus the $\lambda$ simulations. With $n = 485$ the search cost is
negligible next to the simulations, and the diagonal model learns faster, which suits a budget of a few
hundred generations. The price: no correlations between mask values are learned.

**Guarantees.**

- *Never worse than stage 3.* The input is scored before the search and kept unless a sample is strictly
  better, so $f(\text{result}) \le f(x_0)$ (elitism outside CMA-ES; CMA-ES itself is not elitist).
- *Reproducible.* With a fixed seed and a fixed number of generations (`--generations`) the result is the
  same on any machine; with a time budget (`--minutes`) the number of generations depends on the machine.
- *Verified.* The returned vector is scored again with ESA's `udp.fitness`; the 30-minute run gives 2.0314
  (from 2.0628) after 462 generations and 29 568 evaluations.

**Cost.** Per generation: $\lambda = 64$ simulations in one batch (about 3.5 s) plus $O(\lambda n)$ for the
update. Three runs with different seeds and 100 generations each reach 2.0476-2.0498
(`results/cmaes_seeds.md`), so the gain does not depend on a lucky seed.

Stages 5-7 (curved routes) are described in [ADR-003](ADR-003-curved-routes.md) and in the README.
