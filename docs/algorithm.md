# The algorithm, stage by stage

The README gives the overview and the results. This page states each stage precisely: what it computes,
why it is correct, and what it costs. Code references are to `rovers/`.

Notation: a scenario has start `p0` and sample `g`; `d0 = |g - p0|`. A form `F` is an 11 x 11 mask, a
terrain patch `T` is the 11 x 11 view under the rover, and `V(F, T)` in (0, 1] is ESA's velocity factor
(the rover moves `V · v_max` per step). The fitness of a rover is the mean over the 30 scenarios of
`(T / T_min) · (1 + d / d0)`.

## Stage 1: steering by construction (`controller.py`)

**What it computes.** All 18 649 network parameters (weights, biases and the 7 integer choices), with no
search. The four masks are left to stages 2-4.

**The network.** ESA's controller reads the state vector
`s = [efficiency of the current form, cooldown / 9, bearing / π, distance, heading / 2π, one-hot form (4)]`,
the terrain view `L` and the previous latent vector `h`, and computes

```
x  = pool2(a3(conv2(pool1(a1(conv(L))))))        # terrain path
y  = a2(inp · s)                                  # state path
z  = a4(lin2 · x + lin3 · y)
h' = a5(lin4 · z + recurr · h)                     # latent, fed back at the next step
out = output · h'
mode_command  = out[0]                             # > 0: morph when allowed
angle_command = clamp(out[1], -1, 1)               # heading += MAX_DA · angle_command
```

**The construction.** All activations a1..a5 are set to Hardtanh, which is the identity on [-1, 1] and
maps 0 to 0. Every weight and bias is zero except

```
inp[0, 2] = 1,  lin3[0, 0] = 1,  lin4[0, 0] = 1,  output[1, 0] = 4        (steering)
output.bias[0] = 1                                                        (morph whenever allowed)
```

**Why it is exact.**

1. The terrain path is identically zero: `conv` and `conv2` have zero weights and biases, so every
   activation along that path is Hardtanh(0) = 0, and `lin2 · 0 = 0`. (A sigmoid would give 0.5 here, and
   the terrain would leak into the steering. That is why the activation choice matters.)
2. The recurrence is zero, so `h` has no effect and every step is computed from the current state alone.
3. On the steering channel, `y[0] = Hardtanh(s[2]) = s[2]` because |s[2]| ≤ 1, and the same holds in `z[0]`
   and `h'[0]`. So `angle_command = clamp(4 · s[2], -1, 1)`.
4. With `s[2] = bearing / π` and `MAX_DA = π/4`, the heading change is
   `π/4 · clamp(4 · bearing / π, -1, 1) = clamp(bearing, -π/4, π/4)`.

So the rover turns to face the sample exactly whenever the bearing is within 45°, and at the maximum rate
otherwise: pure pursuit, built from four weights of 1 and a gain of 4. Every rover starts facing east, so
after at most 4 turning steps (180° / 45°) it faces the sample and from then on drives straight at it: the
route is (almost) the segment from `p0` to `g`.

**Morphing.** `mode_command = 1 > 0` at every step, so the rover asks to morph whenever the 9-step cooldown
allows it. The simulator then picks the form with the highest `V` on the current terrain. Choosing the form
is left to the simulator. The search is only about *which four forms exist*, and that is stage 2.
(`build_controller(switch_threshold=τ)` gives the alternative "morph only when the current form runs
below τ of top speed": the efficiency `s[0]` is routed through `inp[1, 0]`, `lin3[1, 1]` and `lin4[1, 1]`
the same way, and the morph output becomes `50 · (τ - s[0])`.)

**Cost.** O(1): a fixed number of writes into the vector, no simulation. `tests/test_rovers.py` checks that
the steering is exact pure pursuit and that the rest of the network stays at zero.

**What it buys.** The terrain the rover will cross no longer depends on the masks; it is fixed by geometry.
That separates the 19 133-variable problem into a steering part (solved here) and a 484-variable mask part.

## Stage 2: the forms by clustering (`terrain.py`, `masks.py`)

**Input.** After stage 1 the route of every scenario is (almost) the segment `p0 → g`. `sample_all` takes
the 11 x 11 patch under the rover every `s = 6` px along each segment, rotated to the heading, with ESA's own
`extract_local_view`: `floor(d0 / s) + 1` patches per scenario, n = 8 262 in total. Equal spacing matters:
crossing a stretch of length `s` takes `s / (v_max · V)`, so the mean of `1 / V` over the patches is
proportional to the total driving time.

**Objective.** Choose k = 4 forms that minimise

```
J(F1..Fk) = (1/n) · sum_j  1 / V(F_a(j), T_j)          (1.0 = top speed on every patch)
```

where `a(j)` is the form that serves patch j. With `a(j) = argmax_i V(F_i, T_j)` this is k-means with the
time `1 / V` in place of the squared distance. The rover cannot change form for 9 steps after a morph, so the
patches are grouped into **windows** of `w = 10` consecutive patches of the same segment, and all patches of
a window share one form.

**Algorithm (Lloyd with k-means++ seeding).**

```
fit_masks(T[1..n], k, windows W, restarts R):
    best = none
    repeat R times:
        F = kmeans_pp(T, k)                 # first centre uniform; each next one sampled with
                                            # probability ∝ (1/max_i V(F_i, T_j) - 1)^2
        J_old = J(F)
        repeat up to 30 times:
            for each window w:              # assignment
                a(w) = argmin_i  sum_{j in w} 1 / V(F_i, T_j)
            for each form i:                # update
                C = patches with a(j) = i
                if C is empty: F_i = the slowest patch;  continue
                G = 150 Adam steps on mean_{T in C} 1/V(G, T), from the mean of C, kept inside the bounds
                if cost(G, C) < cost(F_i, C):  F_i = G
            if J_old - J(F) < 1e-4: stop
            J_old = J(F)
        keep F if J(F) < J(best)
    return best, forms ordered by use (form 0 = most used: the rover starts in form 0)
```

**Why it converges.** Write `J(F, a)` for the cost with forms F and assignment a.

1. *Assignment never increases J.* For fixed forms, each window independently takes the form with the
   smallest total time, which minimises its share of `J(F, ·)`; windows do not interact.
2. *Update never increases J.* A form is replaced only if the new form serves its own cluster faster, so
   `J(F', a) ≤ J(F, a)` with the assignment held fixed. The next assignment step can only lower it further.
   A form with an empty cluster serves no patch, so moving it changes nothing until it wins some window,
   which it does only if that lowers the cost.
3. *J is bounded below:* `V ≤ 1`, so `J ≥ 1`.

A non-increasing sequence that is bounded below converges, so the stopping rule `J_old - J < 10^-4` is
reached after finitely many iterations. As with every k-means, the limit is a local minimum, which is why
the best of R = 4 k-means++ restarts is kept. `tests/test_stage2.py` checks steps 1 and 2 on synthetic
patches, and that clustering recovers planted clusters.

**Cost.** One `V(F, T)` is O(d) with d = 121.

| Step | Cost per iteration |
|---|---|
| assignment (all forms x all patches, window sums) | O(n · k · d) |
| update (150 gradient steps over each cluster; clusters partition the patches) | O(150 · n · d) |
| k-means++ seeding (once per restart) | O(n · k² · d) |

So a full run costs O(R · I · 150 · n · d) with I ≤ 30 iterations, linear in the number of patches, and no
simulation at all. On the 8 262 patches it takes about 35 s. That is the step that turns "search 484
numbers with a 12-second simulator" into an ordinary clustering problem.
