"""Stage 5 controller: a different heading offset for every scenario, wired into the network.

Stages 1-4 drive straight at the sample. On some routes a slight curve crosses easier terrain,
so here the rover in scenario k keeps a constant angle ``offset_k`` between its heading and the
sample (``offset_k = 0`` is the straight line). The idea of per-scenario offsets latched in the
recurrent layer comes from team ML Actonauts' write-up of this challenge
(github.com/pinouche/morphing-rovers-esa); the construction below is our own.

How the network knows the scenario: at step 0 the rover always faces east (angle 0), so the
input ``angle_to_target / pi`` is a fixed number per scenario, its *code*. The 30 codes are all
different (closest pair about 0.0026 apart), so a staircase of steep neurons turns the code into
that scenario's offset. A recurrent neuron with weight 1 stores it on step 0 and keeps it for the
rest of the run. All layers use Hardtanh (the identity on [-1, 1]):

    h1  n0 = code, n1 = efficiency, n2 = n3 = hardtanh(100 * efficiency)  (0 on step 0, 1 after),
        n4.. = hardtanh(100 * (code - c_i)) for the midpoints c_i between sorted codes
    h2  copies of n0, n1; m2 = +1 on step 0 and -1 afterwards; m3.. = exact +-1 steps on step 0,
        forced to -1 afterwards
    h3  copies of m0, m1; k2 = latch (recurrent weight 1): input on step 0 = offset_k / pi,
        exactly 0 afterwards
    out mode = threshold - efficiency;  turn = gain * (angle/pi + offset_k/pi)

Offsets are rounded to multiples of 2^-12 pi, so every sum in the network is exact in float32
and the official evaluator reproduces the batched simulator bit for bit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from .chromosome import HARDTANH, MAXPOOL, Chromosome
from .official import load, scenarios

OFFSET_QUANTUM = 2.0 ** -12  # offsets / pi are multiples of this
STEP_GAIN = 100.0
STEER_GAIN = 4.0


def scenario_codes() -> np.ndarray:
    """``angle_to_target / pi`` as the network sees it on step 0 of each scenario (float32)."""
    mod = load()
    codes = []
    for m, s in scenarios():
        d = mod.SCENARIO_POSITIONS[m][s][2:4] - mod.SCENARIO_POSITIONS[m][s][0:2]
        angle = mod.minimal_angle_diff(math.atan2(d[1], d[0]), 0)  # the rover starts facing east
        codes.append(np.float32(angle / np.pi))
    return np.array(codes, dtype=np.float32)


def quantize_offsets(offsets: np.ndarray) -> np.ndarray:
    """Round heading offsets (radians) to the grid the wired network represents exactly."""
    return np.round(np.asarray(offsets, dtype=float) / np.pi / OFFSET_QUANTUM) * OFFSET_QUANTUM * np.pi


def wired_chromosome(masks: np.ndarray, offsets: np.ndarray, switch_threshold: float,
                     gain: float = STEER_GAIN) -> np.ndarray:
    """Masks + the heading-offset controller described above, clipped to the bounds."""
    codes = scenario_codes().astype(np.float64)
    u = quantize_offsets(offsets) / np.pi
    assert u.shape == codes.shape, f"need one offset per scenario ({len(codes)})"
    assert np.all(np.abs(u) < 1), "offsets must stay within (-pi, pi)"
    order = np.argsort(codes)
    sorted_codes, sorted_u = codes[order], u[order]
    mids = (sorted_codes[1:] + sorted_codes[:-1]) / 2
    n = len(mids)

    c = Chromosome()
    c.masks[...] = masks
    for name in c.names:
        c[name][...] = 0.0
    assert 4 + n <= c["inp.weight"].shape[0] and 3 + n <= c["lin3.weight"].shape[0]

    inp_w, inp_b = c["inp.weight"], c["inp.bias"]
    inp_w[0, 2] = 1.0                                  # n0 = code / angle to target
    inp_w[1, 0] = 1.0                                  # n1 = efficiency
    inp_w[2, 0] = inp_w[3, 0] = STEP_GAIN              # n2 = n3: 0 on step 0, 1 once moving
    for i, mid in enumerate(mids):                     # staircase over the codes
        inp_w[4 + i, 2] = STEP_GAIN
        inp_b[4 + i] = -STEP_GAIN * mid

    lin3_w, lin3_b = c["lin3.weight"], c["lin3.bias"]
    lin3_w[0, 0] = lin3_w[1, 1] = 1.0
    lin3_w[2, 2] = lin3_w[2, 3] = -STEP_GAIN           # m2 = +1 on step 0, -1 afterwards
    lin3_b[2] = 1.0
    for i in range(n):                                 # exact +-1 steps, forced to -1 after step 0
        lin3_w[3 + i, 4 + i] = STEP_GAIN
        lin3_w[3 + i, 2] = lin3_w[3 + i, 3] = -STEP_GAIN

    # latch input = sum_j alpha_j (m_j + 1): the lowest code's offset via m2, then each step adds its jump
    alpha = np.concatenate([[sorted_u[0]], np.diff(sorted_u)]) / 2
    lin4_w, lin4_b = c["lin4.weight"], c["lin4.bias"]
    lin4_w[0, 0] = lin4_w[1, 1] = 1.0
    lin4_w[2, 2:3 + n] = alpha
    lin4_b[2] = alpha.sum()
    c["recurr.weight"][2, 2] = 1.0                     # the latch keeps its value

    out_w, out_b = c["output.weight"], c["output.bias"]
    out_w[0, 1] = -1.0                                 # morph when efficiency < threshold
    out_b[0] = switch_threshold
    out_w[1, 0] = out_w[1, 2] = gain                   # turn towards angle + offset

    c.hyper[:] = [MAXPOOL, MAXPOOL, HARDTANH, HARDTANH, HARDTANH, HARDTANH, HARDTANH]
    return c.clip_to_bounds().x


def read_threshold(x: np.ndarray) -> float:
    """Morph threshold of a stage-1 or stage-5 chromosome (1.0 for 'always morph')."""
    c = Chromosome(x)
    weight = float(c["output.weight"][0, 1])
    return 1.0 if weight == 0 else float(c["output.bias"][0]) / -weight


def read_offsets(x: np.ndarray) -> np.ndarray:
    """Heading offset (radians) the network stores in each scenario: the latch after step 0."""
    mod = load()
    network = mod.Controller(np.asarray(x, dtype=float)[-(mod.NUM_NN_PARAMS + 7):])
    hidden = mod.NETWORK_SETUP["hidden_neurons"][1]
    offsets = []
    for code in scenario_codes():
        state = torch.tensor([0, 0, code, 1, 0, 1, 0, 0, 0], dtype=torch.float32)
        _, _, latent = network(torch.zeros(mod.VISIBLE_SIZE + 1, mod.VISIBLE_SIZE + 1), state, torch.zeros(hidden))
        offsets.append(float(latent[0, 2]) * np.pi)
    return quantize_offsets(np.array(offsets))


@dataclass
class ScanResult:
    x: np.ndarray                  # wired chromosome with the chosen offsets
    offsets: np.ndarray            # radians, one per scenario
    start: np.ndarray              # per-scenario fitness before the scan
    scores: np.ndarray             # per-scenario fitness after the scan (batched simulator)
    candidates: int                # offsets tried per scenario


def scan_offsets(sim, x: np.ndarray, coarse_deg: float = 1.0, max_deg: float = 85.0,
                 fine_points: int = 17, chunk: int = 48, log=print) -> ScanResult:
    """Stage 5: give every scenario its best heading offset, keeping x's forms and threshold.

    The 30 scenarios do not interact (each latch only acts in its own scenario), so one batch of
    runs serves all of them: every candidate offset is tried in every scenario at once, and each
    scenario keeps the offset that scored best there. First a coarse grid over
    [-max_deg, max_deg], then a fine grid of ``fine_points`` around each scenario's best. The
    current offset is always a candidate, so no scenario gets worse. ``sim`` is a
    ``rovers.fastsim.BatchSim``; the offsets are simulated on the input (``sim.run(offsets=...)``),
    which drives exactly like the wired network that is returned.
    """
    masks, threshold = Chromosome(x).masks, read_threshold(x)
    current = read_offsets(x)
    base = wired_chromosome(masks, np.zeros(len(current)), threshold)
    scen = np.arange(len(current))

    def evaluate(cands: np.ndarray) -> np.ndarray:        # [G, 30] radians -> fitness [G, 30]
        parts = np.array_split(cands, max(1, int(np.ceil(len(cands) / chunk))))
        return np.concatenate([sim.run(np.repeat(base[None], len(c), axis=0), offsets=c)["fitness"] for c in parts])

    best = current.copy()
    best_f = evaluate(best[None])[0]
    start = best_f.copy()
    coarse = quantize_offsets(np.radians(np.arange(-max_deg, max_deg + 1e-9, coarse_deg)))
    fine = np.radians(np.linspace(-coarse_deg, coarse_deg, fine_points))
    tried = 0
    for cands in (np.repeat(coarse[:, None], len(scen), axis=1), None):
        if cands is None:                                   # fine grid around each scenario's best so far
            cands = quantize_offsets(best[None, :] + fine[:, None])
        scores = evaluate(cands)
        k = scores.argmin(axis=0)
        better = scores[k, scen] < best_f
        best = np.where(better, cands[k, scen], best)
        best_f = np.where(better, scores[k, scen], best_f)
        tried += len(cands)
        log(f"[offsets] {len(cands):3d} candidates per scenario: mean fitness {best_f.mean():.4f}")

    x_new = wired_chromosome(masks, best, threshold)
    check = sim.run(x_new[None])["fitness"][0]
    assert np.array_equal(check, best_f), "the wired network must drive exactly like the simulated offsets"
    log(f"[offsets] {start.mean():.4f} -> {check.mean():.4f}")
    return ScanResult(x_new, best, start, check, tried)
