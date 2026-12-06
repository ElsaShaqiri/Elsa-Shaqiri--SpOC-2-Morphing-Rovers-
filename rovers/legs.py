"""Stage 7: routes of several legs and a morph threshold per scenario, wired into the network.

Stage 5 gives each scenario one constant angle between heading and sample. Here a route has up to
6 legs: the rover of scenario k starts with offset L0_k and adds D_kj once the distance left,
as a fraction d of the starting distance (an input of the network), drops below B_kj. Each
scenario also gets its own morph threshold. This extends ML Actonauts' per-scenario offsets
(github.com/pinouche/morphing-rovers-esa); the construction below is our own.

The network of stage 5 (``rovers.heading``) already turns the step-0 angle input into the
scenario's identity: 30 exact +-1 step neurons in hidden layer 1. Any number of latches in the
recurrent layer can read their own per-scenario value from those steps. Per switch point j:

    Dj, Bj   latches (offset change / pi, switch distance), held by recurrent weight 1
    sj = hardtanh(100 (Bj[t-1] - d[t]))     aj = hardtanh(100 sj[t-1])     cj = hardtanh(100 aj[t-1])
    zpj = hardtanh(Dj + 4 cj - 4),  zmj = hardtanh(Dj - 4 cj + 4)

The weights are bounded by 100, so one gate neuron is still fractional when |B - d| < 0.01;
three in a row are +-1 unless |B - d| < 1e-6. When cj = +1, zpj + zmj = 2 Dj; when cj is -1 or
0, they saturate at -1 and +1 and cancel. One neuron sums the legs,

    total[t] = L0 + sum_j (zpj[t-1] + zmj[t-1]) / 2,

which replaces stage 5's latch in the steering output. Every term is a multiple of 2^-13, so the
sum is exact in float32 in any order. The chain makes the switch act 4 steps late: the offset at
step t is ``L0 + sum_j Dj [d(t-4) < Bj]``, and ``rovers.fastsim`` simulates exactly that
(``run(legs=..., thresholds=...)``). One more latch holds the morph threshold, and the morph
output becomes ``threshold_k - efficiency``. With 5 switch points this uses all 40 neurons of
the recurrent layer: 4 + 7 * 5 + 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .chromosome import Chromosome
from .heading import STEER_GAIN, quantize_offsets, read_offsets, read_threshold, scenario_codes, wired_chromosome
from .official import load

B_QUANTUM = 2.0 ** -12     # switch distances and thresholds are multiples of this
GATE = 100.0               # largest weight the problem's bounds allow
DELAY = 4                  # steps between d crossing B and the new offset
MAX_SWITCHES = 5
MAX_OFFSET = np.radians(85.0)
TOTAL = 3                  # recurrent-layer row of the summed offset


def quantize(values) -> np.ndarray:
    return np.round(np.asarray(values, dtype=float) / B_QUANTUM) * B_QUANTUM


def _staircase(values: np.ndarray) -> tuple[np.ndarray, float]:
    """Weights on hidden-1 neurons m2..m31 and bias: the row's input is values[k] on step 0, 0 after."""
    order = np.argsort(scenario_codes().astype(np.float64))
    v = np.asarray(values, dtype=np.float64)[order]
    alpha = np.concatenate([[v[0]], np.diff(v)]) / 2
    return alpha, float(alpha.sum())


def wired_legs(masks: np.ndarray, L0: np.ndarray, D: np.ndarray, B: np.ndarray, thresholds: np.ndarray,
               gain: float = STEER_GAIN) -> np.ndarray:
    """Masks + the multi-leg controller: L0 [30] and D [30, J] in radians, B [30, J], thresholds [30]."""
    L0, D = quantize_offsets(L0), quantize_offsets(np.atleast_2d(D))
    B, thresholds = quantize(np.atleast_2d(B)), quantize(thresholds)
    S, J = D.shape
    assert B.shape == (S, J) and J <= MAX_SWITCHES
    assert np.all((thresholds >= 0) & (thresholds <= 1)) and np.all((B > 0) & (B < 1))
    c = Chromosome(wired_chromosome(masks, L0, 0.0, gain))
    n = S - 1                                          # step neurons of the stage-5 staircase
    inp_w, lin3_w = c["inp.weight"], c["lin3.weight"]
    lin4_w, lin4_b, rec, out_w = c["lin4.weight"], c["lin4.bias"], c["recurr.weight"], c["output.weight"]
    h1_d, h2_d = 4 + n, 3 + n                          # first free neurons of hidden layers 0 and 1
    assert not inp_w[h1_d].any() and not lin3_w[h2_d].any()
    inp_w[h1_d, 3] = 1.0                               # d, the distance ratio input
    lin3_w[h2_d, h1_d] = 1.0

    def latch(row, values):
        alpha, bias = _staircase(values)
        lin4_w[row, 2:3 + n] = alpha
        lin4_b[row] = bias
        rec[row, row] = 1.0

    latch(TOTAL, L0 / np.pi)                           # L0 on step 0; afterwards the recurrent terms:
    rec[TOTAL, TOTAL] = 0.0                            # not a latch itself, it re-sums every step:
    rec[TOTAL, 2] = 1.0                                # stage 5's latch holds L0
    for j in range(J):
        dl, bl, s, a, cc, zp, zm = 4 + 7 * j + np.arange(7)
        latch(dl, D[:, j] / np.pi)
        latch(bl, B[:, j])
        lin4_w[s, h2_d] = -GATE
        rec[s, bl] = GATE
        rec[a, s] = GATE
        rec[cc, a] = GATE
        rec[zp, dl] = rec[zm, dl] = 1.0
        rec[zp, cc], lin4_b[zp] = 4.0, -4.0
        rec[zm, cc], lin4_b[zm] = -4.0, 4.0
        rec[TOTAL, zp] = rec[TOTAL, zm] = 0.5
    thr_row = 4 + 7 * J
    latch(thr_row, thresholds)
    out_w[0, thr_row] = 1.0                            # morph when efficiency < threshold_k
    c["output.bias"][0] = 0.0
    out_w[1, 2] = 0.0
    out_w[1, TOTAL] = gain                             # turn towards angle + total offset
    return c.clip_to_bounds().x


def read_legs(x: np.ndarray):
    """(L0, D, B, thresholds) a wired_legs network stores in each scenario (its latches after step 0)."""
    mod = load()
    c = Chromosome(x)
    thr_row = int(np.flatnonzero(c["output.weight"][0] == 1.0)[0])
    J = (thr_row - 4) // 7
    network = mod.Controller(np.asarray(x, dtype=float)[-(mod.NUM_NN_PARAMS + 7):])
    hidden = mod.NETWORK_SETUP["hidden_neurons"][1]
    rows = []
    for code in scenario_codes():
        state = torch.tensor([0, 0, code, 1, 0, 1, 0, 0, 0], dtype=torch.float32)
        _, _, latent = network(torch.zeros(mod.VISIBLE_SIZE + 1, mod.VISIBLE_SIZE + 1), state, torch.zeros(hidden))
        rows.append(latent[0].detach().numpy().astype(float))
    lat = np.array(rows)
    D = quantize_offsets(lat[:, [4 + 7 * j for j in range(J)]] * np.pi)
    B = quantize(lat[:, [5 + 7 * j for j in range(J)]])
    return quantize_offsets(lat[:, TOTAL] * np.pi), D, B, quantize(lat[:, thr_row])


@dataclass
class LegsResult:
    x: np.ndarray            # wired chromosome
    theta: np.ndarray        # [30, J+1] offset of each leg (radians)
    B: np.ndarray            # [30, J] switch distances (fraction of the starting distance)
    thresholds: np.ndarray   # [30] morph thresholds
    start: np.ndarray        # per-scenario fitness of the input
    scores: np.ndarray       # per-scenario fitness of the result
    rounds: list             # mean fitness after each round
    candidates: int          # candidate rows simulated


class RouteSearch:
    """Each candidate row gives every scenario its own parameters; the scenarios do not interact,
    so after a batch each scenario keeps whichever row was best for it (never worse)."""

    def __init__(self, sim, masks, theta, B, thresholds, chunk=48):
        self.sim, self.chunk, self.candidates = sim, chunk, 0
        self.base = wired_chromosome(masks, np.zeros(len(theta)), 0.5)
        self.theta, self.B, self.thr = theta.copy(), B.copy(), thresholds.copy()
        self.f = self.evaluate(theta[None], B[None], thresholds[None])[0]

    def evaluate(self, TH, BB, TT) -> np.ndarray:
        out = []
        for i in range(0, len(TH), self.chunk):
            th, bb, tt = TH[i:i + self.chunk], BB[i:i + self.chunk], TT[i:i + self.chunk]
            out.append(self.sim.run(np.repeat(self.base[None], len(th), axis=0), delay=DELAY,
                                    legs=(th[..., 0], np.diff(th, axis=-1), bb), thresholds=tt)["fitness"])
        self.candidates += len(TH)
        return np.concatenate(out)

    def accept(self, TH=None, BB=None, TT=None) -> int:
        G = len(next(a for a in (TH, BB, TT) if a is not None))
        TH = np.repeat(self.theta[None], G, 0) if TH is None else TH
        BB = np.repeat(self.B[None], G, 0) if BB is None else BB
        TT = np.repeat(self.thr[None], G, 0) if TT is None else TT
        f = self.evaluate(TH, BB, TT)
        k, s = f.argmin(0), np.arange(f.shape[1])
        better = f[k, s] < self.f
        self.theta = np.where(better[:, None], TH[k, s], self.theta)
        self.B = np.where(better[:, None], BB[k, s], self.B)
        self.thr = np.where(better, TT[k, s], self.thr)
        self.f = np.where(better, f[k, s], self.f)
        return int(better.sum())

    def sweep(self, coarse: bool = True) -> None:
        """Scan the threshold, then each leg's offset, then each switch point, then the threshold again."""
        S, J = self.B.shape
        legs = np.radians(np.arange(-30, 30.01, 2.0) if coarse else np.arange(-4, 4.01, 0.5))
        moves = np.arange(-0.12, 0.1201, 0.02) if coarse else np.arange(-0.02, 0.0201, 0.004)
        thr = np.arange(-0.3, 0.3001, 0.02) if coarse else np.arange(-0.03, 0.0301, 0.005)
        self.accept(TT=quantize(np.clip(self.thr[None] + thr[:, None], 0, 1)))
        for k in range(J + 1):
            TH = np.repeat(self.theta[None], len(legs), axis=0)
            TH[:, :, k] = quantize_offsets(np.clip(self.theta[None, :, k] + legs[:, None], -MAX_OFFSET, MAX_OFFSET))
            self.accept(TH=TH)
        for j in range(J):
            hi = (self.B[:, j - 1] if j > 0 else np.ones(S)) - 0.01
            lo = (self.B[:, j + 1] if j + 1 < J else np.zeros(S)) + 0.01
            BB = np.repeat(self.B[None], len(moves), axis=0)
            BB[:, :, j] = quantize(np.clip(self.B[None, :, j] + moves[:, None], lo, hi))
            self.accept(BB=BB)
        self.accept(TT=quantize(np.clip(self.thr[None] + thr[:, None], 0, 1)))

    def jitter(self, n: int, sd_deg: float, rng: np.random.Generator) -> int:
        """n random rows around the current parameters (all of them at once, per scenario)."""
        S, J = self.B.shape
        TH = quantize_offsets(np.clip(self.theta[None] + rng.normal(0, np.radians(sd_deg), (n, S, J + 1)),
                                      -MAX_OFFSET, MAX_OFFSET))
        BB = np.sort(np.clip(self.B[None] + rng.normal(0, sd_deg / 150, (n, S, J)), 0.02, 0.98), axis=-1)[..., ::-1]
        TT = quantize(np.clip(self.thr[None] + rng.normal(0, sd_deg / 100, (n, S)), 0, 1))
        return self.accept(TH, quantize(BB), TT)


def search_legs(sim, x: np.ndarray, switches: int = MAX_SWITCHES, rounds: int = 3, seed: int = 7,
                log=print) -> LegsResult:
    """Stage 7 from a stage-5/6 chromosome x: same forms, its offsets as the first guess for every leg."""
    rng = np.random.default_rng(seed)
    masks = Chromosome(x).masks.copy()
    offsets = read_offsets(x)
    S = len(offsets)
    theta = np.repeat(offsets[:, None], switches + 1, axis=1)
    B = np.tile(quantize(np.linspace(1, 0, switches + 2)[1:-1]), (S, 1))
    thresholds = np.full(S, quantize(min(read_threshold(x), 1.0)))
    start = sim.run(x[None])["fitness"][0]
    search = RouteSearch(sim, masks, theta, B, thresholds)
    if not np.array_equal(search.f, start):   # only if a threshold above 1 had to be cut to 1
        log(f"[legs] note: rebuilt input scores {search.f.mean():.4f}, input {start.mean():.4f}")
    means = []
    for r in range(rounds):
        before = search.f.mean()
        for _ in range(6):
            mean = search.f.mean()
            search.sweep(coarse=True)
            if mean - search.f.mean() < 2e-4:
                break
        search.sweep(coarse=False)
        for sd in (6, 3, 1.5, 1.5, 0.75, 0.75):
            search.jitter(192, sd, rng)
        means.append(round(float(search.f.mean()), 4))
        log(f"[legs] round {r + 1}: {before:.4f} -> {search.f.mean():.4f} ({search.candidates} candidate rows)")

    x_new = wired_legs(masks, search.theta[:, 0], np.diff(search.theta, axis=1), search.B, search.thr)
    check = sim.run(x_new[None])["fitness"][0]
    assert np.array_equal(check, search.f), "the wired network must drive exactly like the simulated legs"
    log(f"[legs] {start.mean():.4f} -> {check.mean():.4f}")
    return LegsResult(x_new, search.theta, search.B, search.thr, start, check, means, search.candidates)
