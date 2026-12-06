"""Batched copy of the official simulator: many chromosomes x all 30 scenarios in one process.

The official evaluator runs one rover on one scenario at a time (about 3.3 s per chromosome on
11 processes). Search methods such as CMA-ES need thousands of evaluations, so this module
re-implements ``Rover.update_rover_state`` and ``morphing_rover_UDP.run_single_scenario`` step by
step on tensors of shape [scenarios, chromosomes]:

  * the network runs for every chromosome at once (einsum for the dense layers, grouped
    convolutions so each chromosome keeps its own filters);
  * the 11 x 11 mode view is cut out with one batched ``grid_sample`` using the same affine
    grid torchvision's ``rotate`` builds;
  * when the convolution weights are all zero (as in our controllers), the landscape path of the
    network is a constant and the rotation only reads a 21 x 21 window around the rover, so only
    that window is copied from the height map.

For such conv-free networks the result is identical to the official code, scenario by scenario
(``tests/test_fastsim.py``). With non-zero convolution weights, batched convolutions round
differently in the last bits, so final scores should always be confirmed with ``udp.fitness``.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .chromosome import N_HYPER, N_MASK_PARAMS, layout
from .official import load

mr = load()

ACTIVATIONS = [torch.sigmoid, F.hardsigmoid, torch.tanh, F.hardtanh, F.softsign, F.softplus, F.relu]
POOLS = [F.max_pool2d, F.avg_pool2d]

VIEW = mr.VISIBLE_SIZE + 1               # 89: side of the rover's view
HALF = mr.VIEW_LEFT                      # 44
MHALF = mr.MODE_VIEW_LEFT                # 5
MCENTRE = MHALF * mr.MASK_SIZE + MHALF   # centre pixel of a flattened 11 x 11 view
WIN = 10                                 # half-size of the window the mode-view rotation reads
ROT_SCALE = 0.5 * VIEW                   # torchvision normalises the grid by half the image size


def velocity(form: torch.Tensor, view: torch.Tensor) -> torch.Tensor:
    """``velocity_function`` of the official code over the last axis (flattened 11 x 11 masks)."""
    f_norm = form.norm(dim=-1)
    v_norm = view.norm(dim=-1)
    luminance = (2 * f_norm * v_norm + mr.EPS_C) / (f_norm ** 2 + v_norm ** 2 + mr.EPS_C)
    distance = (2 - (form / f_norm.unsqueeze(-1) - view / v_norm.unsqueeze(-1)).norm(dim=-1)) * 0.5
    metric = (1 - distance * luminance.sqrt()) * 2
    return 1. / (1 + metric ** 3)


class BatchSim:
    """``BatchSim().fitness(X)`` scores chromosomes X [P, 19133] like ``udp.fitness`` would."""

    def __init__(self):
        env = mr.udp.env
        sizes = [list(s) for s in env.heightmap_sizes]
        h_max = max(s[0] for s in sizes)
        w_max = max(s[1] for s in sizes)
        self.stack = torch.zeros(len(sizes), h_max, w_max)
        for i, hm in enumerate(env.heightmaps):
            self.stack[i, :hm.shape[0], :hm.shape[1]] = hm

        maps, starts, targets = [], [], []
        for m in range(mr.MAPS_PER_EVALUATION):
            for s in range(mr.SCENARIOS_PER_MAP):
                maps.append(m)
                starts.append(mr.SCENARIO_POSITIONS[m][s][0:2])
                targets.append(mr.SCENARIO_POSITIONS[m][s][2:4])
        self.n_scen = len(maps)
        self.map_id = torch.tensor(maps)
        self.start = torch.stack(starts)
        self.target = torch.stack(targets)
        self.height = torch.tensor([sizes[m][0] for m in maps])
        self.width = torch.tensor([sizes[m][1] for m in maps])

        # Output pixels of the rotated view that make up the 11 x 11 mode view (x = column, y = row)
        coords = torch.arange(-MHALF, MHALF + 1, dtype=torch.float32)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        self.base_grid = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1).view(1, -1, 3)
        # Flat-index offsets into self.stack for the full 89 x 89 view and for the central window
        # the rotation actually reads (|offset| <= 5*sqrt(2) plus one bilinear neighbour)
        off = torch.arange(-HALF, HALF + 1)
        self.view_offsets = (off[:, None] * w_max + off[None, :]).reshape(-1)
        win = torch.arange(-WIN, WIN + 1)
        self.win_offsets = (win[:, None] * w_max + win[None, :]).reshape(-1)

    # ------------------------------------------------------------------ network
    def _decode(self, X: np.ndarray):
        P = X.shape[0]
        hyper = np.asarray(X[:, -N_HYPER:], dtype=float).astype(int)
        assert (hyper == hyper[0]).all(), "all chromosomes in a batch must share the 7 hyper-parameters"
        h = hyper[0]
        net = {"pool1": POOLS[h[0]], "pool2": POOLS[h[1]],
               "act1": ACTIVATIONS[h[2]], "act2": ACTIVATIONS[h[3]], "act3": ACTIVATIONS[h[4]],
               "act4": ACTIVATIONS[h[5]], "act5": ACTIVATIONS[h[6]]}
        Xt = torch.tensor(np.asarray(X), dtype=torch.float32)
        index, _ = layout()
        for name, (start, shape) in index.items():
            n = int(np.prod(shape))
            net[name] = Xt[:, start:start + n].reshape((P,) + shape)
        net["conv_off"] = bool((net["conv.weight"] == 0).all())
        masks = Xt[:, :N_MASK_PARAMS].reshape(P, mr.NUMBER_OF_MODES, mr.MASK_SIZE ** 2)
        return net, masks

    @staticmethod
    def _linear(x, w, b=None):
        # x [S, P, in], w [P, out, in], b [P, out]
        y = torch.einsum("spi,poi->spo", x, w)
        return y if b is None else y + b

    def _conv_features(self, net, landscape):
        # landscape [S', P, 89, 89] -> [S', P, CONV_SIZE]; grouped convolutions give each
        # chromosome its own filters
        S, P = landscape.shape[:2]
        w1 = net["conv.weight"].reshape(P * 8, 1, mr.MASK_SIZE, mr.MASK_SIZE)
        x = F.conv2d(landscape, w1, net["conv.bias"].reshape(-1), stride=2, groups=P)
        x = net["pool1"](net["act1"](x), 2)
        w2 = net["conv2.weight"].reshape(P * 16, 8, 4, 4)
        x = F.conv2d(x, w2, net["conv2.bias"].reshape(-1), stride=2, groups=P)
        x = net["pool2"](net["act3"](x), 2)
        return x.reshape(S, P, -1)

    def _forward(self, net, landscape, state, latent):
        if net["conv_off"]:
            conv = net["conv_const"]  # without conv weights the landscape path is a constant
        else:
            conv = self._conv_features(net, landscape)
        y = net["act2"](self._linear(state, net["inp.weight"], net["inp.bias"]))
        x = self._linear(conv, net["lin2.weight"]) + self._linear(y, net["lin3.weight"], net["lin3.bias"])
        x = net["act4"](x)
        x = self._linear(x, net["lin4.weight"], net["lin4.bias"]) + self._linear(latent, net["recurr.weight"])
        xlat = net["act5"](x)
        out = self._linear(xlat, net["output.weight"], net["output.bias"])
        return out[..., 0], torch.clamp(out[..., 1], min=-1, max=1), xlat

    # ------------------------------------------------------------------ simulation
    @torch.no_grad()
    def run(self, X, record: bool = False, offsets=None, legs=None, thresholds=None, delay: int = 4) -> dict:
        """Simulate chromosomes X [P, 19133] on all scenarios.

        ``offsets`` (radians, shape [P, 30] or anything that broadcasts to it) are added to the
        network's angle-to-target input, so a straight-to-the-sample controller holds that angle
        to the sample instead (stage 5). This only simulates the effect, for searching offsets
        quickly: the chromosome itself is unchanged until the offsets are wired into its network
        (``rovers.heading.wired_chromosome``), which then drives the same routes.

        ``legs = (L0, D, B)`` does the same for routes of several legs (stage 7, ``rovers.legs``):
        L0 [P, 30] and D [P, 30, J] in radians, B [P, 30, J] distance ratios. The offset at step t is
        ``L0 + sum_j D_j * [d(t - delay) < B_j]``, d = distance left / starting distance, as the
        wired network computes it. ``thresholds`` [P, 30] replace the network's morph decision by
        "morph when the efficiency is below the scenario's threshold".

        Returns per-scenario 'fitness', 'd' and 'T' as arrays [P, 30], plus 'traj'
        [steps + 1, 30, P, 2] if ``record``.
        """
        X = np.atleast_2d(X)
        net, masks = self._decode(X)
        P, S = X.shape[0], self.n_scen
        if offsets is not None:   # [S, P] in float32, as offset / pi like the angle input itself
            offsets = torch.as_tensor(np.broadcast_to(np.asarray(offsets, dtype=float), (P, S)).T / np.pi,
                                      dtype=torch.float32)
        if legs is not None:    # [S, P] and [S, P, J], offsets as offset / pi (exact multiples of 2^-12)
            L0, D, B = (np.asarray(v, dtype=float) for v in legs)
            J = D.shape[-1]
            L0 = torch.as_tensor(np.broadcast_to(L0, (P, S)).T / np.pi, dtype=torch.float32)
            D = torch.as_tensor(np.broadcast_to(D, (P, S, J)).transpose(1, 0, 2) / np.pi, dtype=torch.float32)
            B = torch.as_tensor(np.broadcast_to(B, (P, S, J)).transpose(1, 0, 2), dtype=torch.float32)
            d_seen = []
        if thresholds is not None:
            thresholds = torch.as_tensor(np.broadcast_to(np.asarray(thresholds, dtype=float), (P, S)).T,
                                         dtype=torch.float32)
        all_masks = masks.unsqueeze(0).expand(S, P, -1, -1)            # [S, P, 4, 121]

        map_id = self.map_id[:, None].expand(S, P)
        H = self.height[:, None].expand(S, P)
        W = self.width[:, None].expand(S, P)
        target = self.target[:, None, :].expand(S, P, 2)
        pos = self.start[:, None, :].expand(S, P, 2).clone()
        angle = torch.zeros(S, P, dtype=torch.float64)
        mode = torch.zeros(S, P, dtype=torch.long)
        cooldown = torch.zeros(S, P, dtype=torch.long)
        mode_eff = torch.zeros(S, P)
        latent = torch.zeros(S, P, mr.NETWORK_SETUP["hidden_neurons"][1])

        dvec = target - pos
        orig_dist = dvec.norm(dim=-1)
        min_time = orig_dist / mr.MAX_VELOCITY
        active = torch.ones(S, P, dtype=torch.bool)
        d_res = torch.zeros(S, P)
        T_res = torch.zeros(S, P)
        traj = [pos.clone()] if record else None
        eye = torch.eye(mr.NUMBER_OF_MODES)
        lo = mr.MIN_BORDER_DISTANCE
        flat_stack = self.stack.reshape(-1)
        _, h_max, w_max = self.stack.shape
        conv_off = net["conv_off"]
        rover_view = None
        if conv_off:
            net["conv_const"] = self._conv_features(net, torch.zeros(1, P, VIEW, VIEW)).expand(S, P, -1)
            # The rotation only reads the central window, so the rest of the view can stay zero
            hslice = torch.zeros(S, P, VIEW, VIEW)

        for t in range(mr.SIM_TIME_STEPS):
            # --- Environment.extract_local_view
            col = torch.round(pos[..., 0]).long()
            row = H - torch.round(pos[..., 1]).long()
            col = col.clamp(HALF, w_max - HALF - 1)  # only matters for rovers that have finished
            row = row.clamp(HALF, h_max - HALF - 1)
            centre = (map_id * h_max + row) * w_max + col
            if conv_off:
                window = flat_stack[centre[..., None] + self.win_offsets]
                hslice[..., HALF - WIN:HALF + WIN + 1, HALF - WIN:HALF + WIN + 1] = \
                    window.view(S, P, 2 * WIN + 1, 2 * WIN + 1)
            else:
                hslice = flat_stack[centre[..., None] + self.view_offsets].view(S, P, VIEW, VIEW)
                rover_view = (hslice - hslice[..., HALF:HALF + 1, HALF:HALF + 1]) / 255.

            rot_deg = 90 - angle / np.pi * 180
            r = (-rot_deg) * (math.pi / 180.0)                         # math.radians(-angle) in rotate
            c, s = torch.cos(r).float(), torch.sin(r).float()
            # torchvision's theta is [[c, s, 0], [-s, c, 0]]; the grid uses its transpose
            theta = torch.stack([torch.stack([c, -s], -1), torch.stack([s, c], -1),
                                 torch.zeros(S, P, 2)], dim=-2) / ROT_SCALE   # [S, P, 3, 2]
            grid = torch.bmm(self.base_grid.expand(S * P, -1, -1), theta.reshape(S * P, 3, 2))
            grid = grid.reshape(S * P, 2 * MHALF + 1, 2 * MHALF + 1, 2)
            mview = F.grid_sample(hslice.reshape(S * P, 1, VIEW, VIEW), grid, mode="bilinear",
                                  padding_mode="zeros", align_corners=False)
            mview = mview.reshape(S, P, -1)
            mview = mview - mview[..., MCENTRE:MCENTRE + 1] + 1

            # --- Rover.update_rover_state
            angle_to_sample = torch.atan2(dvec[..., 1].double(), dvec[..., 0].double())
            dist_ratio = dvec.norm(dim=-1) / orig_dist
            adiff = torch.remainder(angle_to_sample - angle + np.pi, 2 * np.pi) - np.pi
            angle_input = (adiff / np.pi).float()
            if offsets is not None:
                # added in float32 after rounding the angle, exactly as the wired network adds its latch
                # (adding in float64 and rounding once can differ in the last bit)
                angle_input = angle_input + offsets
            if legs is not None:
                d_seen.append(dist_ratio.float())
                offset = L0
                if len(d_seen) > delay:
                    offset = L0 + (D * (d_seen[-1 - delay][..., None] < B).float()).sum(-1)
                angle_input = angle_input + offset
            state = torch.cat([torch.stack([mode_eff, (cooldown / mr.MODE_COOLDOWN).float(),
                                            angle_input, dist_ratio,
                                            (angle / np.pi / 2).float()], -1),
                               eye[mode]], dim=-1)
            mode_cmd, ang_cmd, new_latent = self._forward(net, rover_view, state, latent)
            if thresholds is not None:
                mode_cmd = thresholds - state[..., 0]

            cur_form = torch.gather(all_masks, 2, mode[..., None, None].expand(S, P, 1, all_masks.shape[-1]))
            vf = velocity(cur_form.squeeze(2), mview)

            switch = active & (cooldown == 0) & (mode_cmd > 0)
            if switch.any():
                best = velocity(all_masks, mview.unsqueeze(2)).argmax(-1)
                changed = switch & (best != mode)
                cooldown = torch.where(changed, mr.MODE_COOLDOWN + 1, cooldown)
                mode = torch.where(switch, best, mode)
            cooldown = torch.where(active & (cooldown > 0), cooldown - 1, cooldown)

            direction = torch.stack([torch.cos(angle), torch.sin(angle)], -1).float()
            new_pos = pos + (mr.MAX_DV * vf).unsqueeze(-1) * direction
            new_angle = angle + mr.MAX_DA * ang_cmd.double()
            pos = torch.where(active[..., None], new_pos, pos)
            angle = torch.where(active, new_angle, angle)
            mode_eff = torch.where(active, vf, mode_eff)
            latent = torch.where(active[..., None], new_latent, latent)

            # --- morphing_rover_UDP.run_single_scenario checks
            dvec = target - pos
            cur_dist = dvec.norm(dim=-1)
            inside = (lo <= pos[..., 0]) & (pos[..., 0] <= W - lo) & (lo <= pos[..., 1]) & (pos[..., 1] <= H - lo)
            left = active & ~inside
            d_res = torch.where(left, cur_dist / orig_dist, d_res)
            T_res = torch.where(left, mr.MAX_TIME / min_time, T_res)
            reached = active & inside & (cur_dist <= mr.SAMPLE_RADIUS)
            d_res = torch.where(reached, torch.zeros_like(d_res), d_res)
            T_res = torch.where(reached, t * mr.DELTA_TIME / min_time, T_res)
            active = active & ~left & ~reached
            if record:
                traj.append(pos.clone())
            if not active.any():
                break

        d_res = torch.where(active, cur_dist / orig_dist, d_res)
        T_res = torch.where(active, mr.MAX_TIME / min_time, T_res)
        fitness = (1 + d_res) * T_res
        out = {"fitness": fitness.T.numpy().astype(float), "d": d_res.T.numpy(), "T": T_res.T.numpy()}
        if record:
            out["traj"] = torch.stack(traj).numpy()
        return out

    def fitness(self, X) -> np.ndarray:
        """Mean fitness per chromosome, shape [P]."""
        return self.run(X)["fitness"].mean(axis=1)
