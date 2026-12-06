"""check_planning_eval: offline-planning confound diagnostic.

Offline quantities (always): model cost of CEM vs real-action replay, CEM's distance to the
recorded actions, and the SAME distance for a null (actions recorded at a different anchor).
A CEM cost below replay shows only that replay is not a floor on MODEL cost (the model is
imperfect and CEM minimises it). The deciding quantity is the simulator error, available when
a `simulator` (see dlejepa.closed_loop.Sim) is passed."""
import numpy as np
import torch

from dlejepa.cem_planning import CEMConfig, cem_plan
from dlejepa.data_mimicgen import encode_frames


def pick_anchors(bundle, k, horizon, seed):
    cand = [(d, t) for d in bundle.VAL_DEMOS
            for t in range(bundle.DEMO_START[d], bundle.DEMO_START[d + 1] - horizon - 1)]
    idx = np.random.RandomState(seed).choice(len(cand), min(k, len(cand)), replace=False)
    return [(int(cand[i][0]), int(cand[i][1])) for i in idx]


@torch.no_grad()
def model_error(pred, dec, z0, actions, eef_idx, goal):
    z = z0.unsqueeze(0)
    for a in actions:
        z = pred(z, a.unsqueeze(0))
    return float((dec(z)[0, eef_idx] - goal).norm())


@torch.no_grad()
def cem_prior_plan(pred, dec, z0, goal, eef_idx, lo, hi, mu, sd, cfg, weight, device):
    """CEM with a penalty for leaving the data's action distribution."""
    lo, hi, mu, sd = (torch.as_tensor(x, dtype=torch.float32, device=device) for x in (lo, hi, mu, sd))
    A = len(lo)
    g = torch.Generator().manual_seed(cfg.seed)
    mean, std = mu.repeat(cfg.horizon, 1), sd.repeat(cfg.horizon, 1)
    for _ in range(cfg.iterations):
        s = mean + std * torch.randn(cfg.population, cfg.horizon, A, generator=g).to(device)
        s = torch.max(torch.min(s, hi), lo)
        z = z0.expand(cfg.population, -1)
        cost = torch.zeros(cfg.population, device=device)
        for h in range(cfg.horizon):
            z = pred(z, s[:, h])
            cost += ((dec(z)[:, eef_idx] - goal) ** 2).sum(1)
        cost = cost / cfg.horizon + weight * (((s - mu) / sd) ** 2).mean((1, 2))
        el = s[cost.topk(cfg.n_elite, largest=False).indices]
        mean, std = el.mean(0), el.std(0).clamp(min=1e-3)
    return mean


def kinematic_plan(bundle, t0, horizon, lo, hi):
    """No learned model: least-squares inversion of the fixed action->EEF map W_cal."""
    disp = (bundle.PROP_N[t0 + horizon] - bundle.PROP_N[t0])[bundle.EEF_IDX] / horizon
    a = np.linalg.lstsq(bundle.W_CAL.T, disp, rcond=None)[0]
    return np.clip(np.tile(a, (horizon, 1)), lo, hi).astype(np.float32)


def check_planning_eval(encoder, predictor, decoder, bundle, k_anchors=200, horizon=8,
                        seed=1234, prior_weight=0.05, simulator=None, device="cpu"):
    """Returns {'per_anchor': [...], 'summary': {...}, 'verdict': str}."""
    anchors = pick_anchors(bundle, k_anchors, horizon, seed)
    tr = bundle.ACT[bundle.TRAIN_FRAMES]
    lo, hi = tr.min(0), tr.max(0)
    mu, sd = tr.mean(0), np.maximum(tr.std(0), 1e-3)
    rng_l2 = float(np.linalg.norm(hi - lo))
    eef = torch.as_tensor(bundle.EEF_IDX, dtype=torch.long, device=device)
    Z = torch.as_tensor(encode_frames(encoder, bundle, [t for _, t in anchors], device),
                        dtype=torch.float32, device=device)
    rows = []
    for i, (d, t0) in enumerate(anchors):
        goal = torch.as_tensor(bundle.PROP_N[t0 + horizon][bundle.EEF_IDX], device=device)
        real = bundle.ACT[t0:t0 + horizon]
        other = anchors[(i + 1) % len(anchors)][1]
        cfg = CEMConfig(horizon=horizon, seed=seed + i)
        plans = {
            "replay": real,
            "cem": cem_plan(predictor, decoder, Z[i], goal, eef, lo, hi, cfg, device)[0].cpu().numpy(),
            "cem_prior": cem_prior_plan(predictor, decoder, Z[i], goal, eef, lo, hi, mu, sd, cfg,
                                        prior_weight, device).cpu().numpy(),
            "kinematic": kinematic_plan(bundle, t0, horizon, lo, hi),
            "shuffled": bundle.ACT[other:other + horizon],
            "zero": np.zeros_like(real),
        }
        row = {"demo": int(d), "t0": int(t0)}
        for name, a in plans.items():
            a = np.asarray(a, dtype=np.float32)
            row[f"{name}/model_err"] = model_error(predictor, decoder, Z[i],
                                                   torch.tensor(a, device=device), eef, goal)
            row[f"{name}/act_dist_pct"] = float(100 * np.linalg.norm(a - real, axis=1).mean() / rng_l2)
            if simulator is not None:
                row.update({f"{name}/{k}": v for k, v in simulator.rollout(bundle, d, t0, a).items()})
        rows.append(row)
    keys = [k for k in rows[0] if "/" in k]
    s = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    s.update({k + "/median": float(np.median([r[k] for r in rows])) for k in keys})
    below = s["cem/model_err"] < s["replay/model_err"]
    if simulator is None:
        verdict = ("INCONCLUSIVE: CEM model cost below replay; needs simulator" if below
                   else "INCONCLUSIVE: offline numbers cannot certify control")
    elif s["replay/sim_err_m/median"] > 0.01:
        verdict = "INVALID SIMULATOR SETUP: real-action replay misses the recorded goal by >1 cm"
    else:
        gain = s["zero/sim_err_m"] - s["cem/sim_err_m"]
        verdict = ("CEM no better than doing nothing in the simulator" if gain <= 0
                   else "CEM makes real progress in the simulator")
        if below and s["cem/sim_err_m"] > s["replay/sim_err_m"]:
            verdict += "; offline ranking (CEM beats replay) is REFUTED"
    return {"per_anchor": rows, "summary": s, "verdict": verdict}
