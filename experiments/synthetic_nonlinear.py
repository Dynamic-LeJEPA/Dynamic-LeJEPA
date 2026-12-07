"""Synthetic nonlinear check of the placement ordering (reviewer point a).

A controlled latent world with anisotropic transition noise is observed through
a fixed nonlinear map; encoders are two-hidden-layer MLPs trained as in Phase 3:
prediction + SIGReg+ + decoder reconstruction of a proprioceptive read-out, with
(i) no physics, (ii) a kinematic residual on the DECODED read-out, or
(iii) the same residual on the LATENT. Reports covariance d_eff on held-out data.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from dlejepa.sigreg import SIGRegPlus
from dlejepa.metrics import compute_effective_dim_from_embeddings

M, D, K, P = 24, 96, 32, 6          # state, observation, latent, proprio dims


def world(seed):
    g = np.random.RandomState(1000 + seed)
    W1 = g.randn(D, M) / np.sqrt(M); W2 = g.randn(D, D) / np.sqrt(D)
    noise = np.exp(np.linspace(np.log(0.02), np.log(1.0), M))       # anisotropic Q
    g.shuffle(noise)
    return W1, W2, noise


def sample(W1, W2, noise, n, g):
    s = g.randn(n, M)
    def step(s, u):
        s2 = 0.9 * s
        s2[:, :P] = s[:, :P] + 0.5 * u
        return s2 + g.randn(n, M) * noise
    u1, u2 = g.randn(n, P), g.randn(n, P)
    s1 = step(s, u1); s2 = step(s1, u2)
    obs = lambda s: np.tanh(np.tanh(s @ W1.T) @ W2.T)
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    return dict(x0=T(obs(s)), x1=T(obs(s1)), x2=T(obs(s2)), p0=T(s[:, :P]),
                p1=T(s1[:, :P]), p2=T(s2[:, :P]), u=T(u1))


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, o))


def run(mode, seed, steps, bs, wphys, wsig):
    torch.manual_seed(seed); g = np.random.RandomState(seed)
    W1, W2, noise = world(seed)
    tr = sample(W1, W2, noise, 20000, g); te = sample(W1, W2, noise, 4000, g)
    enc, pred, dec = mlp(D, K), mlp(K + P, K), mlp(K, P)
    Mp = nn.Linear(P, K, bias=False)
    sig = SIGRegPlus(K, 128, 1.0, 1.0)
    ps = list(enc.parameters()) + list(pred.parameters()) + list(dec.parameters())
    if mode == "encoder_physics": ps += list(Mp.parameters())
    opt = torch.optim.AdamW(ps, lr=1e-3, weight_decay=1e-5)
    for _ in range(steps):
        i = torch.randint(0, 20000, (bs,))
        z0, z1, z2 = enc(tr["x0"][i]), enc(tr["x1"][i]), enc(tr["x2"][i])
        u = tr["u"][i]
        l_pred = F.mse_loss(pred(torch.cat([z1, u], 1)), z2)
        l_sig = sig(torch.cat([z0, z1, z2], 0))
        q0, q1, q2 = dec(z0), dec(z1), dec(z2)
        l_rec = (F.mse_loss(q0, tr["p0"][i]) + F.mse_loss(q1, tr["p1"][i]) + F.mse_loss(q2, tr["p2"][i])) / 3
        l_phys = torch.zeros(())
        if mode == "decoder_physics":
            l_phys = ((q2 - q1) - 0.5 * u).pow(2).mean() + (q2 - 2 * q1 + q0).pow(2).mean()
        elif mode == "encoder_physics":
            l_phys = ((z2 - z1) - Mp(u)).pow(2).mean() + (z2 - 2 * z1 + z0).pow(2).mean()
        loss = l_pred + wsig * l_sig + l_rec + (wphys if mode != "no_physics" else 0.0) * l_phys
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        z = enc(te["x1"]).numpy(); z2 = enc(te["x2"])
    m = compute_effective_dim_from_embeddings(z)
    return {"mode": mode, "seed": seed, "d_eff": m["d_eff"], "scale_ratio": m["scale_ratio"],
            "pred_mse": float(F.mse_loss(pred(torch.cat([torch.tensor(z), te["u"]], 1)), z2))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=256); ap.add_argument("--wphys", type=float, default=10.0)
    ap.add_argument("--wsig", type=float, default=20.0); ap.add_argument("--out", default="results/synthetic_nonlinear.json")
    a = ap.parse_args(); res = []
    if os.path.exists(a.out): res = json.load(open(a.out))
    done = {(r["mode"], r["seed"]) for r in res}
    for s in range(a.seeds):
        for m in ["no_physics", "decoder_physics", "encoder_physics"]:
            if (m, s) in done: continue
            t = time.time(); r = run(m, s, a.steps, a.bs, a.wphys, a.wsig); res.append(r)
            print(f"{m:16s} seed {s}: d_eff {r['d_eff']:.4f} pred {r['pred_mse']:.4f} ({time.time()-t:.0f}s)", flush=True)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(res, open(a.out, "w"))
