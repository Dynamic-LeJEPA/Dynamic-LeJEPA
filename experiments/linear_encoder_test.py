"""Real-data test of Theorem 4.4 (linear encoder, whitened state).
Trains LINEAR encoders z=Ms (joint linear predictor, Gaussian-entropy regulariser)
on whitened real proprio vectors from the MimicGen two-arm-threading HDF5 under
three conditions and compares the learned Gram G=M^T M with the closed forms
  none/decoder: G* = beta (Q + nu I)^-1      encoder physics: G* = beta (Q + nu I + mu R)^-1
Q = E[Cov(s'|s,a)] (linear-regression residual), R = residual cov of ds given a.
Usage: python linear_encoder_test.py HDF5 OUT.json [--splits 10] [--steps 4000]"""
import sys, json, argparse, time
import numpy as np, h5py, torch
KEYS = ["robot0_eef_pos","robot0_eef_quat","robot0_gripper_qpos","robot0_joint_pos",
        "robot1_eef_pos","robot1_eef_quat","robot1_gripper_qpos","robot1_joint_pos"]

def load(path, max_n=200000, seed=0):
    S, A, DEM = [], [], []
    with h5py.File(path, "r") as f:
        d = f["data"]
        for i, k in enumerate(sorted(d.keys())):
            ob = d[k]["obs"]
            s = np.concatenate([ob[q][()] for q in KEYS if q in ob], 1)
            a = d[k]["actions"][()]
            n = min(len(s) - 1, len(a))
            S.append(np.stack([s[:n], s[1:n+1]], 0)); A.append(a[:n]); DEM.append(np.full(n, i))
    s0 = np.concatenate([x[0] for x in S]); s1 = np.concatenate([x[1] for x in S])
    a = np.concatenate(A); dem = np.concatenate(DEM)
    if len(a) > max_n:
        idx = np.random.RandomState(seed).choice(len(a), max_n, replace=False)
        s0, s1, a, dem = s0[idx], s1[idx], a[idx], dem[idx]
    return s0, s1, a, dem

def whiten(s0, s1, floor=1e-6):
    mu = s0.mean(0); C = np.cov((s0 - mu).T)
    w, V = np.linalg.eigh(C); keep = w > floor * w.max()
    T = V[:, keep] / np.sqrt(w[keep])
    return (s0 - mu) @ T, (s1 - mu) @ T

def lstsq_resid(X, Y, ridge=1e-6):
    X1 = np.concatenate([X, np.ones((len(X), 1))], 1)
    W = np.linalg.solve(X1.T @ X1 + ridge * np.eye(X1.shape[1]), X1.T @ Y)
    return Y - X1 @ W

def stats(G):
    w = np.sort(np.linalg.eigvalsh(G))[::-1]; w = np.maximum(w, 1e-30)
    return dict(d_eff=float(w.sum()**2 / (w**2).sum()), cond=float(w[0] / w[-1]))

def suff(s0, s1, a):
    """Second-moment sufficient statistics (centred) -> the full-batch loss is exact, no minibatch noise."""
    s0c, s1c, ac = s0 - s0.mean(0), s1 - s1.mean(0), a - a.mean(0); n = len(a)
    f = lambda x, y: torch.tensor(x.T @ y / n, dtype=torch.float64)
    S00, S01, S11, S0a, S1a, Saa = f(s0c, s0c), f(s0c, s1c), f(s1c, s1c), f(s0c, ac), f(s1c, ac), f(ac, ac)
    return S00, S01, S11, S0a, S1a, Saa

def train(st, cond, beta, nu, mu, steps, seed):
    """Linear encoder z=Ms, jointly optimal linear predictor (profiled in closed form),
    objective  pred + nu*||M||^2 - beta*logdet Cov(z) [+ physics term]."""
    S00, S01, S11, S0a, S1a, Saa = st; D = S00.shape[0]; Ad = Saa.shape[0]
    torch.manual_seed(seed); I = torch.eye(D, dtype=torch.float64); Ia = torch.eye(Ad, dtype=torch.float64)
    Sd = S11 - S01 - S01.T + S00; Sda = S1a - S0a
    M = torch.nn.Parameter(torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))[0] * 0.5)
    def objective():
        C = M @ S00 @ M.T
        Sxx = torch.cat([torch.cat([C, M @ S0a], 1), torch.cat([S0a.T @ M.T, Saa], 1)], 0)
        Sx1 = torch.cat([M @ S01 @ M.T, S1a.T @ M.T], 0)
        Pm = torch.linalg.solve(Sxx + 1e-12 * torch.eye(D + Ad, dtype=torch.float64), Sx1)
        loss = torch.trace(M @ S11 @ M.T - Sx1.T @ Pm)
        loss = loss + nu * (M ** 2).sum() - beta * torch.logdet(C + 1e-14 * I)
        Rm = Sd - Sda @ torch.linalg.solve(Saa + 1e-12 * Ia, Sda.T)           # residual cov of ds given a
        if cond == "encoder":
            loss = loss + mu * torch.trace(M @ Rm @ M.T)
        if cond == "decoder":
            Dc = torch.linalg.solve(C + 1e-12 * I, M @ S00).T                    # least-squares decoder
            loss = loss + torch.trace(S00 - Dc @ C @ Dc.T) + mu * torch.trace(Dc @ M @ Rm @ M.T @ Dc.T)
        return loss
    lb = torch.optim.LBFGS([M], lr=1, max_iter=steps, tolerance_grad=1e-12, tolerance_change=1e-16,
                           history_size=100, line_search_fn="strong_wolfe")
    def closure():
        lb.zero_grad(); l = objective(); l.backward(); M.grad = M.grad.contiguous(); return l
    for _ in range(5): lb.step(closure)
    return (M.detach().T @ M.detach()).numpy()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("h5"); ap.add_argument("out")
    ap.add_argument("--splits", type=int, default=10); ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--max_n", type=int, default=200000)
    args = ap.parse_args(); t0 = time.time()
    s0, s1, a, dem = load(args.h5, args.max_n); s0, s1 = whiten(s0, s1)
    D = s0.shape[1]; print(f"transitions={len(a)} demos={len(np.unique(dem))} whitened dim D={D} action dim={a.shape[1]}")
    udem = np.unique(dem); rows = []
    for sp in range(args.splits):
        rs = np.random.RandomState(sp); tr = rs.permutation(udem)[: len(udem) // 2]
        m = np.isin(dem, tr); mt = ~m
        Q = np.cov(lstsq_resid(np.c_[s0[m], a[m]], s1[m]).T)
        R = np.cov(lstsq_resid(a[m], (s1 - s0)[m]).T)
        Qte = np.cov(lstsq_resid(np.c_[s0[mt], a[mt]], s1[mt]).T)   # held-out Q for generalisation of the estimate
        ev = np.linalg.eigvalsh(Q); nu = 1.0 * float(np.median(ev)); beta = 1.0 * float(np.median(ev) + nu)
        mu = 1.0
        Gs = {"none": beta * np.linalg.inv(Q + nu * np.eye(D)),
              "decoder": beta * np.linalg.inv(Q + nu * np.eye(D)),
              "encoder": beta * np.linalg.inv(Q + nu * np.eye(D) + mu * R)}
        row = dict(split=sp, nu=nu, beta=beta, q_cond=float(ev.max() / ev.min()),
                   q_heldout_relerr=float(np.linalg.norm(Q - Qte) / np.linalg.norm(Qte)))
        Gh = {}
        for c in ("none", "decoder", "encoder"):
            Gh[c] = train(suff(s0[m], s1[m], a[m]), c, beta, nu, mu, args.steps, sp)
            Gstar = Gs[c]; sh, ss = stats(Gh[c]), stats(Gstar)
            w1 = np.sort(np.linalg.eigvalsh(Gh[c]))[::-1]; w2 = np.sort(np.linalg.eigvalsh(Gstar))[::-1]
            row[c] = dict(rel_fro=float(np.linalg.norm(Gh[c] - Gstar) / np.linalg.norm(Gstar)),
                          logeig_r=float(np.corrcoef(np.log(w1), np.log(w2))[0, 1]),
                          d_eff=sh["d_eff"], d_eff_pred=ss["d_eff"], cond=sh["cond"], cond_pred=ss["cond"])
        row["dec_vs_none_rel"] = float(np.linalg.norm(Gh["decoder"] - Gh["none"]) / np.linalg.norm(Gh["none"]))
        row["enc_vs_none_rel"] = float(np.linalg.norm(Gh["encoder"] - Gh["none"]) / np.linalg.norm(Gh["none"]))
        row["pred_enc_vs_none_rel"] = float(np.linalg.norm(Gs["encoder"] - Gs["none"]) / np.linalg.norm(Gs["none"]))
        for c in ("none", "encoder"):   # cross-split: closed form from TRAIN-half Q,R vs encoder trained on held-out demos
            Gte = train(suff(s0[mt], s1[mt], a[mt]), c, beta, nu, mu, args.steps, sp + 100)
            row["xsplit_" + c] = float(np.linalg.norm(Gte - Gs[c]) / np.linalg.norm(Gs[c]))
        rows.append(row); print(f"split {sp}: " + " ".join(f"{c}:relF={row[c]['rel_fro']:.3f},r={row[c]['logeig_r']:.3f},deff={row[c]['d_eff']:.2f}/{row[c]['d_eff_pred']:.2f}" for c in ("none","decoder","encoder")) + f" dec-vs-none={row['dec_vs_none_rel']:.3f} enc-vs-none={row['enc_vs_none_rel']:.3f} (pred {row['pred_enc_vs_none_rel']:.3f})", flush=True)
    def ms(f): v = np.array([f(r) for r in rows]); return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    summ = {}
    for c in ("none", "decoder", "encoder"):
        for k in ("rel_fro", "logeig_r", "d_eff", "d_eff_pred", "cond", "cond_pred"):
            summ[f"{c}_{k}"] = ms(lambda r: r[c][k])
    for k in ("xsplit_none", "xsplit_encoder", "dec_vs_none_rel", "enc_vs_none_rel", "pred_enc_vs_none_rel", "q_cond", "q_heldout_relerr"):
        summ[k] = ms(lambda r: r[k])
    print("\n=== SUMMARY (mean ± sd over splits) ===")
    for k, (m_, s_) in summ.items(): print(f"{k:28s} {m_:.4f} ± {s_:.4f}")
    json.dump(dict(D=D, n=int(len(a)), rows=rows, summary=summ), open(args.out, "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s -> {args.out}")
main()
